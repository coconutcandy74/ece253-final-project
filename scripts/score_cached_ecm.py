#!/usr/bin/env python3
"""Append public ECM recognition scores using saved images, without model inference."""

import argparse
import csv
import io
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytesseract

import exposure_pilot as pilot


def table_row(text, marker, row):
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(marker)), None)
    if start is None:
        raise ValueError(f'Missing summary section: {marker}')
    start = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('|')), None)
    if start is None:
        raise ValueError(f'Missing summary table: {marker}')
    end = start
    while end < len(lines) and lines[end].startswith('|'):
        end += 1
    lines[start:end] = [line for line in lines[start:end]
                        if not line.startswith('| Pretrained ECM |')] + [row]
    return '\n'.join(lines) + '\n'


def atomic_write(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def score_cached(data, out, cache, workers=2):
    if workers < 1:
        raise ValueError('workers must be at least 1')
    word_path = out / 'word_results.csv'
    protocol_path = out / 'protocol.json'
    summary_path = out / 'summary.md'
    original = {p: p.read_bytes() for p in (word_path, protocol_path, summary_path)}
    protocol = json.loads(original[protocol_path].decode('utf-8-sig'))
    expected_settings = dict(tesseract_config=pilot.TESS_CONFIG, max_dim=pilot.MAX_DIM,
                             crop=dict(margin=pilot.CROP_MARGIN, height=pilot.CROP_HEIGHT,
                                       pad=pilot.CROP_PAD))
    for key, value in expected_settings.items():
        if protocol[key] != value:
            raise ValueError(f'Saved protocol differs from the scorer in {key}.')
    if protocol['gains'] != {'under': 0.0625, 'over': 16.0}:
        raise ValueError('Expected the public -4/+4 EV protocol and its matching image cache.')
    version = str(pytesseract.get_tesseract_version()).strip()
    info = json.loads((out / 'runtime_info.txt').read_text(encoding='utf-8-sig'))
    if version != str(info['tesseract']).strip():
        raise ValueError(f"Tesseract version mismatch: {version}; expected {info['tesseract']}.")

    reader = csv.DictReader(io.StringIO(original[word_path].decode('utf-8-sig'), newline=''))
    fields = reader.fieldnames
    rows = list(reader)
    reference = [r for r in rows if r['condition'] == 'reference' and r['method'] == 'untreated']
    labels = {(r['scene'], int(r['word_idx'])): r['gt'] for r in reference}
    if len(reference) != 52 or len(labels) != 52 or len({k[0] for k in labels}) != 11:
        raise ValueError('Expected the existing public export with 11 scenes and 52 reference words.')
    for condition in ('under', 'over'):
        baseline = [r for r in rows if r['condition'] == condition and r['method'] == 'untreated']
        if len(baseline) != 52 or {(r['scene'], int(r['word_idx'])): r['gt'] for r in baseline} != labels:
            raise ValueError(f'Baseline word records differ in {condition}.')

    scenes = pilot.load_scenes(str(data), protocol.get('min_height', 10))
    loaded = {(sc['name'], i): text for sc in scenes for i, (_, text) in enumerate(sc['words'])}
    if set(loaded) != set(labels) or any(loaded[k].casefold() != labels[k].casefold() for k in labels):
        raise ValueError('Image annotations do not match the saved word order and transcriptions.')
    # Keep the archived GT snapshot, including its case, for comparison with existing scores.
    expected = {(condition, scene, index, text) for condition in ('under', 'over')
                for (scene, index), text in labels.items()}
    ecm = [r for r in rows if r['method'] == 'ecm']
    if ecm and (len(ecm) != 104 or
                {(r['condition'], r['scene'], int(r['word_idx']), r['gt']) for r in ecm} != expected):
        raise ValueError('Existing ECM records are partial or inconsistent; no files were changed.')

    tasks, meta, quality = [], [], {'under': [], 'over': []}
    for condition in ('under', 'over'):
        for scene in scenes:
            image = pilot.load_ecm_output(str(cache), condition, scene['name'], scene['ref'].shape)
            quality[condition].append(pilot.psnr_ssim(scene['ref'], image))
            if not ecm:
                for index, (box, _) in enumerate(scene['words']):
                    tasks.append((pilot.crop_word(image, box), pilot.TESS_CONFIG))
                    meta.append(dict(scene=scene['name'], condition=condition, method='ecm',
                                     word_idx=str(index), gt=labels[scene['name'], index]))
    if not ecm:
        print('Running OCR on 104 cached ECM word crops. No model or runtime benchmark is run.', flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            predictions = list(pool.map(pilot._ocr, tasks))
        ecm = [dict(record, pred=prediction) for record, prediction in zip(meta, predictions)]
    else:
        print('All 104 ECM records already exist; reusing their predictions.', flush=True)

    scores = {c: pilot.score([r for r in ecm if r['condition'] == c]) for c in ('under', 'over')}
    baselines = {c: pilot.score([r for r in rows if r['condition'] == c and r['method'] == 'untreated'])[0]
                 for c in ('under', 'over')}
    text = original[summary_path].decode('utf-8-sig')
    ocr = [f"{scores[c][0]:.1f} / {scores[c][1]:.1f} / {scores[c][0] - baselines[c]:+.1f}"
           for c in ('under', 'over')]
    iq = [f"{np.mean([v[0] for v in quality[c]]):.1f} / {np.mean([v[1] for v in quality[c]]):.3f}"
          for c in ('under', 'over')]
    macro = [f'{scores[c][2]:.1f}' for c in ('under', 'over')]
    for marker, values in [('## OCR', ocr), ('## Image quality', iq),
                           ('Per-condition breakdown', macro)]:
        text = table_row(text, marker, '| Pretrained ECM | ' + ' | '.join(values) + ' |')
    protocol.update(evaluation_stage='with_ecm', n_scenes=11, n_words=52)
    protocol['ecm_scoring'] = dict(image_folder=str(cache), tesseract_version=version,
                                  source='Saved ECM images; no model inference',
                                  gt_source='Archived reference rows in word_results.csv',
                                  example_figures='Existing figures retained unchanged')

    # Check for concurrent edits before backing up and writing the three score artifacts.
    if any(path.read_bytes() != content for path, content in original.items()):
        raise ValueError('An output file changed during evaluation. No files were overwritten.')
    backup = out / 'backups' / datetime.now(timezone.utc).strftime('before_ecm_%Y%m%dT%H%M%S_%fZ')
    backup.mkdir(parents=True)
    for path in original:
        shutil.copy2(path, backup / path.name)
    if not any(r['method'] == 'ecm' for r in rows):
        ending = '\r\n' if b'\r\n' in original[word_path] else '\n'
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator=ending)
        writer.writerows(ecm)
        separator = b'' if original[word_path].endswith((b'\n', b'\r')) else ending.encode()
        atomic_write(word_path, original[word_path] + separator + buffer.getvalue().encode('utf-8'))
    atomic_write(summary_path, text.encode('utf-8'))
    atomic_write(protocol_path, (json.dumps(protocol, indent=2) + '\n').encode('utf-8'))
    for condition in ('under', 'over'):
        print(f'{condition}: 52 records; accuracy={scores[condition][0]:.2f}%; CER={scores[condition][1]:.2f}%')
    print(f'Backup: {backup}')
    print('Updated word_results.csv, summary.md, and protocol.json. Annotations, figures, and runtime files were not changed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ecm', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    try:
        score_cached(args.data, args.out, args.ecm, args.workers)
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f'[error] {error}') from error


if __name__ == '__main__':
    main()
