#!/usr/bin/env python3
"""Validate final exposure exports and pool word-level accuracy and CER."""

import argparse
import csv
import json
from pathlib import Path


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, first in enumerate(a, 1):
        current = [i]
        for j, second in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (first != second)))
        previous = current
    return previous[-1]


def load_export(folder, group, expected_scenes, expected_words, allow_missing_ecm=False):
    for filename in ('protocol.json', 'word_results.csv'):
        if not (folder / filename).is_file():
            raise ValueError(f'{group}: missing {folder / filename}. Download the final Drive export.')
    protocol = json.loads((folder / 'protocol.json').read_text())
    if protocol['gains'] != {'under': 0.0625, 'over': 16.0}:
        raise ValueError(f'{group}: expected -4/+4 EV.')
    with (folder / 'word_results.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    selected = protocol['selected']
    clahe = selected['clahe']
    methods = {
        'Untreated': 'untreated',
        'CLAHE': f"clahe_c{clahe['clip']:g}_t{clahe['tiles']}",
        'Fixed blend': f"fixed_a{selected['fixed_blend']['a']:g}",
        'Adaptive CLAHE': (f"adapt_a{selected['adaptive']['a']:g}"
                           f"_s{selected['adaptive']['sigma']}"),
        'ECM': 'ecm',
    }
    reference = [r for r in rows if r['condition'] == 'reference' and r['method'] == 'untreated']
    key = lambda row: (row['scene'], row['word_idx'])
    labels = {key(r): r['gt'] for r in reference}
    if (len(reference) != expected_words or len(labels) != expected_words
            or len({r['scene'] for r in reference}) != expected_scenes):
        raise ValueError(f'{group}: expected {expected_scenes} scenes and {expected_words} reference words.')
    groups = {}
    for condition in ('under', 'over'):
        for name, method in methods.items():
            subset = [r for r in rows if r['condition'] == condition and r['method'] == method]
            if allow_missing_ecm and method == 'ecm' and not subset:
                continue
            actual = {key(r): r['gt'] for r in subset}
            if len(subset) != expected_words or actual != labels:
                raise ValueError(f'{group}: incomplete or inconsistent {condition}/{method}; '
                                 f'expected {expected_words} matched words, found {len(subset)}. '
                                 'Use Section 8 outputs including ECM.')
            groups[condition, name] = subset
    return protocol, groups


def summarize(group, condition, method, rows, scenes):
    correct = sum(r['pred'] == r['gt'] for r in rows)
    characters = sum(len(r['gt']) for r in rows)
    edits = sum(edit_distance(r['pred'], r['gt']) for r in rows)
    return dict(group=group, condition=condition, method=method, scenes=scenes,
                words=len(rows), characters=characters, correct_words=correct,
                character_edits=edits, word_accuracy=100 * correct / len(rows),
                CER=100 * edits / characters)


def build_summary(public, personal, allow_missing_ecm=False):
    public_protocol, public_groups = load_export(public, 'ICDAR', 11, 52, allow_missing_ecm)
    personal_protocol, personal_groups = load_export(personal, 'Personal', 10, 37, allow_missing_ecm)
    for setting in ('tesseract_config', 'max_dim', 'crop'):
        if public_protocol[setting] != personal_protocol[setting]:
            raise ValueError(f'Public and personal exports differ in {setting}.')
    output = []
    keys = dict.fromkeys([*public_groups, *personal_groups])
    for condition, method in keys:
        public_rows = public_groups.get((condition, method))
        personal_rows = personal_groups.get((condition, method))
        available = []
        if public_rows is not None:
            available.append(('ICDAR', public_rows, 11))
        if personal_rows is not None:
            available.append(('Personal', personal_rows, 10))
        if public_rows is not None and personal_rows is not None:
            available.append(('All', public_rows + personal_rows, 21))
        for group, rows, scenes in available:
            record = summarize(group, condition, method, rows, scenes)
            expected_characters = {'ICDAR': 299, 'Personal': 216, 'All': 515}[group]
            if record['characters'] != expected_characters:
                raise ValueError(f'{group}: expected {expected_characters} reference characters.')
            output.append(record)
    baselines = {(r['group'], r['condition']): r['word_accuracy']
                 for r in output if r['method'] == 'Untreated'}
    for record in output:
        record['delta_accuracy_pp'] = record['word_accuracy'] - baselines[record['group'], record['condition']]
    return output


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public', type=Path, default=root / 'results/exposure')
    parser.add_argument('--personal', type=Path, default=root / 'results/exposure_personal')
    parser.add_argument('--out', type=Path, default=root / 'results/exposure_summary.csv')
    parser.add_argument('--allow-missing-ecm', action='store_true',
                        help='Report available records without inventing missing ECM scores. '
                             'Pooled ECM scores require complete records from both sources.')
    args = parser.parse_args()
    try:
        records = build_summary(args.public, args.personal, allow_missing_ecm=args.allow_missing_ecm)
    except (ValueError, KeyError) as error:
        raise SystemExit(f'[error] {error}') from error
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    print(f'Saved {args.out}')
    print('\nPooled exposure word accuracy (89 words, %):')
    print('| Method | -4 EV | +4 EV |')
    print('|---|---:|---:|')
    lookup = {(r['condition'], r['method']): r['word_accuracy'] for r in records if r['group'] == 'All'}
    for method in ('Untreated', 'CLAHE', 'Fixed blend', 'Adaptive CLAHE', 'ECM'):
        values = [f'{lookup[condition, method]:.1f}' if (condition, method) in lookup else 'N/A'
                  for condition in ('under', 'over')]
        print(f"| {method} | {values[0]} | {values[1]} |")


if __name__ == '__main__':
    main()
