#!/usr/bin/env python3
"""Refresh README exposure tables from complete archived word predictions."""

import argparse
import csv
import re
from pathlib import Path

from summarize_exposure import build_summary


METHODS = ('Untreated', 'CLAHE', 'Fixed blend', 'Adaptive CLAHE', 'ECM')


def refresh_readme(repository):
    records = build_summary(repository / 'results/exposure',
                            repository / 'results/exposure_personal')
    lookup = {(r['group'], r['condition'], r['method']): r for r in records}

    def cell(group, condition, method):
        row = lookup[group, condition, method]
        return f"{row['word_accuracy']:.1f} / {row['CER']:.1f}"

    section = [
        '### Exposure only', '',
        'Each cell is **word accuracy (%) / CER (%)**, computed from archived word-level predictions. '
        'Public results use 52 words; personal results use 37 words. '
        '[Public summary](results/exposure/summary.md), '
        '[personal summary](results/exposure_personal/summary.md), and '
        '[score counts](results/exposure_summary.csv) provide supporting records.', '',
        '| Method | Public -4 EV | Public +4 EV | Personal -4 EV | Personal +4 EV |',
        '|---|---:|---:|---:|---:|',
    ]
    for method in METHODS:
        section.append('| ' + method + ' | ' + ' | '.join(
            cell(group, condition, method) for group, condition in
            [('ICDAR', 'under'), ('ICDAR', 'over'), ('Personal', 'under'), ('Personal', 'over')]) + ' |')
    section += ['', 'All five methods have matched word records in both EV conditions and data sources. '
                'Public ECM scoring reads saved -4/+4 EV restored images and adds OCR predictions; '
                'it does not rerun the restoration model or the runtime benchmark. '
                'Existing reference-row transcriptions are retained for consistency with archived scores.', '',
                'Pooled results use all 89 words and 515 reference characters, retaining the separately '
                'selected public/personal settings.', '',
                '| Method | -4 EV: accuracy / CER | +4 EV: accuracy / CER |', '|---|---:|---:|']
    for method in METHODS:
        section.append(f'| {method} | {cell("All", "under", method)} | {cell("All", "over", method)} |')
    section += ['', 'These are exploratory same-scene comparisons. Word accuracy and CER are both reported '
                'because restoration can improve exact-word counts while worsening character errors.', '',
                'Reproduce the summary from saved predictions:', '', '```bash',
                'python scripts/summarize_exposure.py', '```', '',
                'This validates matched words, both exposure conditions, and the fixed OCR/crop settings '
                'without changing annotations or rerunning OCR.', '']

    files = ('word_results.csv', 'summary.md', 'protocol.json', 'example_grid.png',
             'example_full.png', 'runtime_details.csv', 'runtime_summary.csv', 'runtime_info.txt')
    archive = ['## Archived exposure result files', '',
               'Both source folders contain all eight expected files:', '', '```text', *files, '```', '',
               '| Drive source | Repository archive | Word-level CSV rows | Runtime detail rows | ECM accuracy rows (-4 / +4 EV) |',
               '|---|---|---:|---:|---:|']
    for drive, folder in [('exposure_results', 'exposure'), ('personal_exposure_results', 'exposure_personal')]:
        source = repository / 'results' / folder
        for filename in files:
            if not (source / filename).is_file():
                raise ValueError(f'Missing export: {source / filename}')
        def read(name):
            with (source / name).open(encoding='utf-8-sig', newline='') as stream:
                return list(csv.DictReader(stream))
        words, runtime = read('word_results.csv'), read('runtime_details.csv')
        counts = [sum(r['method'] == 'ecm' and r['condition'] == condition for r in words)
                  for condition in ('under', 'over')]
        archive.append(f'| `ECE253/{drive}/` | [results/{folder}/](results/{folder}/) | '
                       f'{len(words)} | {len(runtime)} | {counts[0]} / {counts[1]} |')
    archive += ['', 'The word-level CSVs include parameter sweeps, so row totals are not counts of '
                'independent words. Public ECM contains 104 word-condition records; personal ECM contains 74. '
                'Each runtime summary has 10 rows. The '
                '[derived exposure summary](results/exposure_summary.csv) contains all 30 '
                'method/source/condition groups.', '',
                'Input annotations, existing predictions, figures, and runtime measurements are retained. '
                'Cached ECM scoring adds public prediction rows and updates its summary/protocol. '
                'Backups stay on Drive and are not uploaded. Restored-image caches are not part of '
                'the eight-file export.', '']
    path = repository / 'README.md'
    text = path.read_text()
    for pattern, replacement in [
        (r'### Exposure only.*?(?=### Motion blur only)', '\n'.join(section) + '\n'),
        (r'## Archived exposure result files.*?(?=### Upload directly from Drive using Colab)',
         '\n'.join(archive) + '\n'),
    ]:
        text, count = re.subn(pattern, lambda match: replacement, text, count=1, flags=re.S)
        if count != 1:
            raise ValueError('README section markers changed; no README update was written.')
    text = text.replace(
        '- `results/exposure/`: all eight public exposure files, containing traditional-method accuracy '
        'and five-method CPU timing; public ECM accuracy records are not archived.',
        '- `results/exposure/`: all eight public exposure files, including ECM accuracy and CPU timing.')
    path.write_text(text)
    print('Updated README exposure tables and archive coverage from complete prediction records.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    refresh_readme(parser.parse_args().repo)
