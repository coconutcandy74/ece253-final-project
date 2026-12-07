#!/usr/bin/env python3
"""Copy Drive exports unchanged; optionally summarize them and commit/push."""

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

from summarize_exposure import build_summary
from refresh_exposure_readme import refresh_readme


FILES = (
    'word_results.csv', 'summary.md', 'protocol.json',
    'example_grid.png', 'example_full.png',
    'runtime_details.csv', 'runtime_summary.csv', 'runtime_info.txt',
)
EXPORTS = (
    ('exposure_results', 'exposure'),
    ('personal_exposure_results', 'exposure_personal'),
)


def prepare_exports(project, repository, summarize=False):
    missing = [str(project / source / name)
               for source, _ in EXPORTS for name in FILES
               if not (project / source / name).is_file()]
    if missing:
        raise ValueError('Missing Drive files:\n' + '\n'.join(missing))

    # Transferring files does not require rerunning or validating evaluation.
    # Strict result validation is requested only with --summarize.
    records = None
    if summarize:
        records = build_summary(project / 'exposure_results',
                                project / 'personal_exposure_results')
    for source, destination in EXPORTS:
        target = repository / 'results' / destination
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copy2(project / source / name, target / name)

    paths = ['results/exposure', 'results/exposure_personal']
    print('Copied the 16 result files unchanged. No evaluation was run.')
    if records is not None:
        summary_path = repository / 'results/exposure_summary.csv'
        with summary_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        paths.append('results/exposure_summary.csv')
        print('Validated the records and generated the pooled exposure summary.')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path,
                        default=Path('/content/drive/MyDrive/ECE253'))
    parser.add_argument('--push', action='store_true',
                        help='Commit the result files and push to origin/main.')
    parser.add_argument('--summarize', action='store_true',
                        help='Also validate complete evaluation records and generate the pooled summary.')
    parser.add_argument('--refresh-readme', action='store_true',
                        help='Also update README score tables; requires --summarize.')
    args = parser.parse_args()
    if args.refresh_readme and not args.summarize:
        parser.error('--refresh-readme requires --summarize')
    repository = Path(__file__).resolve().parents[1]

    def git(*arguments, capture=False):
        return subprocess.run(['git', *arguments], cwd=repository, check=True,
                              capture_output=capture, text=True)

    if args.push:
        if shutil.which('gh') is None:
            raise SystemExit('Install GitHub CLI and run gh auth login and gh auth setup-git first.')
        user = json.loads(subprocess.check_output(['gh', 'api', 'user'], text=True))
        remote = git('remote', 'get-url', 'origin', capture=True).stdout.strip()
        if remote.rstrip('/').removesuffix('.git') != 'https://github.com/coconutcandy74/ece253-final-project':
            raise SystemExit('Unexpected origin. Use a fresh HTTPS clone of the project repository.')
        if git('branch', '--show-current', capture=True).stdout.strip() != 'main':
            raise SystemExit('Use the main branch of a fresh repository clone.')
        if git('status', '--porcelain', capture=True).stdout.strip():
            raise SystemExit('The clone contains local changes. Use a fresh clone to upload results.')
        git('pull', '--ff-only', 'origin', 'main')

    try:
        paths = prepare_exports(args.project, repository, summarize=args.summarize)
        if args.refresh_readme:
            refresh_readme(repository)
            paths.append('README.md')
    except (ValueError, KeyError) as error:
        raise SystemExit(f'[error] {error}') from error

    git('diff', '--stat')
    if not args.push:
        print('Prepared locally. No commit or push was made.')
        return

    git('config', 'user.name', user['login'])
    git('config', 'user.email', f"{user['id']}+{user['login']}@users.noreply.github.com")
    git('add', '--', *paths)
    changed = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=repository)
    if changed.returncode == 0:
        print('No new file changes. Checking that the branch is pushed.')
    elif changed.returncode != 1:
        raise SystemExit('Could not inspect the staged changes.')
    else:
        # Preserve exported CSV line endings and text exactly as supplied.
        # Code-style whitespace checks must not block archival of result data.
        git('commit', '-m', 'Archive public and personal exposure result exports')
    git('push', 'origin', 'main')
    commit = git('rev-parse', 'HEAD', capture=True).stdout.strip()
    print(f'Uploaded: https://github.com/coconutcandy74/ece253-final-project/commit/{commit}')


if __name__ == '__main__':
    main()
