#!/usr/bin/env python3
"""Copy final Drive exports into this clone and optionally commit/push them."""

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

from summarize_exposure import build_summary


FILES = (
    'word_results.csv', 'summary.md', 'protocol.json',
    'example_grid.png', 'example_full.png',
    'runtime_details.csv', 'runtime_summary.csv', 'runtime_info.txt',
)
EXPORTS = (
    ('exposure_results', 'exposure'),
    ('personal_exposure_results', 'exposure_personal'),
)


def prepare_exports(project, repository):
    missing = [str(project / source / name)
               for source, _ in EXPORTS for name in FILES
               if not (project / source / name).is_file()]
    if missing:
        raise ValueError('Missing Drive files:\n' + '\n'.join(missing))

    # Validate before copying anything or creating a commit.
    records = build_summary(project / 'exposure_results',
                            project / 'personal_exposure_results')
    for source, destination in EXPORTS:
        target = repository / 'results' / destination
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copy2(project / source / name, target / name)

    summary_path = repository / 'results/exposure_summary.csv'
    with summary_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print('Copied 16 result files and generated the pooled exposure summary.')
    return ['results/exposure', 'results/exposure_personal', 'results/exposure_summary.csv']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path,
                        default=Path('/content/drive/MyDrive/ECE253'))
    parser.add_argument('--push', action='store_true',
                        help='Commit the result files and push to origin/main.')
    args = parser.parse_args()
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
        paths = prepare_exports(args.project, repository)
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
        print('GitHub already contains these result files. No new commit is needed.')
        return
    if changed.returncode != 1:
        raise SystemExit('Could not inspect the staged changes.')
    git('diff', '--cached', '--check')
    git('commit', '-m', 'Archive final public and personal exposure results')
    git('push', 'origin', 'main')
    commit = git('rev-parse', 'HEAD', capture=True).stdout.strip()
    print(f'Uploaded: https://github.com/coconutcandy74/ece253-final-project/commit/{commit}')


if __name__ == '__main__':
    main()
