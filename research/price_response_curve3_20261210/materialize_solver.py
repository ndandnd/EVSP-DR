"""Reconstruct the exact reviewed source without checking in 142 unchanged files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

BASE_COMMIT = '88b88b98b0b534606c614ed075acbacb89025ba2'
PREFIX = 'solver_src_curve3_20261210/'


def main():
    release = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=release/PREFIX)
    args = parser.parse_args()
    hashes = json.loads((release/'SOURCE_HASHES.json').read_text())
    sources = {}
    for name, expected in hashes.items():
        if not name.startswith(PREFIX):
            continue
        rel = name[len(PREFIX):]
        if Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError('unsafe source path')
        overlay = release/'solver_overlay'/rel
        content = overlay.read_bytes() if overlay.is_file() else subprocess.check_output(
            ['git', 'show', f'{BASE_COMMIT}:src/{rel}'], cwd=release)
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'source hash differs: {rel}')
        sources[rel] = content
    if not sources:
        raise ValueError('no source hashes')
    # Check every existing file before writing anything; never overwrite changed code.
    if args.out.exists():
        existing = {str(p.relative_to(args.out)): p for p in args.out.rglob('*') if p.is_file()}
        for name, path in existing.items():
            if name not in sources or path.read_bytes() != sources[name]:
                raise ValueError(f'output already contains an unrecognized or modified file: {name}')
    for name, content in sources.items():
        path = args.out/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
    print(f'Verified {len(sources)} source files at {args.out}')


if __name__ == '__main__':
    main()
