"""Run the supplied evaluator for one split and archive the result.

Usage
    python project/code/run_split.py --split development
    python project/code/run_split.py --split final          (requires a freeze)

The final split may only be run after `freeze.py` has recorded the code hash;
the runner refuses otherwise, and `--force` is deliberately not provided.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
RESULTS = os.path.join(PROJECT, 'results')
STUDENT = os.path.join(HERE, 'cb_nsc.py')


def sha256(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def frozen_record():
    """Load the freeze record, failing if it is absent."""
    path = os.path.join(HERE, 'FROZEN.json')
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    """Run the starter evaluator for one split and archive the JSON."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=('development', 'final'), required=True)
    ap.add_argument('--python', default=sys.executable)
    args = ap.parse_args()

    if args.split == 'final':
        record = frozen_record()
        if record is None:
            sys.exit('Refusing to run the final split: no FROZEN.json. '
                     'Run freeze.py after all development choices are made.')
        current = sha256(STUDENT)
        if current != record['score_module_sha256']:
            sys.exit('Refusing to run the final split: cb_nsc.py has changed since the '
                     f'freeze (frozen {record["score_module_sha256"][:12]}, '
                     f'current {current[:12]}).')

    output = os.path.join(RESULTS, f'{args.split}_results.json')
    cmd = [args.python, os.path.join(STARTER, 'evaluate.py'),
           '--split', args.split, '--student', STUDENT, '--output', output]
    print('$', ' '.join(cmd))
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=STARTER, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode:
        sys.exit(proc.returncode)

    run = {'split': args.split, 'command': cmd, 'elapsed_seconds': elapsed,
           'python': platform.python_version(), 'platform': platform.platform(),
           'processor': platform.processor(), 'machine': platform.machine(),
           'score_module_sha256': sha256(STUDENT),
           'output': os.path.relpath(output, PROJECT)}
    path = os.path.join(RESULTS, f'{args.split}_run.json')
    with open(path, 'w') as fh:
        json.dump(run, fh, indent=2)
    print(f'\nwrote {output} and {path} (evaluator wall time {elapsed:.2f} s)')


if __name__ == '__main__':
    main()
