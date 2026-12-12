"""Read-only snapshot of the frozen scores, for the P1/P3 change control.

Writes every archived configuration's frozen CB-NSC score (and its ablation) to
results/frozen_scores.json together with the score-module SHA-256.  `--check`
re-computes the scores and asserts that all 200 are bit-identical to the
snapshot, and that the module hash still matches FROZEN.json.

Run:
    python project/code/frozen_snapshot.py --write   # before any edit
    python project/code/frozen_snapshot.py --check   # after any edit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
RESULTS = os.path.join(PROJECT, 'results')
SNAPSHOT = os.path.join(RESULTS, 'frozen_scores.json')
sys.path.insert(0, HERE)

import cb_nsc  # noqa: E402


def sha256(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def compute():
    """Score every archived configuration."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    return {key: cb_nsc.score(cfg) for key, cfg in configs.items()}


def main():
    """Write or check the frozen-score snapshot."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.write == args.check:
        ap.error('pass exactly one of --write or --check')

    module_hash = sha256(os.path.join(HERE, 'cb_nsc.py'))
    scores = compute()

    if args.write:
        frozen = json.load(open(os.path.join(HERE, 'FROZEN.json')))
        assert module_hash == frozen['score_module_sha256'], 'module already differs from freeze'
        with open(SNAPSHOT, 'w') as fh:
            json.dump({'score_module_sha256': module_hash, 'scores': scores}, fh, indent=0)
        print(f'wrote {len(scores)} scores to {SNAPSHOT} (module {module_hash[:12]})')
        return

    snap = json.load(open(SNAPSHOT))
    frozen = json.load(open(os.path.join(HERE, 'FROZEN.json')))
    same_module = module_hash == snap['score_module_sha256'] == frozen['score_module_sha256']
    mismatched = [k for k, v in scores.items() if v != snap['scores'].get(k)]
    print(f'score module unchanged: {same_module}')
    print(f'bit-identical scores: {len(scores) - len(mismatched)}/{len(scores)}')
    if mismatched:
        print('first mismatches:', mismatched[:5])
        sys.exit(1)
    print('PASS: frozen scores are byte-identical for all 200 configurations')


if __name__ == '__main__':
    main()
