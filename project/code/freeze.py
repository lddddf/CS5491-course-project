"""Freeze the method before the final split is touched.

Records the hash of every file that defines the score, the frozen choices, and
a UTC timestamp.  `run_split.py --split final` refuses to run if the score
module has changed after the freeze.

Run: python project/code/freeze.py --note "..." 
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
FROZEN = os.path.join(HERE, 'FROZEN.json')
SCORE_FILES = ['cb_nsc.py']


def sha256(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    """Record the frozen choices and the score-module hash."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--note', default='development choices frozen before final split')
    args = ap.parse_args()

    record = {
        'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'note': args.note,
        'score_module': 'cb_nsc.py',
        'score_module_sha256': sha256(os.path.join(HERE, 'cb_nsc.py')),
        'files': {name: sha256(os.path.join(HERE, name)) for name in SCORE_FILES},
        'frozen_choices': {
            'mechanism': 'path-composition rule: add across parallel edges, compose the serial FFN pair',
            'score': 'S_CB = sum_l [3 H_l psi(d, d/H_l; s) + psi(d, d; s) + psi(d, d; s^2 sqrt(f_l))]',
            'ablation': 'S_0  = sum_l [3 H_l psi(d, d/H_l; s) + psi(d, d; s) + 2 psi(d, f_l; s)]',
            'sigma': 0.02,
            'quadrature_steps': 512,
            'hyperparameters': 'none tuned; sigma and quadrature fixed by the panel convention',
            'development_split_used_once': True,
        },
    }
    with open(FROZEN, 'w') as fh:
        json.dump(record, fh, indent=2)
    print(f'froze cb_nsc.py sha256={record["score_module_sha256"]}')
    print(f'wrote {FROZEN}')
    print('The final split may now be run exactly once with run_split.py --split final.')


if __name__ == '__main__':
    main()
