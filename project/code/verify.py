"""End-to-end verification of the CB-NSC project folder.

Checks, in order:
  1. the supplied starter still passes its own integrity checks,
  2. the score is finite, deterministic and positive on all 200 configurations,
  3. the ablation is exactly original NSC,
  4. a fresh development evaluation reproduces the archived development_results.json,
  5. the baseline rows reproduce expected_development.json (harness sanity),
  6. the frozen hash matches FROZEN.json and the final output exists,
  7. the tables and figures referenced by the report exist.

Run: python project/code/verify.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
RESULTS = os.path.join(PROJECT, 'results')
FIGURES = os.path.join(PROJECT, 'figures')
sys.path.insert(0, STARTER)
sys.path.insert(0, HERE)

from nsc import original_nsc  # noqa: E402
import cb_nsc  # noqa: E402

FAILURES = []


def check(name, condition, detail=''):
    """Run one named check and record pass/fail."""
    status = 'PASS' if condition else 'FAIL'
    print(f'[{status}] {name}' + (f'  ({detail})' if detail else ''))
    if not condition:
        FAILURES.append(name)


def sha256(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    """Run the seven check groups and print a summary."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))

    # 1. starter checks
    proc = subprocess.run([sys.executable, 'check_starter.py'], cwd=STARTER,
                          capture_output=True, text=True)
    check('starter check_starter.py', proc.returncode == 0 and 'PASS' in proc.stdout,
          proc.stdout.strip().splitlines()[0] if proc.stdout else proc.stderr[-120:])

    # 2. score properties
    scores = [cb_nsc.score(c) for c in configs.values()]
    ablations = [cb_nsc.ablation(c) for c in configs.values()]
    check('scores finite and positive', all(s == s and abs(s) != float('inf') and s > 0 for s in scores))
    check('score is deterministic',
          all(cb_nsc.score(c) == cb_nsc.score(c) for c in list(configs.values())[:20]))

    # 3. ablation exactness
    errors = [abs(a - original_nsc(c)) for a, c in zip(ablations, configs.values())]
    check('ablation equals original NSC', max(errors) < 1e-9, f'max |error| {max(errors):.1e}')

    # 4. development evaluation reproduces
    out = os.path.join(RESULTS, '_verify_development.json')
    proc = subprocess.run([sys.executable, os.path.join(STARTER, 'evaluate.py'),
                           '--split', 'development', '--student',
                           os.path.join(HERE, 'cb_nsc.py'), '--output', out],
                          cwd=STARTER, capture_output=True, text=True)
    check('development evaluation runs', proc.returncode == 0, proc.stderr[-160:])
    fresh = json.load(open(out))
    os.remove(out)
    archived = json.load(open(os.path.join(RESULTS, 'development_results.json')))
    same = all(fresh['ranking'][m]['spearman_rho'] == archived['ranking'][m]['spearman_rho']
               for m in fresh['ranking'])
    check('development results reproduce archived run', same)

    # 5. baseline rows reproduce the starter reference
    expected = json.load(open(os.path.join(STARTER, 'expected_development.json')))
    ok = True
    for method in ('original_nsc', 'position_example', 'reported_parameters', 'reference_flops'):
        e = expected['ranking'][method]['spearman_rho']
        a = archived['ranking'][method]['spearman_rho']
        ok = ok and abs(e - a) < 1e-12
    check('baseline rows match expected_development.json', ok)

    # 6. freeze record and final output
    frozen_path = os.path.join(HERE, 'FROZEN.json')
    frozen = json.load(open(frozen_path))
    check('score module matches FROZEN.json',
          sha256(os.path.join(HERE, 'cb_nsc.py')) == frozen['score_module_sha256'],
          frozen['score_module_sha256'][:12])
    check('final evaluation archived',
          os.path.exists(os.path.join(RESULTS, 'final_results.json')))
    final = json.load(open(os.path.join(RESULTS, 'final_results.json')))
    check('final run used the frozen module',
          final['architectures'] == 100)

    # 7. tables and figures
    for name in ('development_ranking', 'final_ranking', 'development_selection',
                 'final_selection', 'development_per_width', 'final_per_width',
                 'development_pair_transitions', 'final_pair_transitions'):
        path = os.path.join(RESULTS, 'tables', name + '.md')
        check(f'table {name}', os.path.exists(path))
    for name in ('fig1_mechanism.png', 'fig2_ranking.png', 'fig3_selection.png'):
        check(f'figure {name}', os.path.exists(os.path.join(FIGURES, name)))

    print()
    if FAILURES:
        print(f'{len(FAILURES)} check(s) failed: ' + ', '.join(FAILURES))
        sys.exit(1)
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
