"""Cold-start and warm scoring cost for NSC and CB-NSC.

The evaluator's timing fields share the MP cache, so they are diagnostics only.
This script clears the cache between architectures to report a fair cold-start
cost, and also reports the warm cost for a full panel.

Run: python project/code/timing.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..'))
STARTER = os.path.abspath(os.path.join(PROJECT, '..', 'nsc-starter'))
sys.path.insert(0, HERE)
sys.path.insert(0, STARTER)

from nsc import original_nsc, psi_mp  # noqa: E402
import cb_nsc  # noqa: E402


def main():
    """Measure cold and warm scoring cost."""
    configs = json.load(open(os.path.join(STARTER, 'data', 'architectures.json')))
    keys = json.load(open(os.path.join(STARTER, 'data', 'splits.json')))['development']
    out = {}
    for name, fn in [('original_nsc', original_nsc), ('cb_nsc', cb_nsc.score)]:
        cold, warm = [], []
        for k in keys:
            psi_mp.cache_clear()
            start = time.perf_counter()
            fn(configs[k])
            cold.append(time.perf_counter() - start)
        start = time.perf_counter()
        for k in keys:
            fn(configs[k])
        panel = time.perf_counter() - start
        warm = panel / len(keys)
        out[name] = {'cold_ms_median': statistics.median(cold) * 1e3,
                     'cold_ms_mean': statistics.mean(cold) * 1e3,
                     'cold_ms_max': max(cold) * 1e3,
                     'warm_ms_per_arch': warm * 1e3,
                     'panel_100_warm_ms': panel * 1e3}
    os.makedirs(os.path.join(PROJECT, 'results'), exist_ok=True)
    with open(os.path.join(PROJECT, 'results', 'timing.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    for name, v in out.items():
        print(f'{name:14s} cold median {v["cold_ms_median"]:7.2f} ms  '
              f'mean {v["cold_ms_mean"]:7.2f} ms  max {v["cold_ms_max"]:7.2f} ms | '
              f'warm {v["warm_ms_per_arch"]:6.2f} ms/arch')


if __name__ == '__main__':
    main()
