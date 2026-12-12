# CS5491 — NSC course project (Group G024)

Code for the final report *Composed-Branch Capacity for Neural Spectral
Capacity*. NSC scores an architecture from its specification; this project
replaces the position-wise FFN term by the capacity of the composed branch map
`B = W2 W1` and asks whether that changes how the score ranks trained models.

The repository keeps two folders as siblings, because the code resolves the
course starter through `../nsc-starter`:

- `project/` — frozen score, checks, results, figures, docs.
- `nsc-starter/` — the course starter, unmodified.
- `project/README.md` — mechanism, headline results and the detailed layout.

## Environment

- Python 3.9+ (64-bit), CPU only; no network access, no GPU.
- Everything that produces a reported number uses the Python standard library
  only. `requirements.txt` lists matplotlib, needed only to regenerate figures.

## Run (from this folder)

```sh
cd nsc-starter
python check_starter.py
python ../project/code/run_split.py --split development
python ../project/code/verify.py
```

| Command (inside `nsc-starter/`) | Writes | Expected output | Runtime |
|---|---|---|---|
| `python check_starter.py` | — | starter checks pass | < 1 s |
| `python ../project/code/run_split.py --split development` | `project/results/development_results.json` | development rho/tau | 1.3 s |
| `python ../project/code/verify.py` | — | `ALL CHECKS PASSED` | 2.7 s |
| `python ../project/code/analyze.py` | `project/results/analysis.json`, tables | ranking and selection | 1.9 s |
| `python ../project/code/controls.py` | `project/results/controls.json` | S_lin control | 1.3 s |
| `python ../project/code/mechanism_checks.py` | `project/results/mechanism_checks.json` | 15 checks | 126 s |
| `python ../project/code/make_figures.py` | `project/figures/*.png` | two report figures | 3.3 s |

The six post-hoc analyses (`robustness.py`, `decompose.py`, `sensitivity.py`,
`inference.py`, `selection_deep.py`, `synthetic_check.py`) are listed with
outputs and runtimes in `project/README.md` and summarised in
`project/docs/extensions.md`.

The score is `project/code/cb_nsc.py`, frozen at SHA-256
`3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab`. The final
split was run once after the freeze; `run_split.py --split final` refuses to run
if the hash no longer matches, and `results/final_run.json` records the run.
