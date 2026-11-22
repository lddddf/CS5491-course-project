# CS5491 — NSC course project

Milestone submission: reproducible code for CB-NSC (composed-branch capacity).

The repository keeps two folders as siblings, because the code resolves the
course starter through `../nsc-starter`:

- `project/` — score, checks, results, figures, docs, plus the report and the
  proposal (PDF/DOCX).
- `nsc-starter/` — the course starter, unmodified.
- `project/README.md` — detailed project notes: the mechanism, headline results
  and caveats. Read that file for the substance; this page is only the entry point.

## Run

```sh
cd nsc-starter
python check_starter.py
python ../project/code/run_split.py --split development
python ../project/code/verify.py
```

The score is `project/code/cb_nsc.py` (frozen; SHA-256
`3d5363d765ed8c20cf43961b2d750ed9ac3d92ea4a052e4a4c4b18ea0940aaab`).
The 4-page report is `project/report/milestone_report.pdf`.

Scoring and evaluation need Python 3.9+ and the standard library only. Rebuilding
the figures and the DOCX additionally needs matplotlib and python-docx; neither
is needed to reproduce a reported number.
