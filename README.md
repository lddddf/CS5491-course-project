# CS5491 — NSC course project
reproducible code for CB-NSC (composed-branch capacity).

The repository keeps two folders as siblings, because the code resolves the
course starter through `../nsc-starter`:

- `project/` — score, checks, results, figures, docs, plus the report and the
  proposal (PDF/DOCX).
- `nsc-starter/` — the course starter, unmodified.
- `project/README.md` — detailed project notes: the mechanism, headline results
  and caveats. Read that file for the substance; this page is only the entry point.

# Run

```sh
cd nsc-starter
python check_starter.py
python ../project/code/run_split.py --split development
python ../project/code/verify.py
```

The score is `project/code/cb_nsc.py` 

Scoring and evaluation need Python 3.9+ and the standard library only. Rebuilding
the figures and the DOCX additionally needs matplotlib and python-docx
