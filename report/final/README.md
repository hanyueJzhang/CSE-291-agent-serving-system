# Final report (LaTeX)

`main.tex` is the final report. Every table, figure and quoted number that
comes from a measurement is generated from the raw runs in `results/`:

```bash
pip install -r requirements.txt
python -m analysis.final_report      # writes report/final/figures/ and report/final/generated/
cd report/final && latexmk -pdf main.tex
```

| Path | What it is |
|---|---|
| `main.tex` | report source (English); `\input`s `generated/*.tex` |
| `generated/macros.tex` | `\newcommand` for every number quoted in the text |
| `generated/tab_*.tex` | tables |
| `generated/numbers.json` | all values incl. per-seed changes and which runs were paired |
| `figures/*.pdf, *.png` | figures |
| `../figures/phase1/` | Phase 1 figures (`python -m analysis.reporting.cli analysis/report_specs/phase1.json`) |
| `main.pdf` | compiled report |

Code: `analysis/final_report/` (`runs.py` per-run metrics, `compare.py` which
runs are compared and paired statistics, `figures.py`, `__main__.py` tables and
macros). Policy runs are paired with a main-line run of the same workload
instance (window, load, seed); `compare.py` marks pairs that did not run in
the same sweep.

For Overleaf: upload this folder together with `../figures/phase1/` (keep the
relative path) and compile `main.tex` with pdfLaTeX.
