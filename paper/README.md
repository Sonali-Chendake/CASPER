# Research Paper Sources

This directory contains the LaTeX manuscript source and figure generation scripts for:

> **CASPER: Cosine-Adaptive Synthetic sampling with PERpendicular exploration**

## Contents

- [`source/paper_acm.tex`](source/paper_acm.tex) — Primary ACM-formatted manuscript LaTeX source.
- [`source/references.bib`](source/references.bib) — Complete BibTeX bibliography (references `[1]`–`[29]`).
- [`figures_source/`](figures_source/) — Publication diagram scripts:
  - [`generate_related_work_figure.py`](figures_source/generate_related_work_figure.py) — Related-work taxonomy schematic.
  - [`render_architecture_diagram.py`](figures_source/render_architecture_diagram.py) — Architecture pipeline figure generator.
  - [`generate_paper_style_master_table.py`](figures_source/generate_paper_style_master_table.py) — Figure 5 decoded image grid generator.

## Compiling the Manuscript

To compile `paper_acm.tex`, ensure the figure assets from `results/figures/` are accessible on the LaTeX search path (`\graphicspath{{../../results/figures/}}` or copied alongside `paper_acm.tex` with the manuscript's expected filenames) and run:

```bash
pdflatex paper_acm.tex
bibtex paper_acm
pdflatex paper_acm.tex
pdflatex paper_acm.tex
```

*Note:* The compiled PDF is not bundled in `paper/` to avoid duplicating large binary files; all 13 paper figures are preserved in high resolution under [`results/figures/`](../results/figures/).
