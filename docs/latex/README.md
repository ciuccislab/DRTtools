# DRTtools documentation: LaTeX edition

`DRTtools_manual.tex` follows the original manual's seven sections, with
updates for release 2.1.6. The full-window GUI guides use lettered annotations;
selected options from `../USER_GUIDE.md` are described in their existing sections.

## Build

From this directory, with TeX Live or MacTeX installed:

```sh
make
```

This runs pdfLaTeX and BibTeX through `latexmk`, then copies the result to
`../DRTtools_2.1.6_User_Manual.pdf`. MATLAB and network access are not needed
to compile. Fonts: New PX text/math, Source Sans and Inconsolata.

Without `make` or without Perl for `latexmk` (for example MiKTeX on Windows),
run the same steps by hand from this directory (PowerShell):

```powershell
New-Item -ItemType Directory -Force build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build DRTtools_manual.tex
Push-Location build; $env:BIBINPUTS = '..'; bibtex DRTtools_manual; Pop-Location
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build DRTtools_manual.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build DRTtools_manual.tex
Copy-Item build\DRTtools_manual.pdf ..\DRTtools_2.1.6_User_Manual.pdf
```

`build/` is ignored by git; delete it afterwards if you like.

## Figures

- `figures/gui-guide.tex`, `gui-overview.tex` and `gui-settings.tex` contain
  the full-window annotations and legends, using `figures/faithful/gui.png`.
- `figures/make_gui_figure.m` regenerates that screenshot (and
  `../images/drttools_gui.png`) from the 2.1.6 window: the synthetic two-RC
  sample after a simple DRT at the start-up settings. The annotations are
  placed in fractions of the image, so the script refuses to write an image
  of another size than the previous one.
- `figures/make_example_figures.m` regenerates the simple and Bayesian
  examples from the bundled synthetic two-RC sample. The Bayesian figure uses
  20,000 transitions, a 99% interval and seed 0.
- `figures/make_bht_figures.m` regenerates the BHT component comparisons,
  standardized residuals and scores from all 107 points of `LIB_data.txt`,
  with inductance fitted. The score calculation uses 2,000 Monte Carlo
  draws per marginal and seed 0. Model and plotting choices are in the script.
- The two input-file examples are retained from the original manual.

Run the figure scripts from their original location in the complete release:

```matlab
run('/path/to/DRTtools_2.1.6/docs/latex/figures/make_example_figures.m')
run('/path/to/DRTtools_2.1.6/docs/latex/figures/make_bht_figures.m')
run('/path/to/DRTtools_2.1.6/docs/latex/figures/make_gui_figure.m')
```

## References

`drt_references.bib` contains 32 group papers on DRT methods, software, theory,
reviews, related timescale distributions and DRT-focused applications.
Every entry is cited in the manual. DOI links and metadata-source URLs are
retained in the database; `reference_sources.md` records the sources checked.
Materials papers that only use DRT as one characterization tool are outside
this bibliography.
