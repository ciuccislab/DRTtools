# DRTtools documentation: LaTeX edition

`DRTtools_manual.tex` is the user manual for release 2.2.2. The full-window
GUI guides use lettered annotations; selected options from `../USER_GUIDE.md`
are described in the relevant sections.

## Build

From this directory, with TeX Live or MacTeX installed:

```sh
make
```

This runs pdfLaTeX and BibTeX through `latexmk`, then copies the result to
`../DRTtools_2.2.2_User_Manual.pdf`. MATLAB and network access are not needed
to compile. Fonts: New PX text/math, Source Sans and Inconsolata.

Without `make` or without Perl for `latexmk` (for example MiKTeX on Windows),
run the same steps by hand from this directory (PowerShell):

```powershell
New-Item -ItemType Directory -Force build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build DRTtools_manual.tex
Push-Location build; $env:BIBINPUTS = '..'; bibtex DRTtools_manual; Pop-Location
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build DRTtools_manual.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build DRTtools_manual.tex
Copy-Item build\DRTtools_manual.pdf ..\DRTtools_2.2.2_User_Manual.pdf
```

`build/` is ignored by git; delete it afterwards if you like.

## Figures

The included GUI screenshots are from 2.2.1. The layout is unchanged in
2.2.2. The version shown by the application comes from the VERSION file.

- `figures/gui-guide.tex`, `gui-overview.tex` and `gui-settings.tex` contain
  the full-window annotations and legends, using `figures/faithful/gui.png`.
- `figures/make_gui_figure.m` regenerates that screenshot (and
  `../images/drttools_gui.png`) from the current window: the synthetic two-RC
  sample after a simple DRT at the start-up settings. The annotations are
  placed in fractions of the image, so the script refuses to write an image
  of another size than the annotations expect.
- `figures/make_example_figures.m` regenerates the simple and Bayesian
  examples from the bundled synthetic two-RC sample. The Bayesian figure uses
  20,000 transitions, a 99% interval and seed 0.
- `figures/make_bht_figures.m` regenerates the BHT component comparisons,
  standardized residuals and scores from all 107 points of `LIB_data.txt`,
  with inductance fitted. The score calculation uses 2,000 Monte Carlo
  draws per marginal and seed 0. Model and plotting choices are in the script.
- The two input-file examples (`figures/faithful/input_csv.png` and
  `input_txt.png`) are static images.

Run the figure scripts in place in the complete release:

```matlab
run('/path/to/DRTtools_2.2.2/docs/latex/figures/make_example_figures.m')
run('/path/to/DRTtools_2.2.2/docs/latex/figures/make_bht_figures.m')
run('/path/to/DRTtools_2.2.2/docs/latex/figures/make_gui_figure.m')
```

## References

`drt_references.bib` contains 32 group papers on DRT methods, software, theory,
reviews, related timescale distributions and DRT-focused applications.
Every entry is cited in the manual. DOI links and metadata-source URLs are
retained in the database; `reference_sources.md` records the sources checked.
Materials papers that only use DRT as one characterization tool are outside
this bibliography.
