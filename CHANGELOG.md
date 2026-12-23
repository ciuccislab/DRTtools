# DRTtools 2.2.2

## Importing measurements

- The text reader handles SI suffixes and the mathematical minus sign in
  headings, numeric values and exponents. A minus sign in the first data
  row can no longer cause the reader to skip that row and miss the units.
- For pyDRTtools fitted spectra the reader checks companion metadata for
  the impedance unit. An explicit column unit takes precedence. A warning
  identifies missing or conflicting information. For interchange between
  tools, include the unit in both impedance headings, particularly for
  area-normalized spectra.
- Recognized DRT result tables from pyDRTtools, including Bayesian, BHT
  and peak tables, are rejected as spectrum inputs.

## Fitting and displaying results

- Automatic basis grids include both extensions in the 2,000-node limit.
  Use Custom range to keep all observations with a smaller basis.
- Forward integration better resolves broad Gaussian kernels and inverse
  quadratic tails. Sampling and posterior mapping now use bounded blocks.
- Fine grids preserve piecewise-linear knots and remove duplicate log
  times before interpolation. Narrow C0 Matérn peaks keep their centres.
  At the uniform sampling limit, additional points resolve both flanks.
  Integrate over the returned log times because the spacing can vary.
- The BHT upper-limit comparison retries recoverable numerical failures.
  Each component reports `interior`, `at_limit` or `undetermined`. If the
  main search did not converge or the limit could not be resolved, the
  original fit remains available with its exit flag and a warning. The GUI
  and both export headers identify the affected part.

## Export and testing

- A missing output folder is rejected before a temporary file is opened.
- GUI tests preserve pre-existing figures and check that saved PNGs decode
  and contain a visible image. Maximization checks the actual client area.
  Windows file locking is tested separately from a missing destination.
- Use a fresh desktop MATLAB session for the graphics tests. See the
  [user guide](docs/USER_GUIDE.md) for the full input and export rules.
