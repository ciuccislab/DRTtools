# Area-specific unit test fixtures

Files exchanged between DRTtools and pyDRTtools for area-specific data. Two
are complete; the pyDRTtools files are shortened to a few rows, with their
header lines kept.

| File | Origin | Content |
|---|---|---|
| `area_minus.csv` | unchanged | 41 frequencies, 100 kHz to 0.1 Hz, columns `freq (Hz),Zreal (mOhm cm^2),-Zimag (mOhm cm^2)` |
| `mat_area.csv` | unchanged | An `export_fit_eis` file of DRTtools for `area_minus.csv`: header `# impedance_unit: Ω cm²`, `# impedance_unit_source: mΩ cm²`, columns `observation_frequency_hz, mu_Z_re_ohm, ...` |
| `py_area.csv` | rows 1, 5, 9, … 41 of the 41 data rows | A pyDRTtools fitted export of the same data in Ω cm²: three key-value lines, then `freq,mu_Z_re,mu_Z_im,Z_re_res,Z_im_res`. The file names no unit |
| `py_area.csv.metadata.json` | unchanged (`py_area.csv.metadata.json`) | The pyDRTtools companion file of the full `py_area.csv`; it holds `"impedance_unit": "Ω cm²"` |
| `py_portable_area_csv.csv` | rows 1, 5, 9, … 41 | The three-column exchange file of the same fit: `freq (Hz),Zreal (Ohm cm^2),Zimag (Ohm cm^2)` |
| `py_drt_ohm.csv` | the 8 key-value lines, the column-name row and rows 1, 41, 81, … 401 of the 415 data rows | A pyDRTtools DRT export: `L,<value>,,`, `R,<value>,,`, ..., then the columns `L,R,tau,gamma` |

`test_import.m` and `test_export.m` use these files: the area-specific
round trip (`area_minus.csv`, `mat_area.csv`), the refusal of a DRT table
(`py_drt_ohm.csv`) and the reading of pyDRTtools files (`py_area.csv`,
`py_portable_area_csv.csv`).
