# Quantitative Stratigraphy Toolkit

Five independent quantitative stratigraphy methods (CONOP, UAM, HORSE, AEO, RASC),
the `sim5` synthetic benchmark, and read-only comparison scripts.

Repository: https://github.com/zsh-zsh-zsh/Quantitative_Stratigraphy_Toolkit
License: MIT License (see `LICENSE`).

## Contents

- `USER_GUIDE.html` — full usage guide: input data format, method descriptions, commands, parameters and outputs.
- `methods/` — source code and run scripts for the five methods (`CONOP`, `UAM`, `HORSE`, `AEO`, `RASC`).
- `comparison/` — read-only cross-method comparison scripts.
- `simulation/` — `sim5` synthetic dataset, method configs, generator, runner and truth-based evaluation scripts.

## Quick start

From this folder:

```bash
# Build the C++ cores used by CONOP and HORSE
py -3.14 methods/CONOP/scripts/build_core.py
py -3.14 methods/HORSE/scripts/build_core.py

# Run all five methods on the bundled sim5 dataset
py -3.14 simulation/scripts/run_all_methods.py

# Run the read-only comparison and truth-based evaluation (R)
LC_ALL=C "/c/Program Files/R/R-4.5.1/bin/Rscript.exe" --vanilla simulation/scripts/run_simulation_analysis.R
```

Method outputs are written to `simulation/results/sim5/`. Open `USER_GUIDE.html`
for requirements, custom configurations, adjustable parameters and output details.

## Submission information (Computers & Geosciences)

- **Manuscript:** Five quantitative stratigraphy methods (CONOP, UAM, HORSE, AEO and RASC): reproducible implementations, cross-method comparison and synthetic evaluation.
- **Code name and version:** Quantitative Stratigraphy Toolkit, version 1.0.0.
- **License:** MIT License (https://opensource.org/licenses/MIT).
- **Public repository:** https://github.com/zsh-zsh-zsh/Quantitative_Stratigraphy_Toolkit
- **Contact:** Shuhan Zhang, School of Earth Sciences and Engineering, Nanjing University, Nanjing 210023, China. E-mail: shzhang@nju.edu.cn. ORCID: https://orcid.org/0000-0002-9441-6386.
- **Hardware requirements:** A standard x86-64 computer; the reported runs used a Windows 11 Pro x64 workstation (AMD Ryzen 9 9950X, 254 GB RAM).
- **Program language:** Python 3.14, R 4.5.1 and C++.
- **Software required:** NumPy, pandas, SciPy and Matplotlib; jsonlite, ggplot2, patchwork, ragg and ggtext; a C++ compiler (Rtools 4.5 g++ 14.2.0 on Windows).
- **Program size:** 53 files (0.92 MB), including about 15,400 lines of Python, R and C++ code.
- **Data availability:** The synthetic benchmark, five method modules, run outputs and comparison and evaluation scripts are openly available in this repository; no external empirical data were used.
- **Code availability:** The source codes are available for downloading at the link: https://github.com/zsh-zsh-zsh/Quantitative_Stratigraphy_Toolkit.
