# ND-WCA Multi-Relay Placement

Research code and experimental materials for studying metaheuristic methods on a two-hop wireless relay-placement problem, with particular attention to the Water Cycle Algorithm (WCA) and its nonlinear-threshold variant (ND-WCA).

> **Repository status:** The repository structure and documentation are being prepared. The source-code, manuscript, and result files must be present in their respective folders before this repository can be considered a complete reproducibility package. The folder descriptions below document the intended organization; they do not imply that every listed file is currently available.

## Project organization

```text
.
├── code/
│   ├── hho_relay.py
│   ├── relay_all.py
│   ├── relay_multi.py
│   ├── relay_multi2.py
│   ├── relay_v2.py
│   ├── report_v2.py
│   ├── make_figs.py
│   ├── make_figs_v2.py
│   └── make_diagrams_v2.py
├── paper/
│   ├── ND-WCA_relay_paper.docx
│   ├── ND-WCA_multi-relay_revised.docx
│   └── ND-WCA_multi-relay_revised.pdf
├── results/
├── results_v2/
│   └── figs/
├── figures/
├── README.md
├── requirements.txt
└── .gitignore
```

## Study versions

### Version 1 — initial experiments

The initial package contains scripts for the single-relay and early multi-relay experiments, together with their result tables, logs, and figures. These files are retained as an earlier experimental version and should not be confused with the revised study.

### Version 2 — revised multi-relay study

The revised study uses a set of 20 test scenarios and a 10,000-function-evaluation budget with 10 independent runs per configuration, as described in the revised manuscript. It includes the resumable experiment runner, reporting and plotting utilities, raw run records, summary tables, statistical comparisons, and figures.

The exact experimental settings, parameter values, scenario definitions, and statistical procedures should be taken from the revised manuscript and the corresponding version-2 source files. Do not infer them from the version-1 files.

## Software requirements

- Python 3.12 (the version stated in the project notes)
- NumPy
- SciPy
- pandas
- Matplotlib

Install the listed Python packages with:

```bash
python -m pip install -r requirements.txt
```

## Running the experiments

Run commands from the directory containing the relevant Python script. For version 2, the project notes describe a resumable workflow using `relay_v2.py`:

```bash
python relay_v2.py tune 270
```

The main experiment is run using the project's documented `dstar.txt` setting and the `main` mode. Consult the comments and argument handling in the committed script before running it; the experiment may take substantial time and should not be started until the complete input files and dependencies are available.

## Results and reproducibility

- `results/` is reserved for version-1 tables and logs.
- `results_v2/` is reserved for version-2 raw runs, summary files, diagnostics, and figures.
- `figures/` is reserved for figures from the initial study.
- `results_v2/figs/` is reserved for figures from the revised study.

For a reproducible comparison, retain the raw run files, scenario definitions, parameter settings, random seeds, and exact source-code version used to generate each table and figure. Any differences between the manuscript and the committed results should be resolved before submission.

## Citation

If this repository is used in academic work, cite the associated manuscript after its bibliographic details and publication status have been finalized. Do not cite an unpublished or unverified journal reference as a published article.

## Contact

For questions about the code or experimental package, please open a GitHub issue in this repository.
