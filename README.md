# ND-WCA Multi-Relay Placement

This repository contains the source code, experimental data, result tables, and figures associated with the study of metaheuristic algorithms for a two-hop wireless multi-relay placement problem, with particular attention to the Water Cycle Algorithm (WCA) and its nonlinear-threshold variant (ND-WCA).

## Repository contents

```text
.
├── code/          # Python source code and experiment/reporting scripts
├── paper/         # Manuscript files supplied with the project
├── results/       # Results from the initial (version 1) experiments
├── results_v2/    # Raw runs, summaries, statistical tests, and revised-study figures
├── figures/       # Figures from the initial study
├── README.md
├── requirements.txt
└── .gitignore
```

The revised manuscript is available in `paper/ND-WCA_multi-relay_revised.docx` and `paper/ND-WCA_multi-relay_revised.pdf`. The earlier manuscript file is retained for reference and should not be confused with the revised version.

## Revised study (version 2)

The version-2 experiment runner is `code/relay_v2.py`. Its source defines 20 test scenarios (10 layouts for each of K = 4 and K = 6), 10 independent runs per algorithm and scenario, a population size of 30, and a budget of 10,000 function evaluations per run. The runner appends completed runs to JSON Lines files so that experiments can be resumed.

The tuning stage uses separate tuning scenarios and is distinct from the 20 test scenarios. The main-stage parameter is read from `results_v2/dstar.txt`; the value currently stored in that file is `10`. Confirm that this value and all reported settings agree with the final manuscript before reproducing or submitting the study.

## Requirements

- Python 3.12 (the version specified in the project notes)
- NumPy
- SciPy
- pandas
- Matplotlib

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Running version-2 experiments

Run the commands below from the `code` directory.

1. Run or resume the tuning stage. Repeat the command as needed; each invocation processes pending jobs up to the time budget (here, 270 seconds).

```bash
python relay_v2.py tune 270
```

2. Check the selected `d_init` value and ensure that `results_v2/dstar.txt` contains the intended value. The repository currently contains `10`. Do not change it unless the tuning procedure and manuscript justify the change.

3. Run or resume the main experiments:

```bash
python relay_v2.py main 270
```

Repeat the main command until the runner reports that all jobs have been completed. The raw main-stage runs are stored in `results_v2/main_runs.jsonl`.

4. Generate summary tables, statistical comparisons, and the convergence and box plots from the completed main-stage run file:

```bash
python report_v2.py
```

The reporting script reads `results_v2/main_runs.jsonl` and writes derived outputs to `results_v2/`. Run it only after the main-stage data are complete.

**Windows note:** If using Command Prompt, change to the repository's `code` directory first with `cd code`. The relative paths in the scripts are resolved from the script locations.

## Results and reproducibility

- `results/` contains outputs associated with the initial experiments.
- `results_v2/` contains version-2 raw run records, the selected-parameter file, summary CSV files, statistical-test outputs, diagnostics, and figures.
- `figures/` contains figures associated with the initial study.
- `results_v2/figs/` contains figures associated with the revised study.

For reproducibility, retain the raw run files, scenario definitions, parameter settings, random seeds, dependency versions, and exact source-code revision used to generate each reported table and figure. Before publication, cross-check every manuscript table and figure against the corresponding repository output.

## Scope and implementation notes

The Python implementation should be treated as the implementation provided in this repository. Do not assume that its random-number streams exactly reproduce MATLAB results or that independently implemented algorithms are bit-for-bit identical to other software packages. Any implementation-specific differences and limitations should be described accurately in the manuscript.

## Code availability

The source code and experimental materials for this study are publicly available at:

https://github.com/20amin24/ND-WCA-Multi-Relay-Placement

## Citation

If you use this repository, cite the associated manuscript only after its bibliographic details and publication status have been finalized. Do not describe an unpublished manuscript as a published article.

## Contact

For questions about the code or experimental materials, please open an issue in this GitHub repository.
