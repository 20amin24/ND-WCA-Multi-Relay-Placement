ND-WCA relay placement: Python port, experiments, figures and manuscript

code/     Python scripts (NumPy, SciPy, pandas, matplotlib). Keep them in one folder.
  hho_relay.py     scenario + objective of the original single-relay case, HHO
  relay_all.py     ND-WCA, WCA, PSO, GWO, WOA + original single-relay experiment (python relay_all.py)
  relay_multi.py   multi-relay two-hop model, objective, 4-config study (python relay_multi.py)
  relay_multi2.py  main study of the paper: 12 scenarios x 10 algorithms x 15 runs (python relay_multi2.py, ~50 min on 2 cores)
  make_figs.py     Figure 2 (thresholds) and Figure 3 (map)
results/  CSV tables and logs
  relay_*.csv      original single-relay results (all algorithms tie at 109.138 Mbps)
  multi_*.csv      first multi-relay study (K = 3..6, one layout, 30 runs)
  ext_*.csv        main study (Tables 1 and 2 of the paper)
figures/  PNG figures
paper/    manuscript (Word). Figures 1 and 4 (diagrams) are in the online doc and in the Word export.
Note: MATLAB random streams are not reproduced; CMA-ES is a own implementation; reference list needs verification.


=== VERSION 2 (revised study, Dec 12 2026) ===
paper/ND-WCA_multi-relay_revised.docx  revised manuscript (comparative framing, native Word equations)
results_v2/    raw runs (tune_runs.jsonl, main_runs.jsonl), tables_v2.json, csv summaries, figs/ (Figures 1-6)
code/relay_v2.py          resumable runner:  python relay_v2.py tune 270 ;  echo -n 10 > results_v2/dstar.txt ;  python relay_v2.py main 270   (repeat until finished)
code/report_v2.py, make_figs_v2.py, make_diagrams_v2.py   tables, tests, figures
Changes vs v1: relay 40 dBm / BS 37 dBm; 20 test scenarios (seeds 2026-2035); tuning layouts seeds 9001-9004;
d_init parameterised (WCA/ND-WCA); MaxFEs 10,000 and 10 runs (reduced to fit one CPU core, ~80 min main study).
Python 3.12, NumPy, SciPy, pandas, matplotlib. v1 files (results/, figures/, paper/ND-WCA_relay_paper.docx) kept for reference.
