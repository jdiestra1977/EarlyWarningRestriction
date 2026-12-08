# Early warning from highly connected people lets temporary restrictions contain epidemics

Code for the article by Jose L. Herrera-Diestra, Amera Al-Amery, and
Melissa Zeynep Ertem (submitted to *PNAS Nexus*).

The Python package `hubsim` simulates a discrete-time SIR epidemic on
contact networks and applies a temporary restriction that is triggered by
sentinels, by perfect surveillance of the whole population, or on fixed
calendar days. The R scripts summarize the simulations and draw every
figure in the main text and SI Appendix.

```
Python (src/hubsim, scripts/)  ->  data/processed/  ->  R (R/)  ->  figures/
```

## Layout

| Path | Contents |
|---|---|
| `src/hubsim/` | Simulation package (networks, calibration, epidemic model, sentinels, trigger sweep) |
| `scripts/` | Command-line entry points for each simulation run |
| `tests/` | Unit tests (`pytest`) |
| `R/trigger/` | Analysis and figures for the sentinel-triggered restriction study |
| `R/figure_conceptual.R` | Fig. 1 |
| `R/R/` | Shared helpers (data readers, statistics, plot theme) |

## Setup

Python 3.10 or later:

```bash
pip install -e ".[dev]"
pytest
```

R 4.x:

```bash
Rscript R/install_packages.R
```

Run the R scripts with the working directory set to the folder that holds
this README. Each script checks this at the top and stops with a message
otherwise.

## 1. Simulations

All runs use `master_seed = 2026`, so they are reproducible. The trigger
runs take several hours each with 5 workers.

Main model (exponential degree distribution, N = 10,000, restriction that
thins contacts to mean degree 4, 1,000 outbreaks per R0):

```bash
python scripts/run_trigger.py --replicates 1000 --workers 5
```

Sensitivity analyses (1,000 replicates each):

```bash
# Population size
python scripts/run_trigger.py --replicates 1000 --workers 5 --n-nodes 2500
python scripts/run_trigger.py --replicates 1000 --workers 5 --n-nodes 5000
python scripts/run_trigger.py --replicates 1000 --workers 5 --n-nodes 20000
# Weaker restrictions
python scripts/run_trigger.py --replicates 1000 --workers 5 --mean-degree-restricted 6
python scripts/run_trigger.py --replicates 1000 --workers 5 --mean-degree-restricted 8
# Erdos-Renyi restriction
python scripts/run_trigger.py --replicates 1000 --workers 5 --restriction-mechanism rewire
# Other networks with the same mean degree
python scripts/run_trigger.py --replicates 1000 --workers 5 --baseline-distribution poisson --mean-degree-baseline 11.5
python scripts/run_trigger.py --replicates 1000 --workers 5 --baseline-distribution poisson --mean-degree-baseline 11.5 --mean-degree-restricted 2.9
python scripts/run_trigger.py --replicates 1000 --workers 5 --baseline-distribution powerlaw --mean-degree-baseline 11.5
```

Output goes to `data/processed/trigger_v2/` as
`<stem>_{replicates,triggers,outcomes}.parquet`.

The effective reproduction numbers during the restriction (Materials and
Methods, SI Appendix) come from a short script that builds networks and
simulates no epidemics:

```bash
mkdir -p results
python scripts/restricted_reff.py > results/restricted_reff_output.txt
```

The processed outputs used in the article are archived separately (see
the Data Availability statement), so the figures can be rebuilt without
rerunning the simulations. Place the `trigger_v2/` folder in
`data/processed/`.

## 2. Figures and tables

Create the output folders, then run the scripts from the repository root
(or line by line in RStudio):

```bash
mkdir -p figures results
Rscript R/figure_conceptual.R
Rscript R/trigger/analysis_trigger.R
Rscript R/trigger/sensitivity_trigger.R
Rscript R/trigger/collapse_test.R
Rscript R/trigger/analytic_check.R
Rscript R/trigger/analytic_sentinel_size.R
```

The analysis scripts also write their key tables to `results/*_output.txt`.

| Figure or table | Script | Output file |
|---|---|---|
| Fig. 1 | `R/figure_conceptual.R` | `figure_conceptual_R.png` |
| Fig. 2 | `R/trigger/analysis_trigger.R` | `figure_trigger_calendar.png` |
| Fig. 3 | `R/trigger/analysis_trigger.R` | `figure_trigger_start_share.png` |
| Fig. 4 | `R/trigger/analysis_trigger.R` | `figure_trigger_containment_by_start.png` |
| Fig. 5 | `R/trigger/analysis_trigger.R` | `figure_trigger_containment.png` |
| Fig. 6 | `R/trigger/analysis_trigger.R` | `figure_trigger_network.png` |
| Figs. S1, S2 | `R/trigger/sensitivity_trigger.R` | `figureS_trigger_calendar_network.png`, `figureS_trigger_calendar_size.png` |
| Figs. S3, S4, S5 | `R/trigger/analysis_trigger.R` | `figure_trigger_frontier_R0_{2,2.5,3}.png` |
| Figs. S6, S7 | `R/trigger/sensitivity_trigger.R` | `figureS_trigger_weaker_restriction.png`, `figureS_trigger_cutoff.png` |
| Fig. S8 | `R/trigger/analytic_check.R` | `figureS_analytic_containment.png` |
| Figs. S9, S10, S11 | `R/trigger/analytic_sentinel_size.R` | `figureS_analytic_alarm.png`, `figureS_analytic_chain.png`, `figureS_analytic_size.png` |
| Tables S1, S2, S3 | `R/trigger/analysis_trigger.R` | `trigger_output.txt` (`size_sensitivity`, `reference_waves`, `false_alarms`) |
| Table S4 | `R/trigger/collapse_test.R` | `collapse_test_output.txt` |
| Table S5 | `R/trigger/analytic_check.R` | `analytic_check_output.txt` |

## Contact

Jose L. Herrera-Diestra, Department of Mathematics, Tarleton State
University (jherreradiestra@tarleton.edu).
