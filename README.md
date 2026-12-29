# Household-Year Privacy Accounting for Smart-Meter Load Forecasting (MAC5043)

**Problem.** Federated load forecasting keeps smart-meter readings at home, but its privacy is rarely measured and nobody limits how much privacy one household loses over a billing year.

**This repository** builds and tests the pipeline from Assignments 1 and 2: an encrypted, pseudonymised store in each home, federated forecasting with household-level differential privacy and secure aggregation, a ledger that enforces a yearly budget, two attacks, and the compliance tests. It produces every table and figure of the Case Study Report (tag `v1.0-final`).

## Set up (one command, Python 3.12)
| Windows 11 | macOS / Linux |
|---|---|
| `setup.bat` | `./setup.sh` |

## Reproduce everything (one command)
| Windows 11 | macOS / Linux |
|---|---|
| `experiments\run_all.bat` | `./experiments/run_all.sh` |

The raw result of every run is committed in `results/raw/`. By default the script rebuilds the data, runs the unit tests and compliance tests, and regenerates all tables and figures from those raw results (a few minutes). To train and attack everything again from the start, add `--fresh` (about three hours on two CPU cores).

Seeds are fixed in `configs/`. The same machine gives identical results. A different processor can change the fourth decimal, because floating-point sums are ordered differently.

## Short demo
`experiments\demo.bat` (or `experiments/demo.sh`) shows ingestion, one private run, one attack and the compliance tests.

## Where each result comes from
| Report item | Script | Raw result | Output |
|---|---|---|---|
| Pilot (clipping, learning rate) | `src/runs.py pilot` | `results/raw/pilot_*.json` | `results/tables/pilot_*.csv` |
| Accuracy, ablation, regions, homes | `src/runs.py main` | `results/raw/{A,B,C,D,clip,local}*.json` | `utility.csv`, `ablation.csv`, `regions.csv`, `fig_tradeoff.png`, `fig_curves.png`, `fig_homes.png` |
| Larger federations | `src/runs.py scale` | `results/raw/scale*.json` | `scale.csv`, `fig_scale.png` |
| Membership inference | `src/runs.py shadow`, `src/attack_membership.py` | `results/raw/membership.json` | `membership.csv`, `fig_attacks.png` |
| Gradient inversion | `src/attack_inversion.py` | `results/raw/inversion.json` | `inversion.csv`, `fig_inversion.png` |
| Time, traffic, memory | `src/efficiency.py` | `results/raw/efficiency.json` | `efficiency.csv`, `fig_cost.png` |
| Significance tests, hypotheses | `src/analyse.py` | all of the above | `tests.csv`, `h1.csv`, `results/numbers.json` |
| Compliance tests | `compliance/run_compliance.py` | - | `compliance/compliance.log` |

## Structure
| Path | Content |
|---|---|
| `configs/` | Seeds, model, training, privacy and pilot settings |
| `src/` | Data layer, ledger, privacy layer, federated training, attacks, analysis, figures |
| `tests/` | Unit tests of the privacy controls |
| `compliance/` | Compliance tests and logs, privacy notice, record of processing, DPIA |
| `experiments/` | One-command scripts and the demo |
| `results/` | Raw results, tables and figures |

## Keys and secrets
Two master keys are created on first run and kept in the OS keystore (service `hhpa-mac5043`) through `keyring`. Each home's pseudonym key and database key are derived from them. On a machine without a keystore, set `HMAC_KEY` and `DB_KEY` as environment variables. No key, database, raw reading or model file is committed.

## Data
See `data/README.md`. All homes are synthetic. No real personal data are used.

## AI-assistance declaration
Claude (Anthropic) drafted the code in this repository, ran the experiments behind the committed results and drafted the report text. I reviewed the code and text and ran the repository myself. Consensus AI helped to find peer-reviewed papers.
