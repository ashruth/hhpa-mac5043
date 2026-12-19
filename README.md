# Household-Year Privacy Accounting for Smart-Meter Load Forecasting (MAC5043)

**Problem.** Federated load forecasting keeps smart-meter readings at home, but its privacy is rarely measured and nobody limits how much privacy one household loses over a billing year.
**This repository** implements the pipeline proposed in Assignment 1: an encrypted, pseudonymised home-node store, federated forecasting with client-level differential privacy and secure aggregation, and a privacy ledger that enforces a household-year budget.

## Set up (one command, Windows 11, Python 3.12)
```
setup.bat
```

## Run the proof of setup
```
experiments\run_all.bat
```
Steps: generate 100 synthetic Malaysian households calibrated to DOSM data, ingest them into one SQLCipher store per home (HMAC pseudonyms), profile the data, train the non-private centralized baseline (Arm A), run the privacy-ledger self-test, run the setup compliance checks.

## Expected outputs
- `results/profile.json`, `results/fig_profile.png`: dataset profile
- `results/baseline_metrics.json`: Arm A test RMSE and MAE (kWh), run times
- `compliance/setup_checks.log`: PASS/FAIL for encryption and pseudonymisation checks

## Keys and secrets
The HMAC pseudonymisation key and the database key are created on first run and stored in Windows Credential Manager (service `hhpa-mac5043`) through the `keyring` library. They are never written to the repository; `.gitignore` excludes `.env`, `*.key`, `secrets/`, `*.db` and `data/raw/`.

## Repository structure
| Path | Content |
|---|---|
| `configs/` | One configuration file per experiment (seed, homes, model, epochs) |
| `src/` | Generator, ingestion and pseudonymisation, encrypted home store, model, baseline, privacy ledger |
| `experiments/` | `run_all.bat` / `run_all.sh` reproduce every result |
| `results/` | Metrics (JSON) and figures |
| `compliance/` | Setup checks; ROPA, DPIA and verification scripts added in WP5 |
| `data/README.md` | Dataset sources and licences |

## Data licences
DOSM electricity consumption: CC BY 4.0. REFIT: CC BY 4.0. No real personal data are used.

## AI-assistance declaration
Code in this repository was drafted with Claude (Anthropic) and reviewed, run and tested by the student, who can explain every line.
