#!/usr/bin/env bash
# One command: every result, table and figure of the Case Study (macOS/Linux).
# Runs are skipped if results/raw/ already holds them. For a full re-run: ./experiments/run_all.sh --fresh
set -e
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
[ "$1" = "--fresh" ] && rm -rf results/raw results/models
export PYTHONWARNINGS=ignore
python -m pytest tests -q
cd src
python generate_synthetic.py
python ingest.py
python profile_data.py
python baseline_centralized.py
python ledger.py
python runs.py pilot main shadow scale
[ -f ../results/raw/membership.json ] || python attack_membership.py
[ -f ../results/raw/inversion.json ] || python attack_inversion.py
[ -f ../results/raw/efficiency.json ] || python efficiency.py
cd ..
python compliance/test_setup_controls.py
python compliance/run_compliance.py
cd src
python analyse.py
python figures.py
