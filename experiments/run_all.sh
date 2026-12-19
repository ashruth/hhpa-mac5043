#!/usr/bin/env bash
# Same steps as run_all.bat for macOS/Linux
set -e
source .venv/bin/activate
cd src
python generate_synthetic.py
python ingest.py
python profile_data.py
python baseline_centralized.py
python ledger.py
cd ..
python compliance/test_setup_controls.py
