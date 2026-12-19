@echo off
REM Proof of setup: generate data, load into encrypted home stores, profile, run Arm A baseline, run setup checks
call .venv\Scripts\activate.bat
cd src
python generate_synthetic.py || exit /b 1
python ingest.py || exit /b 1
python profile_data.py || exit /b 1
python baseline_centralized.py || exit /b 1
python ledger.py || exit /b 1
cd ..
python compliance\test_setup_controls.py
