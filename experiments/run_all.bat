@echo off
REM One command: every result, table and figure of the Case Study (Windows 11).
REM Runs are skipped if results\raw\ already holds them. For a full re-run: experiments\run_all.bat --fresh
cd /d "%~dp0.."
call .venv\Scripts\activate.bat
if "%1"=="--fresh" rmdir /s /q results\raw results\models
set PYTHONWARNINGS=ignore
set PYTHONUTF8=1
python -m pytest tests -q || exit /b 1
cd src
python generate_synthetic.py || exit /b 1
python ingest.py || exit /b 1
python profile_data.py || exit /b 1
python baseline_centralized.py || exit /b 1
python ledger.py || exit /b 1
python runs.py pilot main shadow scale || exit /b 1
if not exist ..\results\raw\membership.json python attack_membership.py || exit /b 1
if not exist ..\results\raw\inversion.json python attack_inversion.py || exit /b 1
if not exist ..\results\raw\efficiency.json python efficiency.py || exit /b 1
cd ..
python compliance\test_setup_controls.py || exit /b 1
python compliance\run_compliance.py || exit /b 1
cd src
python analyse.py || exit /b 1
python figures.py || exit /b 1
cd ..
