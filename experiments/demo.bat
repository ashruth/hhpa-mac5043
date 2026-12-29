@echo off
REM Short live demo for the video (about 3 minutes). Steps: ingest, one private run, one attack, compliance tests.
cd /d "%~dp0.."
call .venv\Scripts\activate.bat
set PYTHONWARNINGS=ignore
set PYTHONUTF8=1
cd src
echo.
echo === 1. INGEST: 100 homes into encrypted stores ===
python generate_synthetic.py
python ingest.py
python demo.py store
pause
echo.
echo === 2. EXPERIMENT: one private training run, epsilon 10 ===
python demo.py train
pause
echo.
echo === 3. ATTACK: rebuild a week of readings from one gradient ===
python demo.py attack
pause
echo.
echo === 4. COMPLIANCE: all verification tests ===
cd ..
python compliance\run_compliance.py
