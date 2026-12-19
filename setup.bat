@echo off
REM One-command environment build (Windows 11, Python 3.12 from python.org)
py -3.12 -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || exit /b 1
python -c "import torch, flwr, opacus, art, sqlcipher3, pandas, pandera; print('Environment OK:', 'torch', torch.__version__, '| flwr', flwr.__version__, '| opacus', opacus.__version__, '| ART', art.__version__)"
