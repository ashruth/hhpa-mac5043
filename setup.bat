@echo off
REM One-command environment build (Windows 11, Python 3.12 from python.org)
cd /d "%~dp0"
py -3.12 -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || exit /b 1
REM dp-accounting pins an old typing-extensions that PyTorch cannot use, so it is installed without dependencies
pip install --no-deps dp-accounting==0.7.0 || exit /b 1
python -c "import torch, opacus, sqlcipher3, pandas, pandera, scipy, dp_accounting; print('Environment OK:', 'torch', torch.__version__, '| opacus', opacus.__version__, '| scipy', scipy.__version__)"
