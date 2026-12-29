#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps dp-accounting==0.7.0
echo "On a machine without an OS keystore, set HMAC_KEY and DB_KEY to random hex strings (openssl rand -hex 32)."
