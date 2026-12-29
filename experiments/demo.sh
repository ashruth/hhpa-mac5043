#!/usr/bin/env bash
# Short live demo for the video (about 3 minutes). Steps: ingest, one private run, one attack, compliance tests.
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONWARNINGS=ignore
export PYTHONUTF8=1
cd src
echo
echo "=== 1. INGEST: 100 homes into encrypted stores ==="
python generate_synthetic.py
python ingest.py
python demo.py store
read -p "Press Enter"
echo
echo "=== 2. EXPERIMENT: one private training run, epsilon 10 ==="
python demo.py train
read -p "Press Enter"
echo
echo "=== 3. ATTACK: rebuild a week of readings from one gradient ==="
python demo.py attack
read -p "Press Enter"
echo
echo "=== 4. COMPLIANCE: all verification tests ==="
cd ..
python compliance/run_compliance.py
