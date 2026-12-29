import os
import sys
from pathlib import Path

os.environ.setdefault("HMAC_KEY", "11" * 32)   # used only where no OS keystore exists
os.environ.setdefault("DB_KEY", "22" * 32)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
