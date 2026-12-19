"""Shared helpers: config loading, seeding and key access."""
import os
import random
import secrets
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
KEYRING_SERVICE = "hhpa-mac5043"


def load_config(name: str) -> dict:
    with open(ROOT / "configs" / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_secret(name: str) -> str:
    """Return a secret from the OS keystore (Windows Credential Manager on Windows).

    The secret is created on first use with a cryptographically random value.
    If no OS keystore is available (for example a headless Linux test machine),
    the value is read from an environment variable of the same name, upper-cased.
    Secrets are never written to the repository.
    """
    env_name = name.upper()
    try:
        import keyring
        from keyring.errors import NoKeyringError
        try:
            value = keyring.get_password(KEYRING_SERVICE, name)
            if value is None:
                value = secrets.token_hex(32)
                keyring.set_password(KEYRING_SERVICE, name, value)
            return value
        except NoKeyringError:
            pass
    except ImportError:
        pass
    value = os.environ.get(env_name)
    if not value:
        raise RuntimeError(f"No OS keystore found and environment variable {env_name} is not set")
    return value
