"""Clipping, the per-home noise share, and secure aggregation with pairwise masks."""
import hashlib

import numpy as np
import torch
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

SCALE = 2 ** 20  # fixed-point: one unit is about 1e-6
RAW = (Encoding.Raw, PublicFormat.Raw)


def clip(u: torch.Tensor, c: float) -> torch.Tensor:
    """Scale each row of u so that its L2 norm is at most c."""
    norm = u.norm(dim=-1, keepdim=True)
    return u * torch.clamp(c / norm.clamp_min(1e-12), max=1.0)


def noise_share(u: torch.Tensor, sigma: float, c: float, m: int, gen: torch.Generator) -> torch.Tensor:
    """Add one home's share, N(0, sigma^2 c^2 / m), so that m shares sum to N(0, sigma^2 c^2)."""
    return u + torch.randn(u.shape, generator=gen, dtype=u.dtype) * (sigma * c / m ** 0.5)


def encode(v: torch.Tensor) -> np.ndarray:
    """Real numbers -> integers modulo 2^32."""
    return np.round(v.double().numpy() * SCALE).astype(np.int64).astype(np.uint32)


def decode(s: np.ndarray) -> torch.Tensor:
    return torch.tensor(s.astype(np.int32).astype(np.float64) / SCALE, dtype=torch.float32)


class MaskingHome:
    """One home in one round. Agrees a secret with every other home (X25519) and expands it with ChaCha20."""

    def __init__(self, index: int):
        self.index = index
        self._key = X25519PrivateKey.generate()
        self.public = self._key.public_key().public_bytes(*RAW)

    def _mask(self, peer_public: bytes, dim: int) -> np.ndarray:
        secret = self._key.exchange(X25519PublicKey.from_public_bytes(peer_public))
        seed = hashlib.sha256(secret).digest()
        stream = Cipher(algorithms.ChaCha20(seed, bytes(16)), mode=None).encryptor().update(bytes(4 * dim))
        return np.frombuffer(stream, dtype=np.uint32)

    def message(self, v: torch.Tensor, publics: list) -> np.ndarray:
        """The only thing that leaves the home: encoded vector plus masks that cancel in the sum."""
        out = encode(v)
        for j, pub in enumerate(publics):
            if j != self.index:
                m = self._mask(pub, len(out))
                out = out + m if j > self.index else out - m
        return out


def secure_sum(vectors: torch.Tensor) -> tuple:
    """Run the protocol for all rows of vectors. Returns (decoded sum, messages the coordinator saw)."""
    homes = [MaskingHome(i) for i in range(len(vectors))]
    publics = [h.public for h in homes]
    messages = [h.message(v, publics) for h, v in zip(homes, vectors)]
    total = np.zeros(vectors.shape[1], dtype=np.uint32)
    for msg in messages:
        total = total + msg
    return decode(total), messages


def plain_sum(vectors: torch.Tensor) -> torch.Tensor:
    """Same fixed-point sum without masks (used by the ablation and the 1,000-home scale runs)."""
    total = np.zeros(vectors.shape[1], dtype=np.uint32)
    for v in vectors:
        total = total + encode(v)
    return decode(total)
