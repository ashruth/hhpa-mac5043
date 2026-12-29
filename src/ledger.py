"""Per-household privacy ledger (FR4, FR5, PR3) with the Opacus RDP accountant.

Counting rule: every round is recorded, whether or not the home was selected. The
accountant already includes the benefit of random selection (rate q), so recording
only the joined rounds would count that benefit twice and report too little.

Two figures are kept:
  outsider    sees the released model, not who took part -> all rounds at rate q
  coordinator knows who took part, so sampling hides nothing -> joined rounds at rate 1
"""
from functools import lru_cache

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


@lru_cache(maxsize=None)
def epsilon(sigma: float, q: float, steps: int, delta: float = 1e-5) -> float:
    if steps == 0:
        return 0.0
    acc = RDPAccountant()
    acc.history = [(sigma, q, steps)]
    return acc.get_epsilon(delta)


@lru_cache(maxsize=None)
def calibrate_sigma(eps_year: float, sample_rate: float, rounds: int, delta: float = 1e-5) -> float:
    """Smallest noise multiplier that keeps the household-year epsilon within eps_year."""
    return get_noise_multiplier(target_epsilon=eps_year, target_delta=delta, sample_rate=sample_rate,
                                steps=rounds, accountant="rdp")


class PrivacyLedger:
    def __init__(self, noise_multiplier: float, sample_rate: float, eps_year: float, delta: float = 1e-5):
        self.sigma, self.q, self.cap, self.delta = noise_multiplier, sample_rate, eps_year, delta
        self.rounds = 0
        self.joined = 0

    def outsider(self) -> float:
        return epsilon(self.sigma, self.q, self.rounds, self.delta)

    def coordinator(self) -> float:
        return epsilon(self.sigma, 1.0, self.joined, self.delta)

    def can_join(self) -> bool:
        """True if one more round would still be within the yearly cap."""
        return epsilon(self.sigma, self.q, self.rounds + 1, self.delta) <= self.cap

    def record_round(self, selected: bool) -> None:
        self.rounds += 1
        self.joined += int(selected)


if __name__ == "__main__":
    for eps in (1, 2, 5, 10, 20):
        s = calibrate_sigma(eps, sample_rate=0.2, rounds=100)
        led = PrivacyLedger(s, 0.2, eps)
        while led.can_join():
            led.record_round(selected=led.rounds % 5 == 0)
        print(f"eps_year={eps:>2}: sigma={s:.3f}, rounds allowed={led.rounds}, outsider={led.outsider():.3f}, "
              f"coordinator (joined {led.joined})={led.coordinator():.2f}")
