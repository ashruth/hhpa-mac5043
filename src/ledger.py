"""PR3: per-household privacy ledger using the Opacus RDP accountant.

Each home records one accountant step for every round it joins. Before joining,
the home checks that the household-year epsilon after the round stays within
the yearly cap (FR5). Used from WP3 onwards; runnable now as a self-test.
"""
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


class PrivacyLedger:
    def __init__(self, noise_multiplier: float, sample_rate: float, eps_year: float, delta: float = 1e-5):
        self.sigma, self.q, self.cap, self.delta = noise_multiplier, sample_rate, eps_year, delta
        self.acc = RDPAccountant()

    def epsilon(self) -> float:
        return self.acc.get_epsilon(self.delta) if self.acc.history else 0.0

    def can_join(self) -> bool:
        trial = RDPAccountant()
        trial.history = list(self.acc.history) + [(self.sigma, self.q, 1)]
        return trial.get_epsilon(self.delta) <= self.cap

    def record_round(self) -> None:
        self.acc.step(noise_multiplier=self.sigma, sample_rate=self.q)


def calibrate_sigma(eps_year: float, sample_rate: float, rounds: int, delta: float = 1e-5) -> float:
    """Smallest noise multiplier that keeps the household-year epsilon within eps_year."""
    return get_noise_multiplier(target_epsilon=eps_year, target_delta=delta, sample_rate=sample_rate,
                                steps=rounds, accountant="rdp")


if __name__ == "__main__":
    for eps in (1, 2, 5, 10, 20):
        s = calibrate_sigma(eps, sample_rate=0.2, rounds=100)
        led = PrivacyLedger(s, 0.2, eps)
        accounted = 0
        for _ in range(100):
            if led.can_join():
                led.record_round(); accounted += 1
        print(f"eps_year={eps:>2}: sigma={s:.3f}, rounds accounted={accounted}, ledger epsilon={led.epsilon():.3f}")
