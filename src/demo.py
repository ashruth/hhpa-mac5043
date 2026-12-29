"""Three short steps for the demonstration video: store, train, attack."""
import sys

import sqlcipher3
import torch

import home_store as hs
from data import Homes, errors, load_from_stores
from federated import train_federated
from model import init_vector, predict
from runs import CFG


def store():
    path = sorted(hs.HOMES_DIR.glob("*.db"))[0]
    print("One home store:", path.name)
    print("First 32 bytes of the file (encrypted):", path.read_bytes()[:32].hex())
    try:
        hs.open_file(path, "00" * 32).execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlcipher3.DatabaseError as e:
        print("Opened with a wrong key ->", e)
    conn = hs.connect(path.stem)
    t = hs.list_partitions(conn)
    print(f"Opened with the right key -> {len(t)} day tables. First rows of {t[0]}:")
    for row in conn.execute(f"SELECT * FROM {t[0]} LIMIT 3"):
        print("  ", row)
    print("Consent on file:", hs.has_consent(conn))


def train():
    torch.set_num_threads(1)
    homes = Homes(load_from_stores()[0])

    def show(r, w, selected, ledgers):
        if r % 10 == 0:
            e = errors(homes.to_kwh(predict(w, homes.windows("test")[0])), homes, "test")["rmse"]
            print(f"round {r:>3}  {int(selected.sum()):>2} homes joined  epsilon spent {ledgers[0].outsider():5.2f} of 10  test RMSE {e:.4f} kWh", flush=True)
    r = train_federated(homes, 42, CFG, eps_year=10, clip_norm=CFG["clip_norm"][10], on_round=show)
    print("Would the ledger allow round 101?", r.ledgers[0].can_join())


def attack():
    from attack_inversion import TOP, gradient, invert
    from ledger import calibrate_sigma
    from privacy import clip, noise_share
    torch.set_num_threads(1)
    homes = Homes(load_from_stores()[0])
    x, y = (t.double() for t in homes.windows("train"))
    mu, sd = homes.mu[0].double(), homes.sd[0].double()
    w = init_vector(42).double()[None]
    g = gradient(w.clone(), x[0, 100][None, None], y[0, 100][None, None]).detach()
    noised = noise_share(clip(g, CFG["clip_norm"][10]), calibrate_sigma(10, 0.2, 100), CFG["clip_norm"][10], 20, torch.Generator().manual_seed(1))
    truth = torch.cat([x[0, 100], y[0, 100][None]]) * sd + mu
    day = homes.load[:, :273].mean((0, 1)).double()
    guess = day * (mu / day.mean())
    print("Real readings, first six half-hours of an evening:", [round(v, 2) for v in truth[0, 36:42].tolist()])
    for name, vec in (("raw gradient", g), ("clipped + noised (epsilon 10)", noised)):
        z, _ = invert(w.clone(), vec, (guess - mu) / sd, (-mu / sd).item(), ((TOP - mu) / sd).item(), seed=0, restarts=1)
        rec = z * sd + mu
        print(f"From the {name}: {[round(v, 2) for v in rec[0, 36:42].tolist()]}  error {(rec - truth).pow(2).mean().sqrt():.3f} kWh", flush=True)


if __name__ == "__main__":
    {"store": store, "train": train, "attack": attack}[sys.argv[1]]()
