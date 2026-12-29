"""Unit tests: each privacy control does what the design says. Run: python -m pytest tests -v"""
import numpy as np
import pytest
import sqlcipher3
import torch

import home_store as hs
from coordinator import Coordinator, ReleaseRefused
from data import Homes, extra_homes
from federated import train_federated
from ledger import PrivacyLedger, calibrate_sigma, epsilon
from model import DIM, SHAPES, LoadLSTM, forward_many, unflatten
from privacy import clip, encode, noise_share, plain_sum, secure_sum

CFG = dict(sample_rate=0.5, learning_rate=0.001, batch_size=32, local_epochs=1, rounds=4, delta=1e-5)


@pytest.fixture(scope="module")
def homes():
    return Homes(extra_homes(6, seed=5))


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(hs, "HOMES_DIR", tmp_path)
    pid = hs.pseudonym("MTR-0001")
    conn = hs.connect(pid)
    conn.execute("INSERT INTO household VALUES (?, 'Sabah')", (pid,))
    conn.execute("INSERT INTO key_vault VALUES ('MTR-0001', ?)", (pid,))
    conn.execute("INSERT INTO consent VALUES ('load_forecasting', 'v1', ?, NULL)", (hs.now(),))
    for d in ("2025-01-01", "2025-01-02", "2025-01-03"):
        hs.write_day(conn, pid, d, [0.25] * 48)
    conn.commit()
    yield conn, pid, tmp_path
    conn.close()


def test_batched_model_equals_nn_lstm():
    ref = LoadLSTM()
    w = torch.cat([p.detach().flatten() for p in ref.parameters()])[None]
    x = torch.randn(5, 7, 48)
    assert [tuple(p.shape) for p in ref.parameters()] == SHAPES
    assert torch.allclose(forward_many(unflatten(w), x[None])[0], ref(x), atol=1e-5)


def test_clipping_enforces_the_norm():
    u = torch.randn(10, DIM) * torch.logspace(-4, 1, 10)[:, None]
    assert (clip(u, 0.1).norm(dim=1) <= 0.1 + 1e-6).all()
    assert torch.equal(clip(u, 0.1)[0], u[0]) or u[0].norm() > 0.1     # short updates are not changed


def test_noise_shares_add_up_to_sigma_c():
    gen = torch.Generator().manual_seed(0)
    total = noise_share(torch.zeros(20, DIM), 1.3, 0.1, 20, gen).sum(0)
    assert total.std().item() == pytest.approx(0.13, rel=0.03)


def test_masks_cancel_only_in_the_sum():
    v = torch.randn(8, DIM) * 0.01
    total, messages = secure_sum(v)
    assert torch.allclose(total, v.sum(0), atol=1e-5)
    assert torch.equal(total, plain_sum(v))
    for msg, row in zip(messages, v):
        assert msg.dtype == np.uint32 and msg.shape == (DIM,)
        assert abs(np.corrcoef(msg.astype(float), row.numpy())[0, 1]) < 0.05
        assert (msg == encode(row)).mean() < 0.001


def test_ledger_stops_at_the_cap_and_counts_every_round():
    led = PrivacyLedger(calibrate_sigma(5, 0.2, 100), 0.2, 5)
    while led.can_join():
        led.record_round(selected=False)
    assert led.rounds == 100 and led.outsider() <= 5
    assert led.coordinator() == 0.0           # never selected: nothing was sent


def test_accountant_agrees_with_google():
    dp = pytest.importorskip("dp_accounting")
    from dp_accounting import rdp
    sigma = calibrate_sigma(10, 0.2, 100)
    acc = rdp.RdpAccountant()
    acc.compose(dp.PoissonSampledDpEvent(0.2, dp.GaussianDpEvent(sigma)), 100)
    assert acc.get_epsilon(1e-5) == pytest.approx(epsilon(sigma, 0.2, 100), abs=0.05)


def test_noise_is_really_added_in_training(homes):
    a = train_federated(homes, 1, CFG, clip_norm=0.1)
    b = train_federated(homes, 1, CFG, eps_year=10, clip_norm=0.1)
    assert (a.weights - b.weights).abs().max() > 1e-3
    assert all(led.outsider() <= 10 for led in b.ledgers)


def test_same_seed_same_model(homes):
    a = train_federated(homes, 3, CFG, eps_year=10, clip_norm=0.1)
    b = train_federated(homes, 3, CFG, eps_year=10, clip_norm=0.1)
    assert torch.equal(a.weights, b.weights)


def test_home_without_consent_never_takes_part(homes):
    r = train_federated(homes, 1, CFG, eps_year=10, clip_norm=0.1, can_take_part=lambda h: h != 2)
    assert r.joined[2] == 0 and r.ledgers[2].rounds == 0


def test_wrong_key_is_refused(store):
    conn, pid, path = store
    other = hs.open_file(path / f"{pid}.db", "ab" * 32)
    with pytest.raises(sqlcipher3.DatabaseError):
        other.execute("SELECT count(*) FROM sqlite_master").fetchone()


def test_meter_id_only_in_key_vault(store):
    conn, _, path = store
    for t in hs.list_partitions(conn):
        assert not any("MTR" in str(c) for row in conn.execute(f"SELECT * FROM {t}") for c in row)
    assert b"MTR-0001" not in next(path.glob("*.db")).read_bytes()


def test_retention_export_and_erasure(store):
    conn, _, path = store
    assert hs.drop_before(conn, "2025-01-02") == 1
    assert hs.export_csv(conn, path / "out.csv") == 96
    assert hs.has_consent(conn)
    assert hs.erase(conn) == 2
    assert hs.list_partitions(conn) == [] and not hs.has_consent(conn)
    assert conn.execute("SELECT count(*) FROM key_vault").fetchone()[0] == 0


def test_audit_log_and_release_rule(tmp_path):
    c = Coordinator(tmp_path / "c.db", [f"h{i}" for i in range(25)])
    assert [len(g) for g in c.groups] == [13, 12]                         # fixed, disjoint, at least 10
    c.log("round", {"round": 1}); c.log("round", {"round": 2})
    assert c.verify_log()
    with pytest.raises(sqlcipher3.DatabaseError):
        c.db.execute("UPDATE audit_log SET body='x' WHERE seq=1")
    with pytest.raises(ReleaseRefused):
        c.release_any(["h1"] * 12)                                        # repeats do not count
    with pytest.raises(ReleaseRefused):
        c.release_group(c.groups[0][:-1])
    c.release_group(c.groups[0])
