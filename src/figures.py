"""All figures of the report, from results/raw/ and the design. Column width is 3.4 in at 300 dpi."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import ROOT
from runs import CFG

RAW, FIG = ROOT / "results" / "raw", ROOT / "results" / "figures"
SEEDS, EPS = CFG["seeds"], CFG["eps_year"]
BLUE, ORANGE, GREY, GREEN, RED = "#1f4e79", "#c55a11", "#7f7f7f", "#3b7d4f", "#a61c28"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})


def rec(n):
    return json.loads((RAW / f"{n}.json").read_text())


def col(setup, *path, seeds=SEEDS):
    out = []
    for s in seeds:
        r = rec(f"{setup}_s{s}")
        for p in path:
            r = r[p]
        out.append(r)
    return np.array(out, dtype=float)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ------------------------------------------------------------------ diagrams
def box(ax, x, y, w, h, text, fc="white", ec="black", fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.15)


def zone(ax, x, y, w, h, text):
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=GREY, lw=0.9, ls=(0, (4, 3))))
    ax.text(x + 0.1, y + h - 0.08, text, fontsize=7.5, style="italic", va="top", color="#404040")


def arrow(ax, a, b, text="", bold=False, off=(0, 0), ha="center", va="center"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.7 if bold else 0.8, color="black", shrinkA=0, shrinkB=0, mutation_scale=8))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, fontsize=6.8, ha=ha, va=va, linespacing=1.1)


def canvas(w, h, size):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); ax.set_aspect("equal")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def architecture():
    fig, ax = canvas(10, 11.4, (3.4, 3.88))
    zone(ax, 0.1, 5.3, 9.8, 6.0, "Home node (one per household)")
    box(ax, 0.4, 9.2, 2.6, 1.2, "Ingestion\nHMAC-SHA256\npseudonym")
    box(ax, 3.7, 9.2, 2.6, 1.2, "Encrypted store\n(AES-256), one\ntable per day", "#dce6f1")
    box(ax, 7.0, 9.2, 2.6, 1.2, "Rights and\nretention jobs\n13 months")
    box(ax, 0.4, 7.3, 2.6, 1.2, "Privacy ledger\nyearly cap ε", "#dce6f1")
    box(ax, 3.7, 7.3, 2.6, 1.2, "Local trainer\nLSTM, 1 epoch")
    box(ax, 7.0, 7.3, 2.6, 1.2, "Consent record\nfor forecasting")
    box(ax, 3.0, 5.5, 4.0, 1.1, "Clip to C, add noise share,\nmask (X25519 + ChaCha20)", "#dce6f1")
    arrow(ax, (3.0, 9.8), (3.7, 9.8), bold=True); arrow(ax, (7.0, 9.8), (6.3, 9.8)); arrow(ax, (5, 9.2), (5, 8.5), bold=True)
    arrow(ax, (3.0, 7.9), (3.7, 7.9)); arrow(ax, (7.0, 7.9), (6.3, 7.9)); arrow(ax, (5, 7.3), (5, 6.6))
    zone(ax, 0.1, 1.9, 9.8, 2.7, "Coordinator (honest but curious)")
    box(ax, 0.4, 2.2, 2.6, 1.2, "Audit log\nhash chain")
    box(ax, 3.7, 2.2, 2.6, 1.2, "Masked sum,\nmodel update", "#dce6f1")
    box(ax, 7.0, 2.2, 2.6, 1.2, "Release rule\nfixed groups ≥ 10", "#dce6f1")
    arrow(ax, (5, 5.5), (5, 3.4), "masked update only", off=(0.2, 0.49), ha="left")
    arrow(ax, (3.7, 2.8), (3.0, 2.8)); arrow(ax, (6.3, 2.8), (7.0, 2.8))
    box(ax, 5.4, 0.2, 4.2, 0.95, "Utility: group forecasts only")
    arrow(ax, (8.3, 2.2), (8.3, 1.15))
    box(ax, 0.4, 0.2, 3.9, 0.95, "Outsider: released model only")
    arrow(ax, (4.0, 2.2), (3.2, 1.15))
    save(fig, "fig_architecture")


def data_model():
    fig, ax = canvas(10, 10.6, (3.4, 3.6))

    def table(x, y, w, name, rows, fc="#dce6f1"):
        h = 0.5 + 0.42 * len(rows)
        ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec="black", lw=0.8))
        ax.add_patch(Rectangle((x, y - 0.5), w, 0.5, fc=fc, ec="black", lw=0.8))
        ax.text(x + w / 2, y - 0.26, name, ha="center", va="center", fontsize=7.2, weight="bold")
        for i, r in enumerate(rows):
            ax.text(x + 0.1, y - 0.73 - 0.42 * i, r, fontsize=6.7, va="center")
        return h
    zone(ax, 0.05, 4.05, 9.9, 6.5, "Home store (one encrypted file per home)")
    table(0.25, 9.95, 3.0, "household", ["PK household_pid", "QI region"])
    table(3.55, 9.95, 3.0, "key_vault", ["PK, DI meter_id", "FK household_pid"], "#f6ddcc")
    table(6.85, 9.95, 2.9, "consent", ["PK purpose", "notice_version", "given_at", "withdrawn_at"])
    table(0.25, 7.6, 3.4, "d_YYYYMMDD (× 365)", ["PK, FK household_pid", "PK reading_date", "PK slot (0-47)", "kwh (sensitive)"], "#f6ddcc")
    table(4.15, 7.6, 2.6, "request_log", ["kind", "requested_at", "done_at", "detail"])
    table(7.05, 7.6, 2.7, "privacy_ledger", ["PK round_no", "selected", "sigma", "sample_rate", "delta", "eps_outsider", "eps_coordinator"])
    zone(ax, 0.05, 0.75, 9.9, 3.1, "Coordinator (no readings, no meter IDs)")
    table(0.25, 3.2, 3.0, "model_round", ["PK round_no", "weights_sha256", "homes_joined", "released_at"])
    table(3.55, 3.2, 3.0, "audit_log", ["PK seq", "at, kind, body", "prev_hash", "hash"])
    table(6.85, 3.2, 2.9, "budget_summary", ["PK household_pid", "eps_outsider", "eps_coordinator"])
    save(fig, "fig_datamodel")


def dataflow():
    fig, ax = canvas(10, 10.4, (3.4, 3.54))

    def proc(x, y, t):
        ax.add_patch(plt.Circle((x, y), 0.88, fc="#dce6f1", ec="black", lw=0.8))
        ax.text(x, y, t, ha="center", va="center", fontsize=6.7, linespacing=1.1)

    def store(x, y, t, w=2.2):
        ax.plot([x, x + w], [y, y], "k", lw=0.8); ax.plot([x, x + w], [y - 0.6, y - 0.6], "k", lw=0.8)
        ax.text(x + w / 2, y - 0.3, t, ha="center", va="center", fontsize=6.8)
    zone(ax, 1.95, 3.95, 7.95, 6.0, "Trust boundary: home")
    zone(ax, 1.95, 0.1, 7.95, 3.35, "Trust boundary: coordinator")
    box(ax, 0.05, 7.9, 1.35, 0.9, "Meter"); box(ax, 0.05, 5.0, 1.35, 0.9, "House-\nhold"); box(ax, 0.05, 0.9, 1.35, 0.9, "Utility")
    proc(3.1, 8.35, "P1\nIngest,\npseudonym"); store(4.7, 8.65, "D1 readings"); proc(8.6, 8.35, "P3\nTrain, clip,\nnoise, mask")
    proc(3.1, 5.45, "P2\nRights,\nretention"); store(4.7, 6.15, "D2 consent"); store(4.7, 4.95, "D3 ledger")
    arrow(ax, (1.4, 8.35), (2.22, 8.35), "kWh", True, (-1.08, 0.7)); arrow(ax, (3.98, 8.35), (4.7, 8.35), bold=True); arrow(ax, (6.9, 8.35), (7.72, 8.35), "7 days", True, (0, 0.28))
    arrow(ax, (1.4, 5.6), (2.22, 5.6), "request", False, (-1.08, 0.55)); arrow(ax, (2.24, 5.25), (1.4, 5.25), "export", True, (-1.08, -0.5))
    arrow(ax, (3.6, 6.2), (5.2, 8.05), "erase", False, (-0.35, 0.15)); arrow(ax, (3.95, 5.7), (4.7, 5.85))
    arrow(ax, (6.9, 5.95), (8.15, 7.6), "check", False, (-0.55, 0.05)); arrow(ax, (8.6, 7.47), (6.9, 4.7), "ε spent", False, (0.85, -0.55))
    proc(8.6, 2.0, "P4\nSum masked\nupdates"); store(4.95, 2.85, "D4 model", 2.0); store(4.95, 1.35, "D5 audit log", 2.0); proc(3.1, 1.35, "P5\nRelease\n(≥ 10)")
    arrow(ax, (9.2, 7.7), (9.2, 2.65), "masked update", False, (-0.1, -1.4), ha="right")
    arrow(ax, (7.75, 2.2), (6.95, 2.5)); arrow(ax, (7.8, 1.65), (6.95, 1.1)); arrow(ax, (4.95, 2.5), (3.85, 1.85)); arrow(ax, (3.98, 1.2), (4.95, 1.05))
    arrow(ax, (2.22, 1.35), (1.4, 1.35), "group\nforecast", False, (-1.08, 0.85))
    save(fig, "fig_dataflow")


# ------------------------------------------------------------------ results
def data_example():
    from data import load_from_stores
    load, _, _ = load_from_stores()
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    t = np.arange(7 * 48) / 48
    ax.plot(t, load[0, 5:12].ravel(), color=BLUE, lw=0.7, label="one home")
    ax.plot(t, load[:, 5:12].mean(0).ravel(), color=ORANGE, lw=1.1, label="mean of 100 homes")
    ax.set(xlabel="Day (6 to 12 January 2025, Monday to Sunday)", ylabel="kWh per half-hour", xlim=(0, 7), ylim=(0, None))
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
    save(fig, "fig_data")


def tradeoff():
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True)
    x = np.arange(len(EPS))
    for ax, key, lab in zip(axes, ("rmse", "group_mape"), ("Test RMSE (kWh)", "Group error, MAPE (%)")):
        for setup_path, c, mk, l in (((), BLUE, "o", "D: private model"), (("fine_tuned",), GREEN, "s", "D + fine-tuning in the home")):
            v = [col(f"D_eps{e}", *setup_path, key) for e in EPS]
            ax.errorbar(x, [a.mean() for a in v], [a.std(ddof=1) for a in v], color=c, marker=mk, ms=3.5, lw=1.1, capsize=2.5, label=l)
        b = col("B", key).mean()
        ax.axhline(b, color=ORANGE, lw=1, ls="--", label="B: FedAvg, no privacy")
        ax.axhline(rec("avg7")[key], color=GREY, lw=1, ls=":", label="7-day average")
        if key == "rmse":
            ax.axhline(1.1 * b, color=RED, lw=0.8, ls="-.", label="H1 limit (1.10 × B)")
        ax.set_ylabel(lab)
    axes[1].set_ylim(0, None)
    axes[0].set_title("(a)", fontsize=8, loc="left"); axes[1].set_title("(b)", fontsize=8, loc="left")
    axes[0].legend(loc="upper right")
    axes[1].set_xticks(x, [str(e) for e in EPS]); axes[1].set_xlabel("Yearly privacy budget ε per household")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_tradeoff")


def curves():
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for k, c, ls, l in (("B", ORANGE, "--", "B: FedAvg"), ("clip", GREY, "-", "clipping only"), ("D_eps10", BLUE, "-", "D: ε = 10"), ("D_eps2", GREEN, "-", "D: ε = 2"), ("D_eps1", RED, "-", "D: ε = 1")):
        a = col(k, "curve")
        m, s = a[:, :, 2].mean(0), a[:, :, 2].std(0, ddof=1)
        ax.plot(a[0, :, 0], m, color=c, ls=ls, lw=1.1, label=l); ax.fill_between(a[0, :, 0], m - s, m + s, color=c, alpha=0.15, lw=0)
    ax.set(xlabel="Training round", ylabel="Test RMSE (kWh)", xlim=(5, 100)); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24))
    save(fig, "fig_curves")


def attacks():
    m = pd.DataFrame(json.loads((RAW / "membership.json").read_text()))
    inv = pd.DataFrame(json.loads((RAW / "inversion.json").read_text())["records"])
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.1))
    setups = [("overfitted control", "overfit\ncontrol"), ("null B", "null\ncontrol"), ("A", "A"), ("B", "B"), ("C", "C"), ("D_eps10", "D\nε=10"), ("D_eps1", "D\nε=1")]
    ax = axes[0]
    for off, a, c, l in ((-0.12, "threshold_home", BLUE, "loss threshold"), (0.12, "shadow_home", ORANGE, "shadow models")):
        for i, (s, _) in enumerate(setups):
            v = [q["auc"] for q in m[m.setup == s][a].dropna()]
            if v:
                ax.errorbar(i + off, np.mean(v), np.std(v, ddof=1), fmt="o", ms=3.5, color=c, capsize=2.5, lw=1, label=l if i == 2 else None)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":"); ax.axhline(0.55, color=RED, lw=0.8, ls="-.")
    ax.text(6.45, 0.56, "target 0.55", fontsize=6.5, color=RED, ha="right", va="bottom")
    ax.set_xticks(range(len(setups)), [l for _, l in setups]); ax.set_ylabel("Attack AUC per home"); ax.set_ylim(0.4, 1.03)
    ax.legend(loc="upper right"); ax.set_title("(a) Membership inference", fontsize=8, loc="left")
    ax = axes[1]
    cases = [("gradient", "raw\ngradient"), ("clipped", "clipped"), ("update", "full\nupdate"), ("noised_eps20", "noised\nε=20"), ("noised_eps10", "noised\nε=10"), ("noised_eps1", "noised\nε=1"), ("masked", "masked")]
    for i, (c, _) in enumerate(cases):
        v = inv[inv.case == c].rmse.to_numpy()
        ax.scatter(i + np.linspace(-0.2, 0.2, len(v)), v, s=7, color=BLUE, alpha=0.6, lw=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=ORANGE, lw=1.6)
    g = np.median(inv[inv.case == "average day"].rmse)
    ax.axhline(g, color=GREY, lw=0.9, ls=":"); ax.text(6.45, g * 1.1, "guessing the average day", fontsize=6.5, color="#404040", ha="right", va="bottom")
    ax.set_yscale("log"); ax.set_xticks(range(len(cases)), [l for _, l in cases]); ax.set_ylabel("Rebuilding error (kWh, log)")
    ax.set_title("(b) Gradient inversion", fontsize=8, loc="left")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_attacks")


def inversion_example():
    ex = json.loads((RAW / "inversion.json").read_text())["example"]
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.7), sharex=True)
    n = 3 * 48
    t = np.arange(n) / 48
    for ax, k, l in zip(axes, ("gradient", "noised_eps10"), ("(a) From a raw gradient", "(b) From a clipped and noised gradient, ε = 10")):
        ax.plot(t, ex[k][:n], color=ORANGE, lw=0.8, label="rebuilt by the attacker")
        ax.plot(t, ex["truth"][:n], color=BLUE, lw=0.9, ls="--", label="real readings")
        ax.set_ylabel("kWh"); ax.set_title(l, fontsize=8, loc="left"); ax.set_xlim(0, 3); ax.set_ylim(0, None)
    axes[0].legend(ncol=2, loc="upper right"); axes[0].set_ylim(0, 1.5 * max(ex["truth"][:n])); axes[1].set_xlabel("Day")
    fig.tight_layout(h_pad=0.5)
    save(fig, "fig_inversion")


def scale():
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ns = [100] + CFG["scale_homes"]
    ss = CFG["scale_seeds"]
    for e, c, mk in ((1, RED, "o"), (10, BLUE, "s")):
        v = [col(f"D_eps{e}", "rmse", seeds=ss)] + [col(f"scale{n}_eps{e}", "rmse", seeds=ss) for n in CFG["scale_homes"]]
        ax.errorbar(ns, [a.mean() for a in v], [a.std(ddof=1) for a in v], color=c, marker=mk, ms=3.5, lw=1.1, capsize=2.5, label=f"D: ε = {e}")
    ax.axhline(col("B", "rmse").mean(), color=ORANGE, ls="--", lw=1, label="B: 100 homes")
    ax.set_xscale("log"); ax.set_xticks(ns, ["100", "300", "1,000"]); ax.minorticks_off()
    ax.set(xlabel="Homes in the federation", ylabel="Test RMSE (kWh)"); ax.legend()
    save(fig, "fig_scale")


def homes():
    a = np.load(ROOT / "results" / "tables" / "home_increase.npy")
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for j, c, l in ((1, BLUE, "D: ε = 10"), (2, GREEN, "D + fine-tuning")):
        ax.plot(np.arange(1, 101), np.sort(100 * (a[:, j] / a[:, 0] - 1)), color=c, lw=1.3, label=l)
    ax.axhline(0, color=ORANGE, lw=0.9, ls="--"); ax.text(99, -1.2, "same as B", fontsize=6.5, color=ORANGE, ha="right", va="top")
    ax.set(xlabel="Homes, ordered from least to most affected", ylabel="RMSE increase vs B (%)", xlim=(1, 100)); ax.legend(loc="upper left")
    save(fig, "fig_homes")


def cost():
    df = pd.DataFrame(rec("efficiency")["rows"]).groupby("m").mean() * 1000
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    y, left = np.arange(3), np.zeros(3)
    for k, c, l in (("train", BLUE, "local training"), ("clip_noise", GREEN, "clip and noise"), ("mask", ORANGE, "keys and masks"), ("masked_sum", GREY, "sum")):
        ax.barh(y, df[k], left=left, color=c, height=0.55, label=l, ec="white", lw=0.5)
        left += df[k].to_numpy()
    ax.set_yticks(y, [f"{m} homes" for m in df.index]); ax.set_xlabel("Time per round, all homes on one core (ms)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.38))
    save(fig, "fig_cost")


if __name__ == "__main__":
    for f in (architecture, data_model, dataflow, data_example, tradeoff, curves, attacks, inversion_example, scale, homes, cost):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "- missing", e.filename)
