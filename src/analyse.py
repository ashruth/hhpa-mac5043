"""Every table and number of the report, from results/raw/ only. Writes results/tables/*.csv and results/numbers.json."""
import json

import numpy as np
import pandas as pd
import torch
from scipy import stats

from common import ROOT
from data import Homes, errors, load_from_stores
from generate_synthetic import dosm_snapshot, generate
from runs import CFG

RAW, TAB = ROOT / "results" / "raw", ROOT / "results" / "tables"
SEEDS, EPS = CFG["seeds"], CFG["eps_year"]
N = {}                       # numbers quoted in the text


def rec(name):
    return json.loads((RAW / f"{name}.json").read_text())


def runs(setup, seeds=SEEDS):
    return [rec(f"{setup}_s{s}") for s in seeds]


def pick(rs, *path):
    out = []
    for r in rs:
        for p in path:
            r = r[p]
        out.append(r)
    return np.array(out, dtype=float)


def ms(v, d=4):
    return f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}"


def boot(v, n=10000):
    rng = np.random.default_rng(0)
    m = rng.choice(v, (n, len(v))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def compare(x, y):
    """Two-sided Wilcoxon signed-rank test on the seed pairs, with the median difference and a 95% CI of the mean."""
    d = np.asarray(x) - np.asarray(y)
    lo, hi = boot(d)
    return {"median_diff": float(np.median(d)), "ci_low": float(lo), "ci_high": float(hi),
            "W": float(stats.wilcoxon(d).statistic), "p": float(stats.wilcoxon(d).pvalue)}


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - k)))
        out[i] = run
    return out


def save(name, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / f"{name}.csv", index=False)
    print(f"\n== {name}\n{df.to_string(index=False)}")


def main():
    load, regions, _ = load_from_stores()
    homes = Homes(load)
    ideal = generate(100, 42, dosm_snapshot(), clean=True)
    floor = errors(torch.tensor(ideal[:, 304:], dtype=torch.float32), homes, "test")
    N["floor"] = {k: floor[k] for k in ("rmse", "mae", "group_mape")}

    # ---- utility
    arms = [("A", "A: Centralized"), ("B", "B: FedAvg"), ("C", "C: Clustered FL"), ("clip", "D: clipping only")]
    arms += [(f"D_eps{e}", f"D: ε = {e}") for e in reversed(EPS)]
    B = pick(runs("B"), "rmse")
    rows, util = [], {}
    for k, label in arms:
        rs = runs(k)
        util[k] = pick(rs, "rmse")
        rows.append({"Setup": label, "RMSE": ms(util[k]), "MAE": ms(pick(rs, "mae")), "Group MAPE": ms(pick(rs, "group_mape"), 2),
                     "RMSE after fine-tuning": ms(pick(rs, "fine_tuned", "rmse")) if "fine_tuned" in rs[0] else "-",
                     "vs B (%)": f"{100 * (util[k].mean() / B.mean() - 1):+.1f}"})
        N[k] = {"rmse": util[k].mean(), "sd": util[k].std(ddof=1), "ratio": util[k].mean() / B.mean(),
                "group_mape": pick(rs, "group_mape").mean()}
        if "fine_tuned" in rs[0]:
            N[k]["ft"], N[k]["ft_mape"] = pick(rs, "fine_tuned", "rmse").mean(), pick(rs, "fine_tuned", "group_mape").mean()
    loc = runs("local")
    rows.append({"Setup": "Local only", "RMSE": ms(pick(loc, "rmse")), "MAE": ms(pick(loc, "mae")), "Group MAPE": ms(pick(loc, "group_mape"), 2),
                 "RMSE after fine-tuning": "-", "vs B (%)": f"{100 * (pick(loc, 'rmse').mean() / B.mean() - 1):+.1f}"})
    N["local"] = {"rmse": pick(loc, "rmse").mean(), "group_mape": pick(loc, "group_mape").mean()}
    for k, label in (("avg7", "7-day average"), ("lastweek", "Same day last week")):
        r = rec(k)
        N[k] = {"rmse": r["rmse"], "group_mape": r["group_mape"]}
        rows.append({"Setup": label, "RMSE": f"{r['rmse']:.4f}", "MAE": f"{r['mae']:.4f}", "Group MAPE": f"{r['group_mape']:.2f}",
                     "RMSE after fine-tuning": "-", "vs B (%)": f"{100 * (r['rmse'] / B.mean() - 1):+.1f}"})
    rows.append({"Setup": "Best possible (no noise)", "RMSE": f"{floor['rmse']:.4f}", "MAE": f"{floor['mae']:.4f}",
                 "Group MAPE": f"{floor['group_mape']:.2f}", "RMSE after fine-tuning": "-", "vs B (%)": f"{100 * (floor['rmse'] / B.mean() - 1):+.1f}"})
    save("utility", rows)
    save("utility_by_seed", [{"Setup": label, **{str(s): f"{v:.4f}" for s, v in zip(SEEDS, util[k])}} for k, label in arms])
    N["A_home"] = pick(runs("A_home"), "rmse").mean()

    # ---- tests
    tests = [("B vs A", util["B"], util["A"]), ("C vs B", util["C"], util["B"]), ("clip vs B", util["clip"], util["B"])]
    tests += [(f"D(ε={e}) vs B", util[f"D_eps{e}"], util["B"]) for e in EPS]
    tests += [("D(ε=5) vs D(ε=10)", util["D_eps5"], util["D_eps10"]), ("D(ε=10) vs clip", util["D_eps10"], util["clip"]),
              ("D(ε=10) fine-tuned vs local", pick(runs("D_eps10"), "fine_tuned", "rmse"), pick(loc, "rmse")),
              ("D(ε=10) fine-tuned vs B", pick(runs("D_eps10"), "fine_tuned", "rmse"), util["B"]),
              ("D(ε=10) fine-tuned vs B fine-tuned", pick(runs("D_eps10"), "fine_tuned", "rmse"), pick(runs("B"), "fine_tuned", "rmse")),
              ("Local vs B", pick(loc, "rmse"), util["B"])]
    out = [{"Comparison": n, **compare(x, y)} for n, x, y in tests]
    for o, p in zip(out, holm([o["p"] for o in out])):
        o["p_holm"] = p
    N["tests"] = {o["Comparison"]: o for o in out}
    save("tests", out)
    h1 = {e: {"ratio_mean": float((util[f"D_eps{e}"] / util["B"]).mean()), "ratio_ci": boot(util[f"D_eps{e}"] / util["B"]).tolist(),
              **compare(util[f"D_eps{e}"], 1.10 * util["B"])} for e in EPS}
    N["H1"] = h1
    save("h1", [{"eps": e, **{k: v for k, v in d.items()}} for e, d in h1.items()])

    # ---- model averaging, no ledger, no mask
    abl = []
    for k, label in (("clip", "Without noise"), ("D_eps10", "Full pipeline, ε = 10"), ("D_nomask", "Without masking"), ("D_noledger", "Without ledger, 200 rounds")):
        rs = runs(k)
        eps = "none" if k == "clip" else f"{max(pick(rs, 'eps_outsider')):.2f}"
        abl.append({"Setup": label, "RMSE": ms(pick(rs, "rmse")), "Yearly ε": eps})
        N[f"abl_{k}"] = {"rmse": pick(rs, "rmse").mean(), "eps": eps}
    save("ablation", abl)
    N["nomask_max_diff"] = float(np.abs(pick(runs("D_nomask"), "rmse") - util["D_eps10"]).max())
    save("averaging", [{"eps": e, "last model": ms(util[f"D_eps{e}"]), "mean of last 25": ms(pick(runs(f"D_eps{e}"), "averaged", "rmse")),
                        "p": compare(pick(runs(f"D_eps{e}"), "averaged", "rmse"), util[f"D_eps{e}"])["p"]} for e in EPS])
    N["avg_model"] = {e: pick(runs(f"D_eps{e}"), "averaged", "rmse").mean() for e in EPS}
    N["clipped_share"] = {e: pick(runs(f"D_eps{e}"), "clipped_share").mean() for e in EPS}

    # ---- pilot
    p = CFG["pilot"]
    grid = []
    for c in p["clip_norm"]:
        row = {"C": c}
        for e in EPS:
            f = RAW / (f"pilot_D_lr0.001_C{c}.json" if e == 10 else f"pilot_D_eps{e}_C{c}.json")
            row[f"ε = {e}"] = f"{json.loads(f.read_text())['rmse']:.4f}" if f.exists() else "-"
        grid.append(row)
    save("pilot_clip", grid)
    save("pilot_lr", [{"lr": lr, "B": f"{rec(f'pilot_B_lr{lr}')['rmse']:.4f}", **{f"D, C={c}": f"{rec(f'pilot_D_lr{lr}_C{c}')['rmse']:.4f}" for c in p["clip_norm"]}} for lr in p["learning_rate"]])

    # ---- ledger
    led = []
    for e in EPS:
        rs = runs(f"D_eps{e}")
        j = np.concatenate([r["joined"] for r in rs])
        co, jo = np.concatenate([r["eps_coordinator"] for r in rs]), np.concatenate([r["eps_joined_only"] for r in rs])
        led.append({"Cap": e, "sigma": f"{rs[0]['sigma']:.3f}", "Joined rounds only (wrong)": f"{np.median(jo):.2f}",
                    "All rounds (outsider)": f"{max(pick(rs, 'eps_outsider')):.2f}", "Coordinator, median home": f"{np.median(co):.2f}",
                    "Coordinator, worst home": f"{co.max():.2f}"})
        N[f"led{e}"] = {"co_med": float(np.median(co)), "co_max": float(co.max()), "joined_only": float(np.median(jo)), "joined_min": int(j.min()), "joined_max": int(j.max())}
    save("ledger", led)

    # ---- fairness
    fair = []
    reg = {}
    for k, label in (("A", "A"), ("B", "B"), ("D_eps10", "D: ε = 10"), ("D_eps1", "D: ε = 1")):
        h = np.mean([r["home_rmse"] for r in runs(k)], 0)
        reg[k] = {g: float(np.sqrt((h[regions == g] ** 2).mean())) for g in ("Peninsular", "Sabah", "Sarawak")}
        fair.append({"Setup": label, **{g: f"{v:.4f}" for g, v in reg[k].items()}})
    save("regions", fair)
    hb, hd = (np.mean([r["home_rmse"] for r in runs(k)], 0) for k in ("B", "D_eps10"))
    hf = np.mean([r["fine_tuned"]["home_rmse"] for r in runs("D_eps10")], 0)
    ha = np.array(rec("avg7")["home_rmse"])
    inc = 100 * (hd / hb - 1)
    mean_kwh = load.mean((1, 2))
    peak = homes.z[:, :273].mean(1).argmax(1).numpy() / 2
    rho = stats.spearmanr(np.abs(peak - np.median(peak)), inc)
    N["homes"] = {"median_increase": float(np.median(inc)), "over30": int((inc > 30).sum()), "over20": int((inc > 20).sum()), "max": float(inc.max()),
                  "min": float(inc.min()), "B_beats_avg": int((hb < ha).sum()), "D_beats_avg": int((hd < ha).sum()), "Dft_beats_avg": int((hf < ha).sum()),
                  "ft_median_increase": float(np.median(100 * (hf / hb - 1))), "ft_over20": int((100 * (hf / hb - 1) > 20).sum()),
                  "rho_peak": float(rho.statistic), "rho_p": float(rho.pvalue), "regions": reg,
                  "rho_size": float(stats.spearmanr(mean_kwh, inc).statistic)}
    np.save(ROOT / "results" / "tables" / "home_increase.npy", np.c_[hb, hd, hf, ha, peak])

    # ---- membership
    m = pd.DataFrame(json.loads((RAW / "membership.json").read_text()))
    rows = []
    for s in ["overfitted control", "A", "null A", "B", "null B", "C", "clip"] + [f"{n}D_eps{e}" for e in reversed(EPS) for n in ("", "null ")]:
        g = m[m.setup == s]
        row = {"Model": s}
        for a in ("threshold_window", "threshold_home", "shadow_window", "shadow_home"):
            v = g[a].dropna()
            row[a] = ms(np.array([x["auc"] for x in v]), 3) if len(v) else "-"
            if len(v):
                row[a + "_tpr"] = ms(np.array([100 * x["tpr_at_1pct_fpr"] for x in v]), 1)
        rows.append(row)
        N[f"mia_{s}"] = row
    save("membership", rows)
    d10, b = m[m.setup == "D_eps10"], m[m.setup == "B"]
    N["mia_test"] = {}
    for a in ("threshold_window", "threshold_home", "shadow_window", "shadow_home"):
        x, y = (np.array([q["auc"] for q in g[a]]) for g in (d10, b))
        N["mia_test"][a] = {**compare(x, y), "D_mean": x.mean(), "B_mean": y.mean(), "D_ci": boot(x).tolist(), "B_ci": boot(y).tolist(),
                            "p_vs_055": float(stats.wilcoxon(x - 0.55).pvalue), "B_p_vs_060": float(stats.wilcoxon(y - 0.60).pvalue)}

    for k in ["A", "B", "C", "clip"] + [f"D_eps{e}" for e in EPS]:      # model that saw the members against one that did not
        for a in ("threshold_home", "shadow_home"):
            x, y = (np.array([q["auc"] for q in m[m.setup == n][a]]) for n in (k, f"null {k}"))
            N["mia_test"][f"{k} vs null, {a}"] = {**compare(x, y), "mean": x.mean(), "null": y.mean()}

    # ---- inversion
    inv = pd.DataFrame(json.loads((RAW / "inversion.json").read_text())["records"])
    rows = []
    for c in inv.case.unique():
        g = inv[inv.case == c]
        rows.append({"Case": c, "RMSE median": f"{g.rmse.median():.4f}", "RMSE min": f"{g.rmse.min():.4f}", "RMSE max": f"{g.rmse.max():.4f}",
                     "corr median": f"{g['corr'].median():.3f}", "corr min": f"{g['corr'].min():.3f}", "corr max": f"{g['corr'].max():.3f}"})
    save("inversion", rows)
    g = lambda c: inv[inv.case == c].sort_values("home").rmse.to_numpy()  # noqa: E731
    N["inv"] = {c: {"rmse": float(np.median(g(c))), "ratio": float(np.median(g(c) / g("gradient"))), "corr": float(inv[inv.case == c]["corr"].median())} for c in inv.case.unique()}
    N["inv_test"] = {c: compare(g(c), 2 * g("gradient")) for c in ("noised_eps10", "noised_eps20", "masked")}

    # ---- scale
    rows = []
    for n in [100] + CFG["scale_homes"]:
        row = {"Homes": n}
        for e in CFG["scale_eps"]:
            v = util[f"D_eps{e}"][:5] if n == 100 else pick([rec(f"scale{n}_eps{e}_s{s}") for s in CFG["scale_seeds"]], "rmse")
            row[f"ε = {e}"] = ms(v)
            N[f"scale{n}_{e}"] = v.mean()
        rows.append(row)
    save("scale", rows)

    # ---- efficiency
    if (RAW / "efficiency.json").exists():
        e = rec("efficiency")
        df = pd.DataFrame(e["rows"])
        rows = []
        for mm, g in df.groupby("m"):
            b = g.train + g.plain_sum
            d = g.train + g.clip_noise + g["mask"] + g.masked_sum
            rows.append({"Homes in round": mm, "B (s)": ms(b, 3), "D (s)": ms(d, 3), "ratio": f"{d.mean() / b.mean():.2f}",
                         "mask (ms/home)": f"{1000 * g['mask'].mean() / mm:.1f}", "clip+noise (ms)": f"{1000 * g.clip_noise.mean():.1f}",
                         "bytes B": e["bytes_up_B"] + e["bytes_down_B"], "bytes D": e["bytes_up_D"][str(mm)] + e["bytes_down_D"][str(mm)]})
            N[f"time{mm}"] = {"ratio": d.mean() / b.mean(), "ratio_bytes": rows[-1]["bytes D"] / rows[-1]["bytes B"], **compare(d, 2 * b)}
        save("efficiency", rows)
        N["eff"] = {k: e[k] for k in ("peak_memory_mb", "store_mb_per_home", "csv_mb_per_home", "machine")}
    (ROOT / "results" / "numbers.json").write_text(json.dumps(N, indent=1, default=float))


if __name__ == "__main__":
    main()
