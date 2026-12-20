"""Regenerate every figure of the report as PNG in report/figures/.

    uv run python scripts/make_report_figures.py              # all figures
    uv run python scripts/make_report_figures.py --only eda   # 01-05
    uv run python scripts/make_report_figures.py --only models  # 06-10 (uses the cache)
    uv run python scripts/make_report_figures.py --only models --refit  # ignore the cache
    uv run python scripts/make_report_figures.py --only story   # 14-15 (decision patterns, learning curve)

Read-only with respect to src/, results/ and evaluate.py: it imports their building blocks,
never appends to results/results.csv. Out-of-fold predictions and fitted fold models are cached
in report/.cache/ (gitignored), keyed by the inputs fingerprint of scripts/blend_check.py, so
restyling a figure does not retrain anything.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, SEED, TARGET, make_id
from src.data import load_data
from src.target import add_next_compound
from src.validation import cut_rows

FIG_DIR = ROOT / "report" / "figures"
CACHE_DIR = ROOT / "report" / ".cache"

# Same colours as notebooks/EDA.ipynb, one per class, used in every figure.
CLASS_COLORS = {
    "SOFT": "#eb6834",
    "MEDIUM": "#eda100",
    "HARD": "#2a78d6",
    "WET_OR_INTER": "#1baf7a",
    "NONE": "#8c8c8c",
}
README_CUT_SHARES = {"SOFT": 16.4, "MEDIUM": 23.8, "HARD": 34.6, "WET_OR_INTER": 2.9, "NONE": 22.3}
EDA_N_CUTS = 50
WIDTH = 16 / 2.54  # figures are drawn at their printed width (16 cm), so font sizes are real pt

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titleweight": "bold",
})


def save(fig, name: str) -> None:
    """Save a figure to report/figures/<name>.png and close it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def class_shares(y: pd.Series) -> pd.Series:
    """Share (%) of each class, in CLASSES order."""
    return 100 * pd.Series(y).astype(str).value_counts(normalize=True).reindex(CLASSES, fill_value=0)


def stacked_shares(ax, df: pd.DataFrame, by: str, order=None, labels=None, n_races=True):
    """Stacked bars of class shares per group of `by`, with the number of distinct races on top."""
    tab = pd.crosstab(df[by], df[TARGET].astype(str)).reindex(columns=CLASSES, fill_value=0)
    if order is not None:
        tab = tab.reindex(order)
    share = 100 * tab.div(tab.sum(axis=1), axis=0)
    x = np.arange(len(share))
    bottom = np.zeros(len(share))
    for cls in CLASSES:
        ax.bar(x, share[cls], bottom=bottom, color=CLASS_COLORS[cls], label=cls, edgecolor="white", lw=0.6)
        bottom += share[cls].to_numpy()
    ax.set_xticks(x, labels if labels is not None else share.index.astype(str))
    ax.set_ylim(0, 100)
    ax.set_ylabel("share of rows (%)")
    ax.grid(axis="x", visible=False)
    if n_races:
        races = df.groupby(by)["race_id"].nunique().reindex(share.index)
        for xi, r in zip(x, races):
            ax.text(xi, 101.5, f"{r}", ha="center", va="bottom", fontsize=7)
        ax.text(-0.6, 101.5, "races:", ha="right", va="bottom", fontsize=7)
    return share


def class_legend(fig, **kw):
    """Shared legend with the five class colours."""
    handles = [Patch(color=CLASS_COLORS[c], label=c) for c in CLASSES]
    fig.legend(handles=handles, ncol=5, frameon=False, **kw)


# ---------------------------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------------------------


def eda_data():
    """(train, labelled laps, simulated cut rows, test, sample); stops if the class shares drift from the README."""
    train, test, sub = load_data()
    train = add_next_compound(train, name=TARGET)
    labelled = train[train[TARGET].notna()].copy()
    # Same construction as get_folds: target on the full race, then simulated official cuts
    # (cut_rows drops NA-target rows and cars retired before the cut).
    cut = cut_rows(train, np.random.default_rng(SEED), n_cuts=EDA_N_CUTS)
    shares = class_shares(cut[TARGET])
    diff = (shares - pd.Series(README_CUT_SHARES)).abs()
    print(f"cut: {len(cut)} rows, {cut['race_id'].nunique()} races, {EDA_N_CUTS} cuts per race")
    print(pd.DataFrame({"cut (%)": shares.round(2), "README (%)": pd.Series(README_CUT_SHARES),
                        "abs diff": diff.round(2)}).to_string())
    if (diff > 1).any():
        sys.exit(f"STOP: cut class shares differ from the README by > 1 point: {diff[diff > 1].to_dict()}")
    return train, labelled, cut, test, sub


def fig01_class_shares(labelled, cut):
    """Class shares over all laps vs at the simulated cut."""
    s_all, s_cut = class_shares(labelled[TARGET]), class_shares(cut[TARGET])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    ymax = 5 * np.ceil(max(s_all.max(), s_cut.max()) / 5) + 5
    for ax, s, title in [
        (axes[0], s_all, f"All labelled train laps (n = {len(labelled):,})"),
        (axes[1], s_cut, f"Simulated test cut ({cut['race_id'].nunique()} races × {EDA_N_CUTS} cuts)"),
    ]:
        x = np.arange(len(CLASSES))
        ax.bar(x, s, color=[CLASS_COLORS[c] for c in CLASSES])
        for xi, v in zip(x, s):
            ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, ["SOFT", "MEDIUM", "HARD", "WET/INTER", "NONE"])
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, ymax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share (%)")
    fig.suptitle("Next-compound class shares", fontweight="bold", fontsize=9)
    fig.tight_layout()
    save(fig, "01_class_shares")
    return s_all, s_cut


def fig02_lap_coverage(train, test, sub):
    """Laps covered by train and test, and the last visible lap of the test cars."""
    last = test.sort_values("lap_number").groupby(["race_id", "driver_code"]).tail(1)
    last = last[make_id(last).isin(sub["id"])]
    assert len(last) == len(sub)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    bins = np.arange(0.5, train["lap_number"].max() + 1.5)
    ax.hist(train["lap_number"], bins=bins, density=True, alpha=0.55, color="#2a78d6",
            label=f"train laps ({train['race_id'].nunique()} full races)")
    ax.hist(test["lap_number"], bins=bins, density=True, alpha=0.55, color="#eb6834",
            label=f"test laps ({test['race_id'].nunique()} cut races)")
    ax.hist(last["lap_number"], bins=bins, density=True, histtype="step", lw=1.4, color="#1a1a19",
            label=f"last visible test lap per car ({len(last):,} cars)")
    ax.set(xlabel="lap number", ylabel="density", title="Lap coverage: full train races vs cut test races")
    ax.set_xlim(0, bins[-1])
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "02_lap_coverage")
    return last["lap_number"].describe()


def fig03_race_progress(labelled):
    """Class shares by race progress."""
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    prog = (labelled["lap_number"] / labelled["scheduled_laps"]).clip(upper=1.0)
    d = labelled.assign(bin=pd.cut(prog, edges, include_lowest=True, labels=False))
    tab = pd.crosstab(d["bin"], d[TARGET].astype(str)).reindex(columns=CLASSES, fill_value=0)
    share = 100 * tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    left = edges[share.index.to_numpy()]
    bottom = np.zeros(len(share))
    for cls in CLASSES:
        ax.bar(left, share[cls], width=0.05, bottom=bottom, align="edge", color=CLASS_COLORS[cls],
               edgecolor="white", lw=0.5, label=cls)
        bottom += share[cls].to_numpy()
    ax.axvspan(CUT_FRAC_MIN, CUT_FRAC_MAX, facecolor="none", edgecolor="black", hatch="///", lw=1.2, alpha=0.6)
    ax.annotate("test cut zone\n(leader at 30–50 %)", xy=(0.4, 100), xytext=(0.4, 104), ha="center",
                va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(0, 1.01, 0.1), [f"{int(100 * v)}" for v in np.arange(0, 1.01, 0.1)])
    ax.set(xlim=(0, 1), ylim=(0, 100), xlabel="race progress: lap / scheduled laps (%)",
           ylabel="share of laps (%)")
    ax.set_title("Next compound by race progress (all labelled train laps)", pad=30)
    ax.grid(axis="x", visible=False)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "03_race_progress")
    return share


def fig04_compound_and_stint(cut):
    """Class shares by current compound and by stint, at the cut."""
    comp = cut["compound"].astype(object).fillna("UNKNOWN")
    order = [c for c in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"] if (comp == c).any()]
    d = cut.assign(cur=comp, stint_g=cut["stint"].clip(upper=4).astype(int))
    ct = pd.crosstab(d["cur"], d[TARGET].astype(str), normalize="index").reindex(index=order, columns=CLASSES,
                                                                                    fill_value=0)
    races = d.groupby("cur")["race_id"].nunique().reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    im = ax.imshow(ct.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else "#1a1a19")
    ax.set_xticks(range(len(CLASSES)), ["SOFT", "MEDIUM", "HARD", "WET/\nINTER", "NONE"])
    ax.set_yticks(range(len(order)), [f"{c} ({r})" for c, r in zip(order, races)])
    ax.set(xlabel="next compound", ylabel="current compound (n races)")
    ax.set_title("P(next | current compound)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)

    stint_order = sorted(d["stint_g"].unique())
    share = stacked_shares(axes[1], d, "stint_g", order=stint_order,
                           labels=[f"{s}" if s < 4 else "4+" for s in stint_order])
    axes[1].set_xlabel("current stint")
    axes[1].set_title("Next compound by stint", pad=16)
    class_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "04_compound_and_stint")
    return ct, races, share, d.groupby("stint_g")["race_id"].nunique()


def fig05_rainfall(cut):
    """Class shares by rain now and rain 14 laps ahead, at the cut."""
    def lab(s):
        s = s.astype("boolean")
        return s.map({True: "rain", False: "dry"}).astype(object).fillna("missing")

    d = cut.assign(rain_now=lab(cut["rainfall"]), rain_14=lab(cut["rainfall_Lplus14"]))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    out = {}
    for ax, col, title in [(axes[0], "rain_now", "Rainfall on the current lap"),
                           (axes[1], "rain_14", "Rainfall 14 laps later (oracle)")]:
        order = [g for g in ["dry", "rain", "missing"] if (d[col] == g).any()]
        out[col] = (stacked_shares(ax, d, col, order=order), d.groupby(col)["race_id"].nunique())
        ax.set_title(title, pad=16)
        ax.set_xlabel(col.replace("rain_now", "rainfall").replace("rain_14", "rainfall_Lplus14"))
    axes[1].set_ylabel("")
    class_legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "05_rainfall")
    return out


def run_eda():
    """Draw figures 01-05 and print their numbers."""
    train, labelled, cut, test, sub = eda_data()
    s_all, s_cut = fig01_class_shares(labelled, cut)
    print("\n01 shares (%):\n", pd.DataFrame({"all laps": s_all, "cut": s_cut}).round(1).to_string())
    print("\n02 last visible test lap:\n", fig02_lap_coverage(train, test, sub).round(1).to_string())
    share3 = fig03_race_progress(labelled)
    print("\n03 shares by progress bin (%):\n", share3.round(1).to_string())
    ct, races, share4, races4 = fig04_compound_and_stint(cut)
    print("\n04 P(next|current):\n", ct.round(2).to_string(), "\nraces:", races.to_dict())
    print("by stint (%):\n", share4.round(1).to_string(), "\nraces:", races4.to_dict())
    for col, (s, r) in fig05_rainfall(cut).items():
        print(f"\n05 {col} (%):\n", s.round(1).to_string(), "\nraces:", r.to_dict())


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------

MODEL_NAMES = ["prior", "transition", "random_forest", "xgboost", "mlp", "logreg", "ensemble", "res_catboost"]
KEEP_MODELS = {"res_catboost"}  # fitted fold models kept in the cache (figure 10 needs them)
DIFF_TOL = 0.005
N_PERM_REPEATS = 10
SHORT = {"SOFT": "SOFT", "MEDIUM": "MEDIUM", "HARD": "HARD", "WET_OR_INTER": "WET/\nINTER", "NONE": "NONE"}

# Figure 10 groups: (label, feature functions whose outputs belong to it, extra columns, excluded).
PERM_GROUPS = [
    ("Race distance", [], ["race_progress", "laps_remaining", "scheduled_laps"], []),
    ("Current tyre and stint", ["pit_and_stint_state", "two_compound_rule"], ["compound", "stint", "fresh_tyre"], []),
    ("Tyre hardness", ["tyre_allocation_hardness"], [], []),
    ("Rivals' strategy", ["field_strategy_context"], [], []),
    ("Pace and degradation", ["pace_and_degradation"], [], ["race_had_wet"]),
    ("Weather", [], ["rainfall", "rainfall_Lplus14", "air_temp_c", "track_temp_c", "humidity_pct",
                     "race_had_wet"], []),
    ("Neutralisations", ["neutralisation_oracle"], ["safety_car", "virtual_sc", "safety_car_Lplus14",
                                                     "virtual_sc_Lplus14", "red_flag_Lplus14"], []),
    ("Track position", ["free_pit_and_position_context"], ["position", "laps_down", "pit_lane_start"], []),
    ("Penalties", [], ["drive_through_pending", "stop_go_pending", "black_orange_flag"], []),
    ("Circuit, season, team", ["circuit_geometry"], ["circuit_length_km", "turns", "circuit_id", "year", "team"], []),
]


def model_data():
    """Features (built like build_features, keeping each function's output columns) and folds."""
    from src.data import load_train
    from src.features import FEATURES, build_features
    from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, get_folds

    laps = load_train()
    outputs = {f.__name__: list(f(laps).columns) for f in FEATURES}
    feats = build_features(laps)
    assert all(c in feats.columns for cols in outputs.values() for c in cols)
    folds = list(get_folds(feats, 5, SEED, DEFAULT_MODE, DEFAULT_N_CUTS, "race"))
    return outputs, folds


def cache_file(name: str) -> Path:
    """Cache file in report/.cache/, named after the current data and source code."""
    from scripts.blend_check import inputs_fingerprint

    return CACHE_DIR / f"{name}_{inputs_fingerprint()[:16]}.pkl"


def get_oof(name: str, folds, refit: bool) -> dict:
    """Per-fold log loss, y, p, eval-row keys (and fitted models if kept), cached on disk."""
    import pickle
    import time

    from src.metrics import log_loss
    from src.models import build
    from src.metrics import clip_and_normalise

    path = cache_file(name)
    if path.exists() and not refit:
        print(f"{name}: cached ({path.name})")
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    res = {"fold_ll": [], "y": [], "p": [], "keys": [], "models": []}
    for k, (tr, ev) in enumerate(folds):
        model = build(name).fit(tr, tr[TARGET])
        p = clip_and_normalise(model.predict_proba(ev))
        y = ev[TARGET].to_numpy(dtype=object)
        res["fold_ll"].append(log_loss(y, p))
        res["y"].append(y)
        res["p"].append(p)
        res["keys"].append(ev[["race_id", "driver_code", "cut_id"]].reset_index(drop=True))
        res["models"].append(model if name in KEEP_MODELS else None)
        print(f"{name} fold {k}: {res['fold_ll'][-1]:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(res))
    tmp.replace(path)
    return res


def compare_with_results(oof: dict) -> pd.DataFrame:
    """Re-run CV scores next to the latest matching default-parameter rows of results.csv."""
    r = pd.read_csv(ROOT / "results" / "results.csv", dtype={"params": str})
    r = r[(r["params"] == "{}") & (r["cv"] == "race") & (r["folds"] == 5) & (r["n_cuts"] == 5)
          & (r["mode"] == "laps")]
    last = r.groupby("model").tail(1).set_index("model")
    rows = []
    for name, res in oof.items():
        mean = float(np.mean(res["fold_ll"]))
        logged = last["cv_logloss_mean"].get(name, np.nan)
        rows.append({"model": name, "rerun": mean, "results.csv": logged, "diff": mean - logged,
                     "logged at": last["date"].get(name, ""), "commit": last["git_commit"].get(name, "")})
    return pd.DataFrame(rows).set_index("model")


def fig06_model_comparison(oof: dict, table: pd.DataFrame):
    """Fold losses and their mean, per model."""
    order = table["rerun"].sort_values(ascending=False).index  # best at the top
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for i, name in enumerate(order):
        ll = oof[name]["fold_ll"]
        ax.scatter(ll, np.full(len(ll), i), s=14, color="#2a78d6", alpha=0.55, zorder=3,
                   label="fold" if i == 0 else None)
        ax.scatter([np.mean(ll)], [i], marker="|", s=260, lw=2.2, color="#1a1a19", zorder=4,
                   label="mean of 5 folds" if i == 0 else None)
        ax.text(max(ll) + 0.02, i, f"{np.mean(ll):.3f}", va="center", fontsize=7.5)
    ax.axvline(np.log(len(CLASSES)), color="#c0392b", ls="--", lw=1, label=f"uniform (ln 5 = {np.log(5):.3f})")
    ax.set_yticks(range(len(order)), order)
    ax.set(xlabel="out-of-fold log loss (lower is better)")
    ax.set_title("Cross-validated log loss per model", pad=20)
    ax.set_xlim(right=max(max(r["fold_ll"]) for r in oof.values()) + 0.12)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
    fig.tight_layout()
    save(fig, "06_model_comparison")


def fig07_confusion(oof: dict, names=("res_catboost", "logreg")):
    """Row-normalised confusion matrices of two models."""
    from src.metrics import confusion_matrix

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
    out = {}
    for ax, name in zip(axes, names):
        y, p = np.concatenate(oof[name]["y"]), np.vstack(oof[name]["p"])
        cm = confusion_matrix(y, p)
        out[name] = cm
        im = ax.imshow(cm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                v = cm.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "#1a1a19")
        ax.set_xticks(range(5), [SHORT[c] for c in CLASSES], fontsize=7)
        ax.set_yticks(range(5), [SHORT[c].replace("\n", "") for c in CLASSES] if name == names[0] else [],
                      fontsize=7)
        ax.set(xlabel="predicted (argmax)", ylabel="true class" if name == names[0] else "")
        ax.set_title(name)
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="share of true class")
    fig.suptitle("Confusion matrices, row-normalised (pooled out-of-fold)", fontweight="bold", fontsize=9, y=1.0)
    save(fig, "07_confusion")
    return out


def reliability(y, p, k, n_bins=10):
    """Quantile-binned reliability curve of class index k."""
    from src.metrics import clip_and_normalise

    p = clip_and_normalise(p)
    df = pd.DataFrame({"p": p[:, k], "hit": y == CLASSES[k]})
    bins = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    return df.groupby(bins, observed=True).agg(p=("p", "mean"), hit=("hit", "mean"), n=("p", "size"))


def fig08_calibration(oof: dict, names=("res_catboost", "logreg")):
    """One-vs-rest reliability curves of two models."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True)
    out = {}
    for ax, name in zip(axes, names):
        y, p = np.concatenate(oof[name]["y"]), np.vstack(oof[name]["p"])
        ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="perfect")
        out[name] = {}
        for k, cls in enumerate(CLASSES):
            cal = reliability(y, p, k)
            out[name][cls] = cal
            ax.plot(cal["p"], cal["hit"], marker="o", ms=2.5, lw=1.2, color=CLASS_COLORS[cls], label=cls)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean predicted probability", title=name)
        ax.set_aspect("equal")
    axes[0].set_ylabel("observed frequency")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Reliability (one-vs-rest, 10 quantile bins per class)", fontweight="bold", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "08_calibration")
    return out


def error_table(res: dict, folds) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean log loss, rows, races and share of the loss, by true class and by weather regime."""
    from src.models.robust import REGIMES, weather_regime

    y = np.concatenate(res["y"])
    p = np.vstack(res["p"])
    ll = -np.log(p[np.arange(len(y)), pd.Index(CLASSES).get_indexer(y)])
    regime = np.concatenate([weather_regime(ev) for _, ev in folds])
    race = np.concatenate([ev["race_id"].to_numpy() for _, ev in folds])
    keys = pd.concat(res["keys"], ignore_index=True)
    assert (keys["race_id"].to_numpy() == race).all(), "cached OOF rows do not match the folds"
    d = pd.DataFrame({"y": y, "regime": regime, "race": race, "ll": ll})

    def agg(by, order):
        t = d.groupby(by).agg(mean_ll=("ll", "mean"), rows=("ll", "size"), races=("race", "nunique"),
                              loss=("ll", "sum"))
        t["share_of_loss"] = 100 * t["loss"] / d["ll"].sum()
        return t.reindex([o for o in order if o in t.index]).drop(columns="loss")

    return agg("y", CLASSES), agg("regime", REGIMES)


def fig09_error_analysis(res: dict, folds):
    """Where the out-of-fold loss comes from, by class and by weather regime."""
    by_class, by_regime = error_table(res, folds)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True,
                             gridspec_kw={"width_ratios": [len(by_class), len(by_regime)]})
    colors = [[CLASS_COLORS[c] for c in by_class.index], ["#5b6b7a"] * len(by_regime)]
    labels = [[SHORT[c] for c in by_class.index], [r.replace("_", " ") for r in by_regime.index]]
    for ax, t, col, lab, title in zip(axes, [by_class, by_regime], colors, labels,
                                      ["By true class", "By weather regime"]):
        x = np.arange(len(t))
        ax.bar(x, t["mean_ll"], color=col)
        for xi, (_, r) in zip(x, t.iterrows()):
            ax.text(xi, r["mean_ll"] + 0.05, f"{r['share_of_loss']:.0f}% of loss\n{int(r['races'])} races",
                    ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x, lab, fontsize=7)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean log loss per row")
    top = max(by_class["mean_ll"].max(), by_regime["mean_ll"].max())
    axes[0].set_ylim(0, top * 1.3)
    fig.suptitle("res_catboost: where the out-of-fold loss comes from", fontweight="bold", fontsize=9)
    fig.tight_layout()
    save(fig, "09_error_analysis")
    return by_class, by_regime


class ReadTracker:
    """Record which columns of X are read (DataFrame.__getitem__ / .get) while the block runs."""

    def __init__(self, columns):
        self.columns, self.read = set(columns), set()

    def __enter__(self):
        self._getitem, self._get = pd.DataFrame.__getitem__, pd.DataFrame.get
        tracker = self

        def note(key):
            keys = key if isinstance(key, (list, tuple, pd.Index, np.ndarray)) else [key]
            for k in keys:
                if isinstance(k, str) and k in tracker.columns:
                    tracker.read.add(k)

        def getitem(df, key):
            note(key)
            return tracker._getitem(df, key)

        def get(df, key, default=None):
            note(key)
            return tracker._get(df, key, default)

        pd.DataFrame.__getitem__, pd.DataFrame.get = getitem, get
        return self

    def __exit__(self, *exc):
        pd.DataFrame.__getitem__, pd.DataFrame.get = self._getitem, self._get


def permute(X: pd.DataFrame, cols, perm) -> pd.DataFrame:
    """Copy of X with the given columns permuted together (same row order for all of them)."""
    Xp = X.copy()
    for c in cols:
        Xp[c] = X[c].iloc[perm].to_numpy()
        Xp[c] = Xp[c].astype(X[c].dtype)
    return Xp


def check_groups(outputs: dict, res: dict, folds) -> dict[str, list[str]]:
    """Resolve the groups and check every column res_catboost reads is in exactly one group."""
    groups = {}
    for label, funcs, extra, excluded in PERM_GROUPS:
        cols = [c for f in funcs for c in outputs[f] if c not in excluded] + extra
        groups[label] = list(dict.fromkeys(cols))
    owner = pd.Series([g for g, cols in groups.items() for _ in cols],
                      index=[c for cols in groups.values() for c in cols])
    dup = owner[owner.index.duplicated(keep=False)]
    _, ev0 = folds[0]
    missing_cols = sorted(set(owner.index) - set(ev0.columns))
    with ReadTracker(ev0.columns) as tr:
        res["models"][0].predict_proba(ev0)
    unread_in_groups = sorted(set(owner.index) - tr.read)
    not_grouped = sorted(tr.read - set(owner.index))
    print(f"\nres_catboost reads {len(tr.read)} columns of X; groups hold {owner.index.nunique()} columns")
    # Empirical complement: permuting every column NOT recorded as read must not change predictions.
    rng = np.random.default_rng(SEED)
    others = [c for c in ev0.columns if c not in tr.read]
    p0 = res["models"][0].predict_proba(ev0)
    p1 = res["models"][0].predict_proba(permute(ev0, others, rng.permutation(len(ev0))))
    max_diff = float(np.abs(p0 - p1).max())
    print(f"permuting the {len(others)} unread columns jointly: max |Δp| = {max_diff:.2e}")
    problems = []
    if len(dup):
        problems.append(f"columns in more than one group: {dup.groupby(level=0).agg(list).to_dict()}")
    if missing_cols:
        problems.append(f"group columns absent from X: {missing_cols}")
    if not_grouped:
        problems.append(f"columns read by res_catboost but in no group: {not_grouped}")
    if max_diff > 0:
        problems.append(f"unrecorded columns change the predictions (max |Δp| = {max_diff:.2e})")
    if unread_in_groups:
        print(f"note: group columns res_catboost never reads (permuting them has no effect): {unread_in_groups}")
    if problems:
        sys.exit("STOP before figure 10:\n  " + "\n  ".join(problems))
    print("OK: every column res_catboost reads is in exactly one group")
    return groups


def permutation_importance(res: dict, folds, groups: dict) -> pd.DataFrame:
    """Increase of held-out log loss per fold when a group is permuted (same rows for all its columns)."""
    from src.metrics import clip_and_normalise, log_loss

    rows = []
    for k, (_, ev) in enumerate(folds):
        model, y = res["models"][k], ev[TARGET].to_numpy(dtype=object)
        base = log_loss(y, clip_and_normalise(model.predict_proba(ev)))
        assert abs(base - res["fold_ll"][k]) < 1e-9, "cached model does not reproduce its OOF loss"
        perms = [np.random.default_rng([SEED, k, r]).permutation(len(ev)) for r in range(N_PERM_REPEATS)]
        for label, cols in groups.items():
            inc = [log_loss(y, clip_and_normalise(model.predict_proba(permute(ev, cols, perm)))) - base
                   for perm in perms]
            rows.append({"group": label, "fold": k, "increase": float(np.mean(inc)), "sd_repeats": float(np.std(inc))})
        print(f"fold {k}: done", flush=True)
    return pd.DataFrame(rows)


def fig10_feature_importance(imp: pd.DataFrame, groups: dict):
    """Grouped permutation importance of res_catboost."""
    mean = imp.groupby("group")["increase"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    y = np.arange(len(mean))
    ax.barh(y, mean, color="#2a78d6", alpha=0.35, height=0.6, label="mean over 5 folds")
    for i, g in enumerate(mean.index):
        v = imp.loc[imp["group"] == g, "increase"]
        ax.scatter(v, np.full(len(v), i), s=10, color="#1a1a19", zorder=3, label="fold" if i == 0 else None)
        ax.text(imp["increase"].max() * 1.04, i, f"{mean[g]:+.3f}", va="center", fontsize=7)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlim(min(0, imp["increase"].min()) - 0.01, imp["increase"].max() * 1.13)
    ax.set_yticks(y, [f"{g} ({len(groups[g])})" for g in mean.index])
    ax.set(xlabel="increase in held-out log loss when the group is permuted",
           title="res_catboost: grouped permutation importance (10 repeats per fold)")
    ax.text(imp["increase"].max() * 1.04, len(mean) - 0.35, "mean", fontsize=7, fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.86, 0.02), fontsize=7)
    fig.tight_layout()
    save(fig, "10_feature_importance")
    return mean


def run_models(refit: bool = False):
    """Draw figures 06-10 and print their numbers."""
    outputs, folds = model_data()
    oof = {name: get_oof(name, folds, refit) for name in MODEL_NAMES}
    table = compare_with_results(oof)
    print("\nrerun vs latest matching results.csv row (params {}, cv=race, 5 folds, 5 cuts, mode laps)")
    print(table.round(5).to_string())
    bad = table[table["diff"].abs() > DIFF_TOL]
    if len(bad):
        sys.exit(f"STOP: |rerun - results.csv| > {DIFF_TOL} for {list(bad.index)}; no model figure written")
    for name in MODEL_NAMES:
        print(f"{name:14} folds: " + " ".join(f"{v:.4f}" for v in oof[name]["fold_ll"]))
    fig06_model_comparison(oof, table)
    cms = fig07_confusion(oof)
    for name, cm in cms.items():
        print(f"\n07 {name}:\n{cm.round(2).to_string()}")
    cal = fig08_calibration(oof)
    for name, d in cal.items():
        print(f"\n08 {name}: max |observed - predicted| per class: "
              + ", ".join(f"{c} {(t['hit'] - t['p']).abs().max():.3f}" for c, t in d.items()))
    by_class, by_regime = fig09_error_analysis(oof["res_catboost"], folds)
    print("\n09 by class:\n", by_class.round(3).to_string(), "\n09 by regime:\n", by_regime.round(3).to_string())
    groups = check_groups(outputs, oof["res_catboost"], folds)
    imp_path = cache_file("perm_importance").with_suffix(".csv")
    if imp_path.exists() and not refit:
        imp = pd.read_csv(imp_path)
    else:
        imp = permutation_importance(oof["res_catboost"], folds, groups)
        imp.to_csv(imp_path, index=False)
    mean = fig10_feature_importance(imp, groups)
    print("\n10 mean increase:\n", imp.groupby("group")["increase"].agg(["mean", "min", "max"])
          .reindex(mean.index[::-1]).round(4).to_string())


# ---------------------------------------------------------------------------------------------
# Story figures (14-15): decision patterns and learning curve
# ---------------------------------------------------------------------------------------------

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
PATTERN_BINS = 8
MIN_RACES_PER_BIN = 5
LC_SIZES = [20, 40, 60]  # plus "all" training races of the fold
LC_MODELS = {"old_logreg": "Old LogReg", "res_catboost": "Residual CatBoost"}
LC_COLORS = {"old_logreg": "#2a78d6", "res_catboost": "#c0392b"}


def story_data(refit: bool = False):
    """Race folds, pooled OOF eval rows and the 3-way blend's OOF probabilities (same rows)."""
    from scripts import make_report_tables as tables
    from src.data import load_train
    from src.features import build_features
    from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, get_folds

    fp = tables.inputs_fingerprint()
    folds = list(get_folds(build_features(load_train()), 5, SEED, DEFAULT_MODE, DEFAULT_N_CUTS, "race"))
    comp = {key: tables.fit_oof(key, folds, "race", fp, refit) for key in tables.BLENDS["blend3"]}
    res = tables.blend(comp, tables.BLENDS["blend3"])
    ev = pd.concat([e for _, e in folds], ignore_index=True)
    keys = pd.concat(res["keys"], ignore_index=True)
    assert ev[["race_id", "driver_code", "cut_id"]].equals(keys), "blend OOF rows do not match the folds"
    return folds, ev, np.vstack(res["p"]), fp


def binned(x: pd.Series, hit: np.ndarray, pred: np.ndarray, race: pd.Series) -> pd.DataFrame:
    """Quantile bins of x: mean x, observed share, mean prediction, rows, races; thin bins dropped."""
    d = pd.DataFrame({"x": x.to_numpy(float), "hit": hit, "pred": pred, "race": race.to_numpy()})
    d = d.dropna(subset=["x"])
    d["bin"] = pd.qcut(d["x"], q=PATTERN_BINS, duplicates="drop")
    t = d.groupby("bin", observed=True).agg(x=("x", "mean"), lo=("x", "min"), hi=("x", "max"),
                                            observed=("hit", "mean"), predicted=("pred", "mean"),
                                            rows=("hit", "size"), races=("race", "nunique"))
    return t[t["races"] >= MIN_RACES_PER_BIN].reset_index(drop=True)


def fig14_decision_patterns(ev: pd.DataFrame, p: np.ndarray):
    """Observed shares vs mean blend predictions for two strategy rules."""
    y = ev[TARGET].to_numpy(dtype=object)
    k_none, k_hard = CLASSES.index("NONE"), CLASSES.index("HARD")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
    out = {}

    # Left: cars already past a stop. Rows that pitted on their last visible lap are left out:
    # their `compound` still shows the outgoing tyre.
    ax = axes[0]
    later = (ev["eff_stint"] >= 2) & (ev["pitted_this_lap"] == 0)
    for comp in DRY_COMPOUNDS:
        m = (later & (ev["compound"] == comp)).to_numpy()
        if m.sum() == 0:
            continue
        t = binned(ev.loc[m, "eff_stint_to_flag_frac"], y[m] == "NONE", p[m, k_none], ev.loc[m, "race_id"])
        out[f"NONE | {comp}"] = t
        c = CLASS_COLORS[comp]
        ax.plot(t["x"], t["predicted"], color=c, lw=1.4)
        ax.scatter(t["x"], t["observed"], color=c, s=16, zorder=3, label=f"on {comp}")
    ax.set(xlabel="current tyres' age at the finish if the car\nnever stops again (share of race distance)",
           ylabel="share with no further stop (NONE)", ylim=(0, 1))
    ax.set_title("Stint 2+: no further stop?")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    # Right: cars still on their starting tyres.
    ax = axes[1]
    m = (ev["eff_stint"] == 1).to_numpy()
    t = binned(ev.loc[m, "field_post_hard"], y[m] == "HARD", p[m, k_hard], ev.loc[m, "race_id"])
    out["HARD | stint 1"] = t
    c = CLASS_COLORS["HARD"]
    ax.plot(t["x"], t["predicted"], color=c, lw=1.4, label="3-way blend (mean prediction)")
    ax.scatter(t["x"], t["observed"], color=c, s=16, zorder=3, label="observed share")
    ax.set(xlabel="share of rivals who already pitted that are\nnow on HARD tyres (smoothed)",
           ylabel="share whose next tyre is HARD", ylim=(0, 1))
    ax.set_title("Stint 1: following rivals onto HARD?")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    fig.suptitle("Decision patterns on out-of-fold rows (dots = observed, line = 3-way blend)",
                 fontweight="bold", fontsize=9)
    fig.text(0.5, -0.02, f"{PATTERN_BINS} quantile bins per curve; bins with fewer than "
             f"{MIN_RACES_PER_BIN} distinct races are dropped.", ha="center", fontsize=7, color="#555555")
    fig.tight_layout()
    save(fig, "14_decision_patterns")
    return out


def learning_curve(folds, fp: str, refit: bool = False) -> pd.DataFrame:
    """Race-CV log loss per fold when training on nested random subsets of the fold's races.

    Subsets are whole races, nested (first n of one permutation per fold, seeded [SEED, fold]);
    evaluation rows stay fixed. "All" reuses the cached full-fold OOF predictions.
    """
    import pickle

    from catboost import CatBoostError

    from scripts import make_report_tables as tables
    from src.metrics import clip_and_normalise, log_loss
    from src.models import build

    path = CACHE_DIR / f"learning_curve_{fp[:16]}.csv"
    done = pd.read_csv(path) if path.exists() and not refit else pd.DataFrame()
    rows = done.to_dict("records")
    have = {(r["model"], r["fold"], r["n_races"]) for r in rows}
    full = {"old_logreg": tables.fit_oof("old_logreg", folds, "race", fp, False),
            "res_catboost": pickle.loads(cache_file("res_catboost").read_bytes())}
    for k, (tr, ev) in enumerate(folds):
        races = np.array(sorted(tr["race_id"].unique()))
        order = np.random.default_rng([SEED, k]).permutation(races)
        y = ev[TARGET].to_numpy(dtype=object)
        for key in LC_MODELS:
            if (key, k, len(races)) not in have:
                rows.append({"model": key, "fold": k, "n_races": len(races), "all": True,
                             "log_loss": full[key]["fold_ll"][k], "error": ""})
            for n in LC_SIZES:
                if (key, k, n) in have:
                    continue
                sub = tr[tr["race_id"].isin(order[:n])]
                model, params = tables.COMPONENTS[key]
                try:
                    p = clip_and_normalise(build(model, **params).fit(sub, sub[TARGET]).predict_proba(ev))
                    ll, err = log_loss(y, p), ""
                except CatBoostError as e:  # e.g. a residual bag without WET_OR_INTER
                    ll, err = np.nan, str(e)
                rows.append({"model": key, "fold": k, "n_races": n, "all": False, "log_loss": ll, "error": err})
                print(f"learning curve: {key} fold {k} n = {n}: {ll:.4f} {err}", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)  # incremental: a crash keeps the fits
    lc = pd.DataFrame(rows)
    lc.to_csv(path, index=False)
    return lc


def fig15_learning_curve(lc: pd.DataFrame):
    """Fold dots and mean line per model. A model's mean uses only the folds where every plotted
    size was fitted, so all points of one line average the same folds."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    n_all = lc.loc[lc["all"], "n_races"]
    x_all = float(n_all.mean())  # "all" is 75-77 races depending on the fold
    lc = lc.assign(x=np.where(lc["all"], x_all, lc["n_races"]))
    notes = []
    for key, label in LC_MODELS.items():
        d = lc[lc["model"] == key]
        c = LC_COLORS[key]
        ax.scatter(d["x"], d["log_loss"], s=12, color=c, alpha=0.35, zorder=3)
        sizes = sorted(d.loc[d["log_loss"].notna(), "x"].unique())
        ok = d[d["x"].isin(sizes)].groupby("fold")["log_loss"].apply(lambda v: v.notna().all())
        folds_ok = list(ok[ok].index)
        mean = d[d["fold"].isin(folds_ok) & d["x"].isin(sizes)].groupby("x")["log_loss"].mean()
        which = "5 folds" if len(folds_ok) == 5 else f"folds {', '.join(map(str, folds_ok))}"
        ax.plot(mean.index, mean.to_numpy(), color=c, marker="o", ms=4, lw=1.6, label=f"{label}: mean of {which}")
        for x, v in mean.items():
            ax.text(x, v + (0.025 if key == "old_logreg" else -0.025), f"{v:.3f}", ha="center",
                    va="bottom" if key == "old_logreg" else "top", fontsize=6.5, color=c)
        failed = d[d["log_loss"].isna()]
        if len(failed):
            at = failed.groupby("n_races")["fold"].apply(lambda f: ", ".join(map(str, f)))
            notes.append(f"{label}: {len(failed)} of {len(d)} fits failed (a CatBoost bag without "
                         f"WET_OR_INTER rows): " + "; ".join(f"{n} races, fold {f}" for n, f in at.items()))
    ax.set_xticks(LC_SIZES + [x_all], [str(n) for n in LC_SIZES] + [f"all ({n_all.min()})" if n_all.min() == n_all.max() else f"all ({n_all.min()}–{n_all.max()})"])
    ax.scatter([], [], s=12, color="grey", alpha=0.35, label="single fold")
    ax.set(xlabel="training races per fold (nested random subsets of whole races)",
           ylabel="race CV log loss\n(same evaluation rows)")
    ax.set_xlim(12, x_all + 8)
    ax.set_title("Learning curve")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    if notes:
        fig.text(0.01, -0.03, "\n".join(notes), fontsize=6.5, color="#555555", ha="left", va="top")
    fig.tight_layout()
    save(fig, "15_learning_curve")


def run_story(refit: bool = False):
    """Draw figures 14-15 and print their numbers."""
    folds, ev, p, fp = story_data(refit)
    for name, t in fig14_decision_patterns(ev, p).items():
        rho = t["x"].corr(t["observed"], method="spearman")
        print(f"\n14 {name}: Spearman(x, observed) = {rho:+.2f}, observed {t['observed'].min():.2f}"
              f"-{t['observed'].max():.2f}\n{t.round(3).to_string()}")
    lc = learning_curve(folds, fp, refit)
    fig15_learning_curve(lc)
    print("\n15 learning curve (mean, SD over folds):\n",
          lc.groupby(["model", "all", "n_races"])["log_loss"].agg(["mean", "std", "count"]).round(4).to_string())
    if (lc["error"].fillna("") != "").any():
        print("fits that failed:\n", lc[lc["error"].fillna("") != ""].to_string())


def main():
    """Command line: draw the requested group of figures (default: all)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["eda", "models", "story"], default=None)
    ap.add_argument("--refit", action="store_true", help="ignore cached OOF predictions and models")
    args = ap.parse_args()
    if args.only in (None, "eda"):
        run_eda()
    if args.only in (None, "models"):
        run_models(refit=args.refit)
    if args.only in (None, "story"):
        run_story(refit=args.refit)




if __name__ == "__main__":
    main()
