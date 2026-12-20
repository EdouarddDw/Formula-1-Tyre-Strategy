"""Diagnostic figures and numbers of the selected 3-way blend (race CV, out-of-fold).

    uv run python scripts/make_blend_diagnostics.py            # fit what is not cached
    uv run python scripts/make_blend_diagnostics.py --refit    # ignore the cache

Writes report/figures/11_blend_confusion_calibration.png, 12_blend_loss_breakdown.png and
report/tables/blend_diagnostics.txt. Same folds, simulated cuts, members and weights as
scripts/make_report_tables.py (BLENDS["blend3"]), whose out-of-fold cache it shares.
Read-only with respect to src/, results/ and evaluate.py.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts import make_report_figures as figs
from scripts import make_report_tables as tables
from scripts.blend_check import inputs_fingerprint
from src.config import CLASSES, N_FOLDS, SEED
from src.data import load_train
from src.features import build_features
from src.metrics import confusion_matrix
from src.models.robust import REGIMES, weather_regime
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, get_folds

BLEND = "blend3"
SHORT = {"SOFT": "SOFT", "MEDIUM": "MEDIUM", "HARD": "HARD", "WET_OR_INTER": "WET/\nINTER", "NONE": "NONE"}
GREY = "#5b6b7a"


def blend_rows(refit: bool) -> pd.DataFrame:
    """One row per scored out-of-fold car-cut: true class, blend probabilities, loss, context."""
    feats = build_features(load_train())
    folds = list(get_folds(feats, N_FOLDS, SEED, DEFAULT_MODE, DEFAULT_N_CUTS, "race"))
    fp = inputs_fingerprint()
    oof = {key: tables.fit_oof(key, folds, "race", fp, refit) for key in tables.BLENDS[BLEND]}
    res = tables.blend(oof, tables.BLENDS[BLEND])
    ev = pd.concat([e for _, e in folds], ignore_index=True)
    keys = pd.concat(res["keys"], ignore_index=True)
    assert (keys["race_id"].to_numpy() == ev["race_id"].to_numpy()).all(), "OOF rows do not match the folds"
    y, p = np.concatenate(res["y"]), np.vstack(res["p"])
    d = pd.DataFrame(p, columns=[f"p_{c}" for c in CLASSES])
    d["y"] = y
    d["fold"] = np.concatenate([np.full(len(v), k) for k, v in enumerate(res["y"])])
    d["race_id"] = ev["race_id"].to_numpy()
    d["regime"] = np.concatenate([weather_regime(e) for _, e in folds])
    d["stint"] = np.where(ev["eff_stint"].to_numpy() >= 2, "stint 2+", "stint 1")
    d["ll"] = -np.log(p[np.arange(len(y)), pd.Index(CLASSES).get_indexer(y)])
    d["pred"] = np.asarray(CLASSES)[p.argmax(axis=1)]
    d["conf"] = p.max(axis=1)
    return d


def proba(d: pd.DataFrame) -> np.ndarray:
    return d[[f"p_{c}" for c in CLASSES]].to_numpy()


def loss_by(d: pd.DataFrame, by: str, order) -> pd.DataFrame:
    t = d.groupby(by).agg(mean_ll=("ll", "mean"), rows=("ll", "size"), races=("race_id", "nunique"),
                          accuracy=("pred", lambda s: (s == d.loc[s.index, "y"]).mean()), loss=("ll", "sum"))
    t["share_of_loss"] = 100 * t["loss"] / d["ll"].sum()
    t["share_of_rows"] = 100 * t["rows"] / len(d)
    return t.reindex([o for o in order if o in t.index]).drop(columns="loss")


def fig11(d: pd.DataFrame) -> None:
    y, p = d["y"].to_numpy(dtype=object), proba(d)
    fig, (a, b) = plt.subplots(1, 2, figsize=(figs.WIDTH, 3.2))
    cm = confusion_matrix(y, p)
    im = a.imshow(cm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            v = cm.iat[i, j]
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else "#1a1a19")
    a.set_xticks(range(5), [SHORT[c] for c in CLASSES], fontsize=7)
    a.set_yticks(range(5), [SHORT[c].replace("\n", "") for c in CLASSES], fontsize=7)
    a.set(xlabel="predicted (argmax)", ylabel="true class", title="Confusion matrix (row-normalised)")
    a.grid(False)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)

    b.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="perfect")
    for k, cls in enumerate(CLASSES):
        cal = figs.reliability(y, p, k)
        b.plot(cal["p"], cal["hit"], marker="o", ms=2.5, lw=1.2, color=figs.CLASS_COLORS[cls], label=SHORT[cls].replace("\n", ""))
    b.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean predicted probability", ylabel="observed frequency",
          title="Reliability (one-vs-rest, 10 quantile bins)")
    b.set_aspect("equal")
    b.legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout()
    figs.save(fig, "11_blend_confusion_calibration")


def fig12(d: pd.DataFrame) -> None:
    parts = [("By true class", loss_by(d, "y", CLASSES), [figs.CLASS_COLORS[c] for c in CLASSES], SHORT),
             ("By weather regime", loss_by(d, "regime", REGIMES), GREY, {r: r.replace("_", "\n") for r in REGIMES}),
             ("By stint", loss_by(d, "stint", ["stint 1", "stint 2+"]), GREY, {})]
    fig, axes = plt.subplots(1, 3, figsize=(figs.WIDTH, 2.9), sharey=True,
                             gridspec_kw={"width_ratios": [len(t) for _, t, _, _ in parts]})
    for ax, (title, t, color, labels) in zip(axes, parts):
        x = np.arange(len(t))
        ax.bar(x, t["mean_ll"], color=color)
        for xi, (_, r) in zip(x, t.iterrows()):
            ax.text(xi, r["mean_ll"] + 0.04, f"{r['share_of_loss']:.0f}%\n{int(r['races'])} r.", ha="center",
                    va="bottom", fontsize=6, zorder=3, bbox=dict(fc="white", ec="none", pad=0.6))
        ax.set_xticks(x, [labels.get(i, i) for i in t.index], fontsize=6.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].axhline(d["ll"].mean(), color="#1a1a19", lw=0.8, ls=":")
    for ax in axes[1:]:
        ax.axhline(d["ll"].mean(), color="#1a1a19", lw=0.8, ls=":")
    axes[0].set_ylabel("mean log loss per row")
    axes[0].set_ylim(0, max(t["mean_ll"].max() for _, t, _, _ in parts) * 1.25)
    fig.text(0.5, -0.02, "Labels: share of the total out-of-fold loss, number of distinct races. Dotted line: overall mean.",
             ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout()
    figs.save(fig, "12_blend_loss_breakdown")


def report(d: pd.DataFrame) -> str:
    y, p = d["y"].to_numpy(dtype=object), proba(d)
    fold = d.groupby("fold")["ll"].mean()
    race = d.groupby("race_id").agg(ll=("ll", "mean"), rows=("ll", "size"), regime=("regime", lambda s: (s != "dry").mean()))
    worst = race.sort_values("ll", ascending=False)
    lines = [f"3-way blend {tables.BLENDS[BLEND]}, race CV, {len(d)} out-of-fold rows, {d['race_id'].nunique()} races",
             f"fold log loss: {fold.round(4).tolist()}  mean {fold.mean():.4f}  SD {fold.std(ddof=1):.4f}",
             f"accuracy {(d['pred'] == d['y']).mean():.4f}",
             "\nconfusion matrix, row-normalised\n" + confusion_matrix(y, p).round(3).to_string()]
    for title, by, order in [("true class", "y", CLASSES), ("weather regime", "regime", REGIMES),
                             ("stint", "stint", ["stint 1", "stint 2+"])]:
        lines.append(f"\nloss by {title}\n" + loss_by(d, by, order).round(3).to_string())
    lines.append("\nreliability, one-vs-rest, 10 quantile bins (ECE = row-weighted mean |predicted - observed|)")
    for k, cls in enumerate(CLASSES):
        cal = figs.reliability(y, p, k)
        gap = (cal["p"] - cal["hit"]).abs()
        lines.append(f"  {cls:13} ECE {(cal['n'] * gap).sum() / cal['n'].sum():.4f}  max gap {gap.max():.3f}  "
                     f"top bin: predicted {cal['p'].iloc[-1]:.3f}, observed {cal['hit'].iloc[-1]:.3f}")
    top = d.groupby(pd.cut(d["conf"], [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), observed=True).agg(
        confidence=("conf", "mean"), accuracy=("pred", lambda s: (s == d.loc[s.index, "y"]).mean()), rows=("conf", "size"))
    lines.append("\ntop-label reliability\n" + top.round(3).to_string())
    for thr in (0.05, 0.10):
        m = p[np.arange(len(y)), pd.Index(CLASSES).get_indexer(y)] < thr
        lines.append(f"rows with p(true class) < {thr}: {100 * m.mean():.2f}% of rows, {100 * d['ll'][m].sum() / d['ll'].sum():.1f}% of loss")
    lines.append(f"lowest p(true class) {np.exp(-d['ll'].max()):.4f}, largest row loss {d['ll'].max():.3f}")
    lines.append("\nrace-level mean log loss quantiles: " + str(race["ll"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict()))
    lines.append("5 worst races (ll, rows, share of non-dry rows)\n" + worst.head(5).round(3).to_string())
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", action="store_true", help="ignore cached out-of-fold predictions")
    args = ap.parse_args()
    d = blend_rows(args.refit)
    fig11(d)
    fig12(d)
    out = tables.TABLE_DIR / "blend_diagnostics.txt"
    out.write_text(report(d))
    print(out.read_text())
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
