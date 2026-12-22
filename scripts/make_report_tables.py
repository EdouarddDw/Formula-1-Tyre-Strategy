"""Write the report tables (LaTeX, booktabs) and their CSV twins to report/tables/.

    uv run python scripts/make_report_tables.py            # fit what is not cached, write tables
    uv run python scripts/make_report_tables.py --refit    # ignore the cache

model_comparison: race CV (GroupKFold on race_id) and circuit CV (GroupKFold on circuit_id),
both fold-mean log loss ± SD over the 5 folds, with the same folds and simulated cuts as
evaluate.py; accuracy and macro F1 of the pooled race-CV out-of-fold argmax (as evaluate.py);
Kaggle public score and gap = public - race CV.
per_class: precision / recall / F1 / rows / distinct races per class of the 3-way blend.
comparison_stats.txt: the race-by-race numbers quoted in the model comparison section.

Read-only with respect to src/, results/ and evaluate.py: never appends to results/results.csv
and never writes to results/oof/. Out-of-fold predictions are cached in report/.cache/
(gitignored), keyed by the inputs fingerprint of scripts/blend_check.py; race-CV predictions of
default-parameter models are shared with scripts/make_report_figures.py.
"""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostError
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, precision_recall_fscore_support

from scripts import make_report_figures as figs
from scripts.blend_check import inputs_fingerprint
from src.config import CLASSES, N_FOLDS, SEED, TARGET
from src.data import load_test, load_train
from src.features import build_features
from src.late_blends import look_ahead_blend, two_stage_blend
from src.metrics import accuracy, clip_and_normalise, log_loss
from src.models import build
from src.race_features import add_race_features
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, get_folds

TABLE_DIR = ROOT / "report" / "tables"
CACHE_DIR = figs.CACHE_DIR
SCHEMES = ("race", "circuit")

OLD_LOGREG = {"C": 0.03, "calib_rows": "all", "design": "old", "feature_set": "base",
              "out_hi": None, "out_lo": None}
# Single models needed for the table and the blends: key -> (registry name, params).
COMPONENTS = {
    "old_logreg": ("logreg", OLD_LOGREG),
    "default_logreg": ("logreg", {}),
    "xgb_d3": ("xgboost", {"max_depth": 3}),
    "bagged_xgb": ("xgboost", {"max_depth": 3, "n_bags": 5}),
    "base_mlp": ("mlp", {"feature_set": "base"}),
    "ensemble": ("ensemble", {}),
    "res_catboost": ("res_catboost", {}),
    "transition": ("transition", {"alpha": 5}),  # as submitted
    "random_forest": ("random_forest", {}),
    "prior": ("prior", {}),
}
BLENDS = {  # weighted arithmetic mean of probabilities, as scripts/blend.py
    "blend3": {"old_logreg": 0.5, "bagged_xgb": 0.3, "base_mlp": 0.2},
    "blend2": {"old_logreg": 0.7, "xgb_d3": 0.3},  # as submitted
}
LATE = {"two_stage": two_stage_blend, "look_ahead": look_ahead_blend}  # also need add_race_features()

# Kaggle public scores (team submissions list, read 22 Dec 2026). File -> score.
PUBLIC = {
    "two_stage": ("best_submission.csv", 1.0686),
    "look_ahead": ("look_ahead_submission.csv", 1.0688),
    "blend3": ("cand1_3way.csv", 1.0819),
    "blend2": ("blend_oldlogreg70_robustxgb30.csv", 1.0829),
    "old_logreg": ("logreg_2026-12-09.csv", 1.1017),
    "ensemble": ("ensemble_2026-12-10.csv", 1.1282),
    "default_logreg": ("logreg_2026-12-16.csv", 1.1548),
    "res_catboost": ("res_catboost_2026-12-10.csv", 1.1814),
    "transition": ("transition_2026-11-27.csv", 1.3669),
}
# Submitted on 10 Dec before a small code change: race CV at submission time (results.csv,
# 2026-12-10T15:36 / 15:41, 5 folds x 5 cuts). Used for the race CV column and the gap.
AT_SUBMISSION = {"res_catboost": (0.92893, 0.07466), "ensemble": (0.93742, 0.06429)}

ROWS = [  # (key, label in the table)
    ("two_stage", "Two-stage blend"),
    ("look_ahead", "Look-ahead blend"),
    ("blend3", "3-way blend"),
    ("blend2", "2-way blend"),
    ("old_logreg", "Simple LogReg"),
    ("ensemble", "4-model ensemble"),
    ("default_logreg", "Extended LogReg"),
    ("res_catboost", "Residual CatBoost"),
    ("transition", "Transition table"),
    ("base_mlp", "Base MLP"),
    ("random_forest", "Random forest"),
    ("bagged_xgb", "Bagged XGBoost"),
    ("prior", "Prior"),
    ("uniform", "Uniform"),
]
SELECTED = "blend3"


def cache_path(key: str, scheme: str, fp: str) -> Path:
    """Cache file of one component's out-of-fold predictions under one CV scheme."""
    model, params = COMPONENTS[key]
    h = hashlib.sha256(json.dumps([model, params, scheme, N_FOLDS, DEFAULT_N_CUTS, SEED, DEFAULT_MODE],
                                  sort_keys=True).encode()).hexdigest()[:12]
    return CACHE_DIR / f"table_{key}_{scheme}_{h}_{fp[:16]}.pkl"


def fit_oof(key: str, folds, scheme: str, fp: str, refit: bool) -> dict:
    """Per-fold log loss, y, p and eval-row keys of one component, cached in report/.cache/."""
    model, params = COMPONENTS[key]
    if scheme == "race" and params == {} and model in figs.MODEL_NAMES:
        res = figs.get_oof(model, folds, refit)  # shared with the figure script
        return {k: res[k] for k in ("fold_ll", "y", "p", "keys")}
    path = cache_path(key, scheme, fp)
    if path.exists() and not refit:
        print(f"[{scheme}] {key}: cached ({path.name})")
        return pickle.loads(path.read_bytes())
    res = {"fold_ll": [], "y": [], "p": [], "keys": []}
    for k, (tr, ev) in enumerate(folds):
        try:
            fitted = build(model, **params).fit(tr, tr[TARGET])
        except CatBoostError as e:  # circuit CV: a residual CatBoost bag without WET_OR_INTER
            res = {"failed": f"fold {k}: {e}"}
            print(f"[{scheme}] {key} cannot be fitted: {res['failed']}", flush=True)
            break
        p = clip_and_normalise(fitted.predict_proba(ev))
        y = ev[TARGET].to_numpy(dtype=object)
        res["fold_ll"].append(log_loss(y, p))
        res["y"].append(y)
        res["p"].append(p)
        res["keys"].append(ev[["race_id", "driver_code", "cut_id"]].reset_index(drop=True))
        print(f"[{scheme}] {key} fold {k}: {res['fold_ll'][-1]:.4f}", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(res))
    tmp.replace(path)
    return res


def fit_late(key: str, folds, scheme: str, fp: str, refit: bool) -> dict:
    """Same as fit_oof for one of the LATE blends; folds must hold the add_race_features() columns."""
    path = CACHE_DIR / f"table_{key}_{scheme}_{fp[:16]}.pkl"
    if path.exists() and not refit:
        print(f"[{scheme}] {key}: cached ({path.name})")
        return pickle.loads(path.read_bytes())
    ps = Parallel(n_jobs=N_FOLDS)(delayed(LATE[key])(tr, ev) for tr, ev in folds)
    ys = [ev[TARGET].to_numpy(dtype=object) for _, ev in folds]
    res = {"fold_ll": [log_loss(y, p) for y, p in zip(ys, ps)], "y": ys, "p": ps,
           "keys": [ev[["race_id", "driver_code", "cut_id"]].reset_index(drop=True) for _, ev in folds]}
    print(f"[{scheme}] {key} folds: " + " ".join(f"{v:.4f}" for v in res["fold_ll"]), flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(res))
    return res


def comparison_stats(oof: dict) -> str:
    """Race-by-race comparison of the 3-way blend with its parts and with the two-stage blend."""
    keys = [*BLENDS["blend3"], "blend3", "two_stage"]
    for key in keys:
        assert all(a.equals(b) for a, b in zip(oof["blend3"]["keys"], oof[key]["keys"])), f"{key}: rows differ"
    y = pd.Index(CLASSES).get_indexer(np.concatenate(oof["blend3"]["y"]))
    race = pd.concat(oof["blend3"]["keys"], ignore_index=True)["race_id"]
    loss = pd.DataFrame({k: -np.log(np.vstack(oof[k]["p"])[np.arange(len(y)), y]) for k in keys})
    by_race = loss.groupby(race).mean()
    best = by_race[list(BLENDS["blend3"])].idxmin(axis=1).value_counts()

    total, n = loss["blend3"].groupby(race).sum().to_numpy(), race.value_counts(sort=False).sort_index().to_numpy()
    draw = np.random.default_rng(0).integers(0, len(n), (20000, 92))  # 92 = races in the test set
    spread = (total[draw].sum(axis=1) / n[draw].sum(axis=1)).std()

    gain = (loss["blend3"] - loss["two_stage"]).groupby(race).sum().sort_values(ascending=False)
    return "\n".join([
        f"{len(y)} out-of-fold rows, {len(n)} races, race CV",
        f"best of the three parts of the 3-way blend, number of races: {best.to_dict()}",
        f"3-way blend, SD of the log loss over random sets of 92 races: {spread:.3f}",
        f"two-stage blend better than the 3-way blend in {(gain > 0).sum()} races",
        f"share of that gain from the five best races: {100 * gain.iloc[:5].sum() / gain.sum():.0f}% {list(gain.index[:5])}",
    ]) + "\n"


def blend(oof: dict, weights: dict) -> dict:
    """Fold-wise weighted mean of the components' probabilities."""
    first = oof[next(iter(weights))]
    for key in weights:
        for a, b in zip(first["keys"], oof[key]["keys"]):
            assert a.equals(b), f"{key}: eval rows differ from the other blend members"
    ps = [sum(w * oof[key]["p"][k] for key, w in weights.items()) for k in range(len(first["y"]))]
    return {"fold_ll": [log_loss(y, p) for y, p in zip(first["y"], ps)], "y": first["y"], "p": ps,
            "keys": first["keys"]}


def summarise(res: dict) -> dict:
    """Mean and SD of the fold log losses, pooled accuracy and macro F1 (NaN if the fit failed)."""
    if "failed" in res:
        return dict.fromkeys(["mean", "sd", "accuracy", "macro_f1"], np.nan)
    ll = res["fold_ll"]
    y, p = np.concatenate(res["y"]), np.vstack(res["p"])
    pred = np.asarray(CLASSES)[p.argmax(axis=1)]
    return {"mean": float(np.mean(ll)), "sd": float(np.std(ll, ddof=1)), "accuracy": accuracy(y, p),
            "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0))}


def uniform(folds_y: list) -> dict:
    """Same summary for the uniform prediction (1/5 per class)."""
    ll = [log_loss(y, np.full((len(y), len(CLASSES)), 1 / len(CLASSES))) for y in folds_y]
    return {"mean": float(np.mean(ll)), "sd": float(np.std(ll, ddof=1)), "accuracy": np.nan, "macro_f1": np.nan}


# ---------------------------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------------------------


def fmt(v, nd=3) -> str:
    """Number with nd decimals, "--" if missing."""
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def bold_if(s: str, best: bool) -> str:
    """Wrap a table cell in \\textbf when it is the best of its column."""
    return rf"\textbf{{{s}}}" if best and s != "--" else s


def comparison_latex(t: pd.DataFrame) -> str:
    """LaTeX source of the model comparison table."""
    def best(col, how):
        r = t[col].round(4 if col == "public" else 3).dropna()  # decimals shown in the table
        target = (r.abs().min() if how == "absmin" else r.min() if how == "min" else r.max())
        return (r.abs() if how == "absmin" else r) == target

    marks = {c: best(c, h) for c, h in [("race_mean", "min"), ("circuit_mean", "min"), ("accuracy", "max"),
                                         ("macro_f1", "max"), ("public", "min"), ("gap", "absmin")]}
    lines = []
    for key, r in t.iterrows():
        b = lambda c: bool(marks[c].get(key, False))  # noqa: E731
        name = r["label"] + (r"$^{\star}$" if key == SELECTED else "")
        race = bold_if(fmt(r["race_mean"]), b("race_mean")) + rf" $\pm$ {fmt(r['race_sd'])}"
        if key in AT_SUBMISSION:
            race += r"$^{a}$"
        if np.isnan(r["circuit_mean"]):
            circ = r"--$^{b}$"
        else:
            circ = bold_if(fmt(r["circuit_mean"]), b("circuit_mean")) + rf" $\pm$ {fmt(r['circuit_sd'])}"
        gap = "--" if np.isnan(r["gap"]) else bold_if(f"{r['gap']:+.3f}", b("gap"))
        cells = [name, race, circ, bold_if(fmt(r["accuracy"]), b("accuracy")),
                 bold_if(fmt(r["macro_f1"]), b("macro_f1")), bold_if(fmt(r["public"], 4), b("public")), gap]
        lines.append("    " + " & ".join(cells) + r" \\")
        if key == "transition":  # models with a public score above, without below
            lines.append(r"    \midrule")
    body = "\n".join(lines)
    return rf"""% Generated by scripts/make_report_tables.py -- do not edit by hand.
% Needs \usepackage{{booktabs}}.
\begin{{table}}[htbp]
  \centering
  \small
  \setlength{{\tabcolsep}}{{4pt}}
  \begin{{tabular}}{{@{{}}lcccccc@{{}}}}
    \toprule
    Model & Race CV & Circuit CV & Accuracy & Macro F1 & Public & Gap \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
  \par\smallskip
  \begin{{minipage}}{{\linewidth}}
    \footnotesize
    Race CV: GroupKFold on races; circuit CV: GroupKFold on circuits (every evaluation circuit
    unseen in training). Both are the mean $\pm$ SD of the log loss over 5 folds, with 5 simulated
    official cuts per held-out race. Accuracy and macro F1: argmax of the pooled race-CV
    out-of-fold predictions. Public: Kaggle public leaderboard log loss. Gap = public $-$ race CV.
    Bold: best value per column (lowest log loss, highest accuracy and F1, gap closest to 0).
    Rows sorted by public score, then by race CV.
    3-way blend: $0.5$ Simple LogReg $+ \, 0.3$ bagged XGBoost $+ \, 0.2$ base MLP.
    2-way blend: $0.7$ Simple LogReg $+ \, 0.3$ XGBoost (depth 3, one seed).
    Look-ahead blend: $0.4$ LogReg $+ \, 0.4$ XGBoost $+ \, 0.2$ MLP, with features from the
    look-ahead window and the result status. Two-stage blend: $0.5$ LogReg $+ \, 0.5$ two-stage
    XGBoost, same extra features, with a rain correction.
    $^{{\star}}$\,Selected model.
    $^{{a}}$\,Submitted on 10 December, before a small code change: race CV and gap use the race CV
    at submission time; accuracy and macro F1 come from the current code.
    $^{{b}}$\,Not available: under circuit CV some residual CatBoost bags contain no
    WET\_OR\_INTER row, and CatBoost cannot be fitted with the five-class LogReg baseline.
  \end{{minipage}}
  \caption{{Model comparison.}}
  \label{{tab:model-comparison}}
\end{{table}}
"""


def per_class_latex(t: pd.DataFrame) -> str:
    """LaTeX source of the per-class table."""
    best = {c: t.loc[CLASSES, c].round(3).max() for c in ("precision", "recall", "f1")}
    lines = []
    for cls, r in t.iterrows():
        if cls == "macro":
            lines.append(r"    \midrule")
        name = {"WET_OR_INTER": r"WET\_OR\_INTER", "macro": "Macro average"}.get(cls, cls)
        cells = [name] + [bold_if(fmt(r[c]), cls != "macro" and round(r[c], 3) == best[c])
                          for c in ("precision", "recall", "f1")]
        cells += [f"{int(r['rows']):,}".replace(",", "\\,"), f"{int(r['races'])}"]
        lines.append("    " + " & ".join(cells) + r" \\")
    body = "\n".join(lines)
    return rf"""% Generated by scripts/make_report_tables.py -- do not edit by hand.
% Needs \usepackage{{booktabs}}.
\begin{{table}}[htbp]
  \centering
  \small
  \begin{{tabular}}{{@{{}}lccccc@{{}}}}
    \toprule
    True class & Precision & Recall & F1 & Rows & Races \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
  \par\smallskip
  \begin{{minipage}}{{\linewidth}}
    \footnotesize
    3-way blend ($0.5$ Simple LogReg $+ \, 0.3$ bagged XGBoost $+ \, 0.2$ base MLP), argmax of the
    pooled race-CV out-of-fold predictions (5 folds, 5 simulated cuts per race). Rows: scored
    car-cuts whose true next compound is the class; races: distinct races among them. Bold: best
    class per column.
  \end{{minipage}}
  \caption{{Per-class precision, recall and F1 of the selected 3-way blend.}}
  \label{{tab:per-class}}
\end{{table}}
"""


def per_class(res: dict) -> pd.DataFrame:
    """Precision, recall, F1, rows and distinct races per true class, plus the macro average."""
    y, p = np.concatenate(res["y"]), np.vstack(res["p"])
    pred = np.asarray(CLASSES)[p.argmax(axis=1)]
    prec, rec, f1, n = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    race = pd.concat(res["keys"], ignore_index=True)["race_id"]
    races = race.groupby(y).nunique().reindex(CLASSES)
    t = pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "rows": n, "races": races.to_numpy()},
                     index=CLASSES)
    t.loc["macro"] = [prec.mean(), rec.mean(), f1.mean(), n.sum(), race.nunique()]
    return t


def main():
    """Command line: score every model and blend, then write the LaTeX tables and CSV twins."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", action="store_true", help="ignore cached out-of-fold predictions")
    args = ap.parse_args()

    fp = inputs_fingerprint()
    feats = build_features(load_train())
    feats_late, _ = add_race_features(feats, build_features(load_test()))
    oof, stats = {}, {}
    for scheme in SCHEMES:
        folds = list(get_folds(feats, N_FOLDS, SEED, DEFAULT_MODE, DEFAULT_N_CUTS, scheme))
        folds_late = list(get_folds(feats_late, N_FOLDS, SEED, DEFAULT_MODE, DEFAULT_N_CUTS, scheme))
        oof[scheme] = {key: fit_oof(key, folds, scheme, fp, args.refit) for key in COMPONENTS}
        for name, w in BLENDS.items():
            oof[scheme][name] = blend(oof[scheme], w)
        for key in LATE:
            oof[scheme][key] = fit_late(key, folds_late, scheme, fp, args.refit)
        stats[scheme] = {key: summarise(res) for key, res in oof[scheme].items()}
        stats[scheme]["uniform"] = uniform(oof[scheme]["prior"]["y"])
        del folds, folds_late

    rows = []
    for key, label in ROWS:
        race, circ = stats["race"][key], stats["circuit"][key]
        r_mean, r_sd = AT_SUBMISSION.get(key, (race["mean"], race["sd"]))
        public = PUBLIC.get(key, (None, np.nan))[1]
        rows.append({"key": key, "label": label, "race_mean": r_mean, "race_sd": r_sd,
                     "race_mean_current": race["mean"], "circuit_mean": circ["mean"], "circuit_sd": circ["sd"],
                     "accuracy": race["accuracy"], "macro_f1": race["macro_f1"], "public": public,
                     "gap": public - r_mean, "public_file": PUBLIC.get(key, ("", None))[0],
                     "selected": key == SELECTED, "race_cv_at_submission": key in AT_SUBMISSION})
    t = pd.DataFrame(rows).set_index("key")
    has_pub = t["public"].notna()
    t = pd.concat([t[has_pub].sort_values("public"), t[~has_pub].sort_values("race_mean")])
    assert t.index[has_pub.sum() - 1] == "transition", "the \\midrule after 'transition' assumes it is last with a score"

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "model_comparison.tex").write_text(comparison_latex(t))
    t.drop(columns="label").rename_axis("model").round(5).to_csv(TABLE_DIR / "model_comparison.csv")
    pc = per_class(oof["race"]["blend3"])
    (TABLE_DIR / "per_class.tex").write_text(per_class_latex(pc))
    pc.rename_axis("class").round(5).to_csv(TABLE_DIR / "per_class.csv")

    text = comparison_stats(oof["race"])
    (TABLE_DIR / "comparison_stats.txt").write_text(text)
    print("\n" + text)

    with pd.option_context("display.width", 200):
        print("\n", t.drop(columns=["public_file"]).round(4).to_string())
        print("\nper class (3-way blend, race CV):\n", pc.round(3).to_string())
    for f in ("model_comparison.tex", "model_comparison.csv", "per_class.tex", "per_class.csv", "comparison_stats.txt"):
        print(f"wrote {(TABLE_DIR / f).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
