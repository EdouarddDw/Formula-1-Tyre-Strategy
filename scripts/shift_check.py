"""Train/test shift diagnostics (read-only): which differences could explain the CV -> Kaggle gap?

    uv run python scripts/shift_check.py

Compares TEST (each test car's last visible lap, exactly the rows predict.py predicts on) with
TRAIN-CUT (simulated official cuts of the training races, same seed / cut draws as evaluate.py,
one row per car per cut). Prints to the terminal and writes the same output to
results/shift_check.txt. Nothing else is written.

Sections: 1. circuits (unseen circuits, circuit-CV folds)  2. wet conditions  3. general shift
4. adversarial validation (smooth and tree designs)  5. summary.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, ID_COL, RESULTS_DIR, SEED, TARGET
from src.data import load_data
from src.features import build_features
from src.metrics import clip_and_normalise
from src.models import build
from src.models.common import (
    build_smooth_design,
    build_smooth_preprocessor,
    build_tree_design,
    build_tree_preprocessor,
)
from src.target import add_next_compound
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, N_FOLDS, cut_time, get_folds, last_visible_laps

from predict import last_test_laps  # noqa: E402  (same rows as the submission)

OUT_TXT = RESULTS_DIR / "shift_check.txt"
WET = {"INTERMEDIATE", "WET"}
ID_LIKE = ["race_id", "driver_code", "lap_id", "year", "round", "date", "circuit_id", "team",
           "year_cat", "circuit"]  # fmt: skip  (never model features for the adversary)
CAT_NO_IDS = ("compound", "cell")  # smooth/tree designs without circuit_id / year_cat / team


class Tee:
    """Write to the terminal and to a buffer that is saved at the end."""

    def __init__(self, stream):
        self.stream, self.lines = stream, []

    def write(self, s):
        self.stream.write(s)
        self.lines.append(s)

    def flush(self):
        self.stream.flush()


def header(title):
    """Print a section title."""
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def per_row_ll(y, p):
    """Log loss of each row (p columns in CLASSES order)."""
    idx = pd.Index(CLASSES).get_indexer(y)
    return -np.log(p[np.arange(len(y)), idx])


def pct(x):
    """Format a share as a percentage."""
    return f"{100 * x:5.1f}%"


# ------------------------------------------------------------------------------------- data
def train_cut_rows(train_feat):
    """Every car running at each simulated cut (NA targets kept, flagged by known_target),
    plus the visible laps per (race, cut) for race-level wet flags.

    Draws u exactly like get_folds: one rng(SEED), races sorted, n_cuts draws per race.
    """
    rng = np.random.default_rng(SEED)
    rows, wet = [], []
    for race_id, g in train_feat.groupby("race_id", sort=True):
        for cut_id, u in enumerate(rng.uniform(CUT_FRAC_MIN, CUT_FRAC_MAX, size=DEFAULT_N_CUTS)):
            r = last_visible_laps(g, u, DEFAULT_MODE).assign(cut_id=cut_id)
            rows.append(r)
            vis = g[g["race_time_s"] <= cut_time(g, u, DEFAULT_MODE)]
            wet.append({**race_wet_flags(vis), "race_id": race_id, "cut_id": cut_id})
    tc = pd.concat(rows, ignore_index=True)
    tc["known_target"] = tc[TARGET].notna()
    return tc, pd.DataFrame(wet)


def race_wet_flags(vis):
    """Race-level wet signals from the laps visible at the cut."""
    rain = bool(vis["rainfall"].fillna(False).any())
    tyre = bool(vis["compound"].isin(WET).any())
    return {"any_rainfall": rain, "any_wet_tyre": tyre, "any_wet": rain or tyre}


# ---------------------------------------------------------------------------------- section 1
def section_circuits(train, test_rows, train_feat):
    """Unseen test circuits and the logreg circuit-CV breakdown; returns (eval rows, unseen share)."""
    header("1. CIRCUITS")
    tr_c = set(train["circuit_id"])
    n = len(test_rows)
    unseen = test_rows[~test_rows["circuit_id"].isin(tr_c)]
    print(f"Test cars: {n} in {test_rows['race_id'].nunique()} races, "
          f"{test_rows['circuit_id'].nunique()} circuits; train: {len(tr_c)} circuits")
    if len(unseen):
        t = unseen.groupby("circuit_id").agg(races=("race_id", "nunique"), cars=("race_id", "size"))
        print("\nTest circuits never seen in training:")
        print(t.to_string())
    print(f"\nShare of test cars on unseen circuits: {len(unseen)}/{n} = {pct(len(unseen) / n)}")
    only_train = sorted(tr_c - set(test_rows["circuit_id"]))
    print(f"Train circuits absent from test: {only_train}")

    # Races per circuit, train vs test
    rc = pd.DataFrame({
        "train_races": train.groupby("circuit_id")["race_id"].nunique(),
        "test_races": test_rows.groupby("circuit_id")["race_id"].nunique(),
    }).fillna(0).astype(int)
    print("\nRaces per circuit (train | test):")
    print(rc.sort_values(["test_races", "train_races"], ascending=False).T.to_string())

    # Circuit CV: logreg per fold (same folds as evaluate.py --cv circuit)
    print("\nCircuit CV (evaluate.py --cv circuit), logreg default params:")
    fold_info, all_ev = [], []
    for k, (tr_df, ev_df) in enumerate(get_folds(train_feat, N_FOLDS, SEED, DEFAULT_MODE,
                                                 DEFAULT_N_CUTS, "circuit")):
        p = clip_and_normalise(build("logreg").fit(tr_df, tr_df[TARGET]).predict_proba(ev_df))
        ev = ev_df.assign(fold=k, ll=per_row_ll(ev_df[TARGET].to_numpy(dtype=object), p))
        all_ev.append(ev)
        fold_info.append((k, ev["ll"].mean()))
        circ = ", ".join(sorted(ev_df["circuit_id"].unique()))
        print(f"  fold {k}: log loss {ev['ll'].mean():.4f}  n={len(ev):5d}  "
              f"{ev_df['race_id'].nunique():2d} races  [{circ}]")
    ev = pd.concat(all_ev, ignore_index=True)
    print(f"  mean over folds {np.mean([f[1] for f in fold_info]):.4f}, pooled {ev['ll'].mean():.4f}")

    worst = max(fold_info, key=lambda f: f[1])[0]
    w = ev[ev["fold"] == worst]
    print(f"\nWorst fold {worst} ({w['ll'].mean():.4f}) per circuit "
          f"(cars = eval rows / {DEFAULT_N_CUTS} cuts):")
    t = w.groupby("circuit_id").agg(
        log_loss=("ll", "mean"), rows=("ll", "size"), races=("race_id", "nunique"),
        wet_share=(TARGET, lambda s: (s == "WET_OR_INTER").mean()),
    )
    t["cars"] = (t["rows"] / DEFAULT_N_CUTS).round(1)
    print(t.sort_values("log_loss", ascending=False).round(3).to_string())
    print(f"\nWorst fold {worst} per true class:")
    t = w.groupby(TARGET).agg(rows=("ll", "size"), mean_log_loss=("ll", "mean"))
    t["share_of_loss"] = (t["rows"] * t["mean_log_loss"]) / w["ll"].sum()
    print(t.reindex(CLASSES).round(3).to_string())
    print("\nAll circuit-CV folds per true class (reference):")
    t = ev.groupby(TARGET).agg(rows=("ll", "size"), mean_log_loss=("ll", "mean"))
    print(t.reindex(CLASSES).round(3).to_string())

    # Per-circuit loss over all circuit-CV folds (top 10 worst)
    t = ev.groupby("circuit_id").agg(log_loss=("ll", "mean"), rows=("ll", "size"))
    print("\nWorst 10 circuits over all circuit-CV folds:")
    print(t.sort_values("log_loss", ascending=False).head(10).round(3).to_string())
    return ev, len(unseen) / n


# ---------------------------------------------------------------------------------- section 2
def section_wet(test_rows, test_feat, tc, tc_wet):
    """Rain and wet-tyre shares, test vs simulated cuts; returns (test race flags, share table)."""
    header("2. WET CONDITIONS")
    rows = {}
    for name, d in [("TEST", test_rows), ("TRAIN-CUT", tc)]:
        rows[name] = {
            "rainfall (row)": d["rainfall"].fillna(False).astype(bool).mean(),
            "rainfall_Lplus14 (row)": d["rainfall_Lplus14"].fillna(False).astype(bool).mean(),
            "compound INTER/WET (row)": d["compound"].isin(WET).mean(),
            "safety_car_Lplus14 (row)": d["safety_car_Lplus14"].fillna(False).astype(bool).mean(),
            "red_flag_Lplus14 (row)": d["red_flag_Lplus14"].fillna(False).astype(bool).mean(),
            "rainfall_Lplus14 missing": d["rainfall_Lplus14"].isna().mean(),
        }
    test_wet = pd.DataFrame({r: race_wet_flags(g) for r, g in test_feat.groupby("race_id")}).T
    for col, label in [("any_rainfall", "RACES with rainfall by cut"),
                       ("any_wet_tyre", "RACES with inter/wet tyre by cut"),
                       ("any_wet", "RACES with any wet signal by cut")]:
        rows["TEST"][label] = test_wet[col].astype(bool).mean()
        rows["TRAIN-CUT"][label] = tc_wet[col].astype(bool).mean()  # per (race, cut)
    t = pd.DataFrame(rows)
    print("(TRAIN-CUT race shares are averaged over the 5 cuts per race)")
    print(t.map(pct).to_string())
    print(f"\nTest races with any wet signal: {int(test_wet['any_wet'].sum())} / {len(test_wet)}; "
          f"train races (any cut): {int(tc_wet.groupby('race_id')['any_wet'].any().sum())} / "
          f"{tc_wet['race_id'].nunique()}")

    known = tc[tc["known_target"]].merge(tc_wet, on=["race_id", "cut_id"])
    print(f"\nTRAIN-CUT target shares (known-target rows, n={len(known)}), by race wet flag at the cut:")
    t = pd.crosstab(known["any_wet"].astype(bool).map({True: "wet race", False: "dry race"}),
                    known[TARGET], normalize="index").reindex(columns=CLASSES)
    t.loc["all"] = known[TARGET].value_counts(normalize=True).reindex(CLASSES)
    print(t.map(pct).to_string())
    t = pd.crosstab(known["compound"].isin(WET).map({True: "on INTER/WET", False: "on dry"}),
                    known[TARGET], normalize="index").reindex(columns=CLASSES)
    print("\nby the car's current compound:")
    print(t.map(pct).to_string())
    t = pd.crosstab(known["rainfall_Lplus14"].fillna(False).astype(bool)
                    .map({True: "rainfall_L+14", False: "no rain L+14"}),
                    known[TARGET], normalize="index").reindex(columns=CLASSES)
    print("\nby rainfall_Lplus14:")
    print(t.map(pct).to_string())
    return test_wet, rows


# ---------------------------------------------------------------------------------- section 3
def section_general(test_rows, tc):
    """Distribution shift of race progress, tyre life, position, year, stint and compound."""
    header("3. GENERAL SHIFT")
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    for col in ["race_progress", "lap_number", "laps_remaining", "eff_tyre_life", "position"]:
        if col not in test_rows:
            continue
        t = pd.DataFrame({"TEST": test_rows[col].astype(float).quantile(qs),
                          "TRAIN-CUT": tc[col].astype(float).quantile(qs)}).T
        ks = ks_2samp(test_rows[col].astype(float).dropna(), tc[col].astype(float).dropna())
        print(f"\n{col} quantiles  (KS D = {ks.statistic:.3f}, p = {ks.pvalue:.2g})")
        print(t.round(3).to_string())

    for col in ["year", "stint", "compound"]:
        t = pd.DataFrame({
            "TEST": test_rows[col].astype(str).value_counts(normalize=True),
            "TRAIN-CUT": tc[col].astype(str).value_counts(normalize=True),
        }).fillna(0).sort_index()
        print(f"\n{col} shares")
        print(t.map(pct).T.to_string())


# ---------------------------------------------------------------------------------- section 4
def design(name, X):
    """(design matrix, unfitted preprocessor) of the "smooth" or "tree" features without identifiers."""
    if name == "smooth":
        D = build_smooth_design(X, cat_cols=CAT_NO_IDS)
        cols = [c for c in D.columns if c not in ID_LIKE]
        return D[cols], build_smooth_preprocessor(cols, cat_cols=CAT_NO_IDS)
    D = build_tree_design(X, cat_cols=CAT_NO_IDS)
    cols = [c for c in D.columns if c not in ID_LIKE]
    return D[cols], build_tree_preprocessor(cols, cat_cols=CAT_NO_IDS)


def adversarial(test_rows, tc):
    """Classifiers separating test rows from simulated cuts; AUC near 0.5 means little shift."""
    header("4. ADVERSARIAL VALIDATION (TRAIN-CUT = 0, TEST = 1)")
    X = pd.concat([tc.drop(columns=[TARGET, "known_target"]), test_rows], ignore_index=True)
    y = np.r_[np.zeros(len(tc)), np.ones(len(test_rows))]
    # Each train car appears once per cut: weight 1/n_cuts so both sets count cars equally.
    w = np.r_[np.full(len(tc), 1 / DEFAULT_N_CUTS), np.ones(len(test_rows))]
    groups = X["race_id"].to_numpy()
    print(f"rows: TRAIN-CUT {len(tc)} (weight 1/{DEFAULT_N_CUTS}), TEST {len(test_rows)}; "
          f"GroupKFold({N_FOLDS}) on race_id; identifiers excluded: {ID_LIKE}")

    results, imps = {}, {}
    for dname in ["smooth", "tree"]:
        D, ct = design(dname, X)
        for mname in ["logistic", "xgb"]:
            if mname == "logistic":
                pre = ct if dname == "smooth" else build_smooth_preprocessor(
                    list(D.columns), cat_cols=CAT_NO_IDS, n_knots=0)
                make = lambda: make_pipeline(pre, LogisticRegression(C=0.1, max_iter=3000))
                fit_kw = "logisticregression__sample_weight"
            else:
                pre = build_tree_preprocessor(list(D.columns), cat_cols=CAT_NO_IDS)
                make = lambda: make_pipeline(pre, XGBClassifier(
                    n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=0))
                fit_kw = "xgbclassifier__sample_weight"
            oof = np.zeros(len(y))
            for tr_i, va_i in GroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(D, y, groups):
                m = make().fit(D.iloc[tr_i], y[tr_i], **{fit_kw: w[tr_i]})
                oof[va_i] = m.predict_proba(D.iloc[va_i])[:, 1]
            auc = roc_auc_score(y, oof, sample_weight=w)
            results[(dname, mname)] = auc

            m = make().fit(D, y, **{fit_kw: w})
            names = m[0].get_feature_names_out()
            if mname == "logistic":
                imp = pd.Series(m[-1].coef_[0], index=names)
                top = imp.reindex(imp.abs().sort_values(ascending=False).index).head(15)
                label = "standardised coefficient (+ = more test-like)"
            else:
                g = m[-1].get_booster().get_score(importance_type="gain")
                imp = pd.Series({names[int(k[1:])]: v for k, v in g.items()})
                top = imp.sort_values(ascending=False).head(15)
                label = "gain"
            imps[(dname, mname)] = top
            print(f"\n[{dname} design, {mname}] AUC = {auc:.3f}   ({D.shape[1]} columns) "
                  f"top 15 by {label}:")
            print(top.round(3).to_string())

    # Univariate shift on the raw tree-design numerics (complements the model view)
    D, _ = design("tree", X)
    num = D.select_dtypes("number")
    ks = {}
    for c in num.columns:
        a, b = num[c][y == 1].dropna(), num[c][y == 0].dropna()
        if len(a) > 10 and len(b) > 10 and (a.nunique() > 1 or b.nunique() > 1):
            ks[c] = (ks_2samp(a, b).statistic, a.mean(), b.mean())
    ks = pd.DataFrame(ks, index=["KS_D", "mean_TEST", "mean_TRAIN-CUT"]).T
    ks = ks.sort_values("KS_D", ascending=False)
    print("\nUnivariate shift, top 15 numeric tree-design features by KS statistic:")
    print(ks.head(15).round(3).to_string())
    return results, imps, ks


# ---------------------------------------------------------------------------------- main
def main():
    """Run all sections and save the printed output to results/shift_check.txt."""
    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        train, test, sample = load_data()
        train_feat = build_features(train)  # same as evaluate.py: features on the full race
        test_feat = build_features(test)  # same as predict.py
        test_rows = last_test_laps(test_feat, sample[ID_COL]).reset_index()
        tc, tc_wet = train_cut_rows(add_next_compound(train_feat, name=TARGET))
        print(f"TEST rows: {len(test_rows)} (sample_submission cars at their last visible lap)")
        print(f"TRAIN-CUT rows: {len(tc)} = {tc['race_id'].nunique()} races x {DEFAULT_N_CUTS} "
              f"cuts, all cars running at the cut; {tc['known_target'].sum()} with a known target "
              f"(the evaluate.py eval rows; NA = retired after the cut, like unscored test cars)")

        ev, unseen_share = section_circuits(train, test_rows, train_feat)
        test_wet, wet_rows = section_wet(test_rows, test_feat, tc, tc_wet)
        section_general(test_rows, tc)
        aucs, imps, ks = adversarial(test_rows, tc)

        header("5. SUMMARY")
        for (d, m), a in aucs.items():
            print(f"AUC {d:6} design, {m:8}: {a:.3f}")
        print("\n5 most shifted features (KS on tree-design numerics): "
              + ", ".join(f"{c} (D={r.KS_D:.2f})" for c, r in ks.head(5).iterrows()))
        top_gain = imps[("tree", "xgb")].head(5).index.tolist()
        print(f"Top 5 adversarial XGB gain (tree design): {top_gain}")
        wt, wc = wet_rows["TEST"], wet_rows["TRAIN-CUT"]
        k = "RACES with any wet signal by cut"
        print(f"\nWetter test? races with a wet signal by the cut: TEST {pct(wt[k])} vs "
              f"TRAIN-CUT {pct(wc[k])}; rows on INTER/WET: TEST "
              f"{pct(wt['compound INTER/WET (row)'])} vs {pct(wc['compound INTER/WET (row)'])}; "
              f"rainfall_Lplus14: {pct(wt['rainfall_Lplus14 (row)'])} vs "
              f"{pct(wc['rainfall_Lplus14 (row)'])}")
        ll_circ = ev["ll"].mean()
        print(f"\nUnseen circuits: {pct(unseen_share)} of test cars. logreg pooled circuit-CV "
              f"log loss {ll_circ:.4f} (all circuits unseen) vs race-CV 0.9437 (results.csv), "
              f"penalty ~{ll_circ - 0.9437:+.3f} per unseen-circuit row.\n"
              f"Plausible contribution to the Kaggle gap ~ share x penalty = "
              f"{unseen_share * (ll_circ - 0.9437):+.3f} (vs an observed gap of ~+0.2 for the "
              f"current models, ~+0.16 for logreg).")
    finally:
        sys.stdout = tee.stream
        OUT_TXT.write_text("".join(tee.lines))
        print(f"\nwrote {OUT_TXT.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
