"""Out-of-fold log loss per weather regime, for each CV scheme (read-only, no results.csv row).

    uv run python scripts/regime_breakdown.py [--model robust] [--params '{"lam": 0.1}']
        [--cv race circuit chrono] [--out results/robust_regimes.txt]

Same folds and eval rows as evaluate.py (get_folds, SEED, default mode and n_cuts). The regime
is src.models.robust.weather_regime of each eval row; any registered model can be broken down.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import CLASSES, N_FOLDS, SEED, TARGET
from src.data import load_train
from src.features import build_features
from src.metrics import clip_and_normalise
from src.models import build
from src.models.robust import REGIMES, weather_regime
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, SCHEMES, get_folds


def oof_rows(feat, model, params, scheme):
    """One row per out-of-fold eval row: fold, weather regime, true class, log loss, P(WET_OR_INTER)."""
    out = []
    for k, (tr_df, ev_df) in enumerate(get_folds(feat, N_FOLDS, SEED, DEFAULT_MODE, DEFAULT_N_CUTS, scheme)):
        p = clip_and_normalise(build(model, **params).fit(tr_df, tr_df[TARGET]).predict_proba(ev_df))
        y = pd.Index(CLASSES).get_indexer(ev_df[TARGET].to_numpy(dtype=object))
        out.append(pd.DataFrame({
            "fold": k, "regime": weather_regime(ev_df), "y": ev_df[TARGET].to_numpy(),
            "ll": -np.log(p[np.arange(len(y)), y]), "p_wet": p[:, CLASSES.index("WET_OR_INTER")],
        }))
    return pd.concat(out, ignore_index=True)


def main():
    """Command line: print (and optionally save) the loss per regime for each CV scheme."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="robust")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--cv", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    ap.add_argument("--out", default=None, help="also write the output to this file")
    args = ap.parse_args()
    params = json.loads(args.params)

    feat = build_features(load_train())
    lines = [f"{args.model} {params}: out-of-fold log loss by weather regime"]
    summary = {}
    for scheme in args.cv:
        d = oof_rows(feat, args.model, params, scheme)
        fold_mean = d.groupby("fold")["ll"].mean().mean()
        t = d.groupby("regime").agg(
            rows=("ll", "size"), mean_log_loss=("ll", "mean"),
            wet_target=("y", lambda s: (s == "WET_OR_INTER").mean()), mean_p_wet=("p_wet", "mean"),
        ).reindex(REGIMES).dropna(how="all")
        t["share_of_loss"] = t["rows"] * t["mean_log_loss"] / d["ll"].sum()
        t.loc["ALL"] = [len(d), d["ll"].mean(), (d["y"] == "WET_OR_INTER").mean(), d["p_wet"].mean(), 1.0]
        t["rows"] = t["rows"].astype(int)
        lines += [f"\n[cv={scheme}] fold-mean log loss {fold_mean:.4f} (pooled {d['ll'].mean():.4f})",
                  t.round(3).to_string()]
        summary[scheme] = t["mean_log_loss"]
        print("\n".join(lines[-2:]), flush=True)
    lines += ["\nmean log loss per regime x scheme", pd.DataFrame(summary).round(3).to_string()]
    print(lines[-1])
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
