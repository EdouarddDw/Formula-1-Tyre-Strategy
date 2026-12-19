"""Offline blend check: choose blend weights on out-of-fold (OOF) probabilities.

Any number of models, weight grid in steps of 0.1, sorted by circuit CV:

    uv run python scripts/blend_check.py --models logreg xgboost \
        --params '{"feature_set": "base", "design": "old", "out_lo": null, "out_hi": null, "calib_rows": "all", "C": 0.03}' '{"max_depth": 3}' \
        --cv race circuit

Add --min-first 0.5 to keep only blends where the first model has weight >= 0.5. The best 2-way
and 3-way blends (exactly that many models with non-zero weight) are listed first.

Add --fit-temp '[0.7, 0.3]' (one weight list per blend) to fit, instead of the grid, a single
temperature p ** (1 / T) on each blend's OOF probabilities. The leave-one-fold-out gain (T fitted
on the other folds) shows whether the in-sample gain is real.

Two models at given weights on A, with per-fold losses:

    uv run python scripts/blend_check.py --cv circuit --a logreg '{...}' --b xgboost '{}' --weights 0.5 0.7

Add --test-laps to train on the labelled pre-cut laps of each fold's eval races as well (as in
evaluate.py; weight set by each model's extra_weight param), and --regimes '[0.5, 0.3, 0.2]' to
print, instead of the grid, the per-fold and per-weather-regime log loss of the given blends.

Uses get_folds with config.SEED (same folds and simulated cuts as evaluate.py). Scores are
fold-mean log losses of the arithmetic average of probabilities. OOF probabilities are cached
in results/oof/<model>_<hash>.npy; the hash covers model, params, CV settings, the training
data, uv.lock and all of src/, so any change there refits. Never writes to results.csv.
"""

import argparse
import hashlib
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CLASSES, N_FOLDS, RESULTS_DIR, ROOT, SEED, TARGET  # noqa: E402
from src.data import get_data_dir, load_train  # noqa: E402
from src.features import build_features  # noqa: E402
from src.metrics import clip_and_normalise, log_loss  # noqa: E402
from src.models import MODELS, build  # noqa: E402
from src.models.robust import REGIMES, weather_regime  # noqa: E402
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, SCHEMES, add_test_laps, get_folds  # noqa: E402

OOF_DIR = RESULTS_DIR / "oof"
GRID_STEPS = 10  # weights in steps of 1 / GRID_STEPS
TOLERANCE = 0.005  # combinations this close to the best are marked


def inputs_fingerprint() -> str:
    """Hash of everything besides the CLI settings that determines OOF predictions."""
    h = hashlib.sha256()
    for path in [get_data_dir() / "train_laps.parquet", ROOT / "uv.lock", *sorted((ROOT / "src").rglob("*.py"))]:
        h.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def oof_path(model: str, params: dict, cv: str, folds: int, n_cuts: int, fingerprint: str,
             test_laps: bool = False) -> Path:
    """Cache file of one model's OOF probabilities; its name hashes everything they depend on."""
    key = [model, params, cv, folds, n_cuts, SEED, DEFAULT_MODE, fingerprint] + ["test_laps"] * test_laps
    key = json.dumps(key, sort_keys=True)
    return OOF_DIR / f"{model}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.npy"


def save_oof(path: Path, p: np.ndarray) -> None:
    """Write then rename: an interrupted run leaves no partial cache."""
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npy")
    np.save(tmp, p)
    os.replace(tmp, path)


def get_oof(feats, specs: list[tuple[str, dict]], cv: str, folds: int, n_cuts: int, fingerprint: str,
            test_laps: bool = False):
    """Return (y per fold, [probabilities per fold] per model), fitting only uncached models."""
    paths = [oof_path(m, p, cv, folds, n_cuts, fingerprint, test_laps) for m, p in specs]
    todo = {path: spec for path, spec in zip(paths, specs) if not path.exists()}
    for path, (model, params) in zip(paths, specs):
        print(f"[cv={cv}] {model} {json.dumps(params)}: {'fitting' if path in todo else 'cached'} ({path.name})",
              flush=True)

    ys, fitted = [], {path: [] for path in todo}
    splits = get_folds(feats, folds, SEED, DEFAULT_MODE, n_cuts, cv)
    if test_laps and todo:
        splits = add_test_laps(splits, load_train())
    for tr, ev in splits:
        ys.append(ev[TARGET].to_numpy(dtype=object))
        for path, (model, params) in todo.items():
            fitted[path].append(clip_and_normalise(build(model, **params).fit(tr, tr[TARGET]).predict_proba(ev)))

    for path, ps in fitted.items():
        save_oof(path, np.vstack(ps))

    bounds = np.cumsum([len(y) for y in ys])
    probs = []
    for path in paths:
        p = np.load(path)
        assert p.shape == (bounds[-1], len(CLASSES)), f"{path}: shape {p.shape} does not match the eval rows"
        probs.append(np.split(p, bounds[:-1]))
    return ys, probs


def fold_losses(ys, probs, weights) -> list[float]:
    """Log loss per fold of the weighted average of the models' probabilities."""
    return [log_loss(y, sum(w * p[k] for w, p in zip(weights, probs))) for k, y in enumerate(ys)]


def temper(p: np.ndarray, T: float) -> np.ndarray:
    """p ** (1 / T), renormalised (same transform as scripts/blend.py --temperature)."""
    p = p ** (1.0 / T)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(ys, ps) -> float:
    """T minimising the fold-mean log loss (the CV score) of one blend."""
    def cv(log_t: float) -> float:
        return float(np.mean([log_loss(y, temper(p, np.exp(log_t))) for y, p in zip(ys, ps)]))

    return float(np.exp(minimize_scalar(cv, bounds=(-1, 1), method="bounded", options={"xatol": 1e-5}).x))


def run_regimes(feats, specs, blends, schemes, folds, n_cuts, fingerprint, test_laps=False):
    """Per-fold and per-weather-regime (pooled eval rows) log loss of each blend."""
    for cv in schemes:
        ys, probs = get_oof(feats, specs, cv, folds, n_cuts, fingerprint, test_laps)
        ev = pd.concat([ev for _, ev in get_folds(feats, folds, SEED, DEFAULT_MODE, n_cuts, cv)])
        y = np.concatenate(ys)
        assert (ev[TARGET].to_numpy(dtype=object) == y).all()
        regime = weather_regime(ev)
        for weights in blends:
            lls = fold_losses(ys, probs, weights)
            print(f"\n[cv={cv}] weights {weights}, test laps {test_laps}: {np.mean(lls):.4f}  "
                  f"per fold {[round(v, 4) for v in lls]}")
            p = sum(w * np.vstack(ps) for w, ps in zip(weights, probs))
            for r in REGIMES:
                m = regime == r
                if m.any():
                    print(f"  {r:12} n = {m.sum():5}  log loss {log_loss(y[m], p[m]):.4f}")


def run_temp(feats, specs, blends, schemes, folds, n_cuts, fingerprint, test_laps=False):
    """Fit one temperature per blend and scheme; print T, gain and leave-one-fold-out gain."""
    for cv in schemes:
        ys, probs = get_oof(feats, specs, cv, folds, n_cuts, fingerprint, test_laps)
        for weights in blends:
            ps = [sum(w * p[k] for w, p in zip(weights, probs)) for k in range(len(ys))]
            T = fit_temperature(ys, ps)
            base = [log_loss(y, p) for y, p in zip(ys, ps)]
            new = [log_loss(y, temper(p, T)) for y, p in zip(ys, ps)]
            print(f"[cv={cv}] weights {weights}: {np.mean(base):.5f} -> {np.mean(new):.5f} "
                  f"(gain {np.mean(base) - np.mean(new):.5f}) at T = {T:.4f}")
            if len(ys) > 1:
                ts = [fit_temperature(ys[:k] + ys[k + 1:], ps[:k] + ps[k + 1:]) for k in range(len(ys))]
                lofo = [log_loss(y, temper(p, t)) for y, p, t in zip(ys, ps, ts)]
                print(f"    leave-one-fold-out gain {np.mean(base) - np.mean(lofo):.5f}, "
                      f"T per fold {[round(t, 3) for t in ts]}")


def weight_grid(n_models: int, steps: int = GRID_STEPS) -> list[tuple[float, ...]]:
    """All weight vectors in multiples of 1 / steps that sum to 1 (stars and bars)."""
    grid = []
    for bars in combinations(range(steps + n_models - 1), n_models - 1):
        edges = (-1, *bars, steps + n_models - 1)
        grid.append(tuple((b - a - 1) / steps for a, b in zip(edges, edges[1:])))
    return grid


def run_pair(feats, specs, weights, schemes, folds, n_cuts, fingerprint, test_laps=False):
    """Models A and B at given weights on A, with per-fold losses."""
    for cv in schemes:
        ys, probs = get_oof(feats, specs, cv, folds, n_cuts, fingerprint, test_laps)
        lls = {"A": fold_losses(ys, probs, (1, 0)), "B": fold_losses(ys, probs, (0, 1))}
        lls |= {w: fold_losses(ys, probs, (w, 1 - w)) for w in weights}
        for k in range(len(ys)):
            print(f"fold {k}: A {lls['A'][k]:.4f}  B {lls['B'][k]:.4f}  "
                  + "  ".join(f"w={w:g} {lls[w][k]:.4f}" for w in weights))
        (ma, pa), (mb, pb) = specs
        print(f"\n[cv={cv}] A = {ma} {json.dumps(pa)}\n           B = {mb} {json.dumps(pb)}")
        for key, v in lls.items():
            name = key if isinstance(key, str) else f"blend w_A={key:g}"
            std = np.std(v, ddof=1) if len(v) > 1 else float("nan")  # chrono: 1 split
            print(f"  {name:>14}: {np.mean(v):.4f} ± {std:.4f}")
        print()


def run_grid(feats, specs, schemes, folds, n_cuts, fingerprint, test_laps=False, min_first=0.0, top=10):
    """Score every weight combination under every scheme and print them, best first."""
    grid = [w for w in weight_grid(len(specs)) if w[0] >= min_first - 1e-9]
    alone = [tuple(float(j == i) for j in range(len(specs))) for i in range(len(specs))]
    scores = {}
    for cv in schemes:
        ys, probs = get_oof(feats, specs, cv, folds, n_cuts, fingerprint, test_laps)
        scores[cv] = {w: float(np.mean(fold_losses(ys, probs, w))) for w in dict.fromkeys(grid + alone)}

    sort_cv = "circuit" if "circuit" in schemes else schemes[0]
    ranked = sorted(grid, key=lambda w: scores[sort_cv][w])
    best = scores[sort_cv][ranked[0]]

    names = [f"m{i + 1}" for i in range(len(specs))]
    cols = "  ".join(f"{cv + ' CV':>10}" for cv in schemes)
    fmt = lambda w: "  ".join(f"{scores[cv][w]:10.4f}" for cv in schemes)  # noqa: E731

    print(f"\neach model alone\n      {cols}")
    for i, (name, (model, params)) in enumerate(zip(names, specs)):
        print(f"  {name}  {fmt(alone[i])}  {model} {json.dumps(params)}")

    for k in (2, 3):
        rows = [w for w in ranked if sum(x > 0 for x in w) == k][:top]
        if rows:
            print(f"\nbest {k}-way blends, sorted by {sort_cv} CV")
            print(f"      {cols}")
        for w in rows:
            print(f"      {fmt(w)}  " + " + ".join(f"{x:g} {n}" for x, n in zip(w, names) if x > 0))

    print(f"\nall weights, sorted by {sort_cv} CV  (** best, * within {TOLERANCE} of it)")
    print("  " + " ".join(f"{n:>4}" for n in names) + f" | {cols}")
    for w in ranked:
        mark = "**" if w == ranked[0] else "*" if scores[sort_cv][w] - best <= TOLERANCE else ""
        solo = f"  ({names[w.index(1.0)]} alone)" if 1.0 in w else ""
        print("  " + " ".join(f"{x:4.1f}" for x in w) + f" | {fmt(w)}  {mark:2}{solo}".rstrip())


def main():
    """Command line: parse the mode (grid, pair, temperature or regimes) and run it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", metavar="MODEL", help="models to blend over the weight grid")
    ap.add_argument("--params", nargs="+", metavar="JSON", help="one JSON dict per model (default: all {})")
    ap.add_argument("--a", nargs=2, metavar=("MODEL", "PARAMS"))
    ap.add_argument("--b", nargs=2, metavar=("MODEL", "PARAMS"))
    ap.add_argument("--weights", type=float, nargs="+", help="with --a/--b: weights on model A (default 0.5)")
    ap.add_argument("--cv", nargs="+", choices=SCHEMES,
                    help="default: race circuit with --models, race with --a/--b")
    ap.add_argument("--min-first", type=float, default=0.0,
                    help="with --models: minimum weight on the first model")
    ap.add_argument("--fit-temp", type=json.loads, nargs="+", metavar="WEIGHTS",
                    help="with --models: JSON weight lists; fit a temperature for each blend")
    ap.add_argument("--regimes", type=json.loads, nargs="+", metavar="WEIGHTS",
                    help="with --models: JSON weight lists; log loss per fold and weather regime")
    ap.add_argument("--test-laps", action="store_true",
                    help="also train on the labelled pre-cut laps of each fold's eval races")
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--n-cuts", type=int, default=DEFAULT_N_CUTS)
    args = ap.parse_args()

    pair = args.a is not None or args.b is not None
    if pair == (args.models is not None):
        ap.error("give either --models [--params] or --a and --b")
    if pair:
        if args.a is None or args.b is None or args.params:
            ap.error("--a and --b go together, without --params")
        names, raw = zip(args.a, args.b)
    else:
        if args.weights:
            ap.error("--weights only applies to --a/--b; --models scores the full weight grid")
        names, raw = args.models, args.params or ["{}"] * len(args.models)
        if len(raw) != len(names):
            ap.error(f"{len(names)} models but {len(raw)} --params")
        if any(len(w) != len(names) or abs(sum(w) - 1) > 1e-9 for w in (args.fit_temp or []) + (args.regimes or [])):
            ap.error("each --fit-temp / --regimes list needs one weight per model, summing to 1")
    for n in names:
        if n not in MODELS:
            ap.error(f"unknown model {n!r}; available: {sorted(MODELS)}")
    try:
        specs = [(n, json.loads(r)) for n, r in zip(names, raw)]
    except json.JSONDecodeError as e:
        ap.error(f"invalid JSON in model params: {e}")
    for m, p in specs:
        if args.test_laps and "extra_weight" not in build(m, **p).get_params():
            ap.error(f"--test-laps: {m} has no extra_weight param")
    schemes = list(dict.fromkeys(args.cv or (["race"] if pair else ["race", "circuit"])))

    feats = build_features(load_train())
    common = (schemes, args.folds, args.n_cuts, inputs_fingerprint(), args.test_laps)
    if pair:
        run_pair(feats, specs, args.weights or [0.5], *common)
    elif args.regimes:
        run_regimes(feats, specs, args.regimes, *common)
    elif args.fit_temp:
        run_temp(feats, specs, args.fit_temp, *common)
    else:
        run_grid(feats, specs, *common, min_first=args.min_first)


if __name__ == "__main__":
    main()
