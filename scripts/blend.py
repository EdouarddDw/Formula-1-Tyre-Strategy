"""Blend submission files: weighted arithmetic average of their probabilities.

    uv run python scripts/blend.py --files A.csv B.csv [C.csv ...] --weights 0.7 0.3 [...] \
        [--temperature 1.0] --out submissions/<name>.csv

Weights are normalised to sum to 1. With --temperature T, p = p ** (1 / T) is applied to the
blend and renormalised (T > 1 flattens, T < 1 sharpens). Choose weights with blend_check.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predict import to_submission  # noqa: E402
from src.config import CLASSES, ID_COL  # noqa: E402
from src.data import load_sample_submission  # noqa: E402
from src.metrics import clip_and_normalise  # noqa: E402


def read_probs(path: Path, ids: list[str]) -> np.ndarray:
    """Probabilities of one submission file; exits naming the file if it is not usable."""
    if not path.is_file():
        sys.exit(f"error: {path}: file not found")
    df = pd.read_csv(path)
    expected = [ID_COL] + CLASSES
    if list(df.columns) != expected:
        sys.exit(f"error: {path}: columns {list(df.columns)}, expected {expected}")
    got = df[ID_COL].tolist()
    if got != ids:
        if sorted(map(str, got)) == sorted(ids):
            sys.exit(f"error: {path}: same ids as sample_submission but in a different order")
        sys.exit(f"error: {path}: ids differ from sample_submission ({len(got)} rows, expected {len(ids)}; "
                 f"{len(set(ids) - set(got))} missing, {len(set(got) - set(ids))} unknown)")
    try:
        p = df[CLASSES].to_numpy(dtype=float)
    except ValueError as e:
        sys.exit(f"error: {path}: non-numeric probabilities ({e})")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):
        sys.exit(f"error: {path}: rows are not valid probabilities (finite, >= 0, summing to 1)")
    return p


def blend(probs: list[np.ndarray], weights, temperature: float = 1.0) -> np.ndarray:
    """Weighted arithmetic average (weights summing to 1), optional temperature, then clipped."""
    p = sum(wi * pi for wi, pi in zip(weights, probs))
    if temperature != 1.0:
        p = p ** (1.0 / temperature)
        p = p / p.sum(axis=1, keepdims=True)
    return clip_and_normalise(p)


def main():
    """Command line: read the submission files, blend them and write the result."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", type=Path, nargs="+", required=True)
    ap.add_argument("--weights", type=float, nargs="+", required=True, help="one per file, normalised to sum to 1")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    w = np.array(args.weights)
    if len(w) != len(args.files):
        ap.error(f"{len(args.files)} files but {len(w)} weights")
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        ap.error("weights must be finite, >= 0 and not all zero")
    if not (np.isfinite(args.temperature) and args.temperature > 0):
        ap.error("--temperature must be > 0")
    if args.out.resolve() in [f.resolve() for f in args.files]:
        ap.error("--out would overwrite one of the input files")
    w = w / w.sum()

    sample = load_sample_submission()
    # Checking every file against sample_submission also makes them identical to each other.
    ids = sample[ID_COL].tolist()
    sub = to_submission(blend([read_probs(f, ids) for f in args.files], w, args.temperature), sample)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)

    print("blend (arithmetic average of probabilities):")
    for wi, f in zip(w, args.files):
        print(f"  {wi:.4f}  {f}")
    print(f"temperature: {args.temperature:g}")
    print(f"wrote {args.out}  ({len(sub)} rows)")
    print("mean predicted probabilities:", sub[CLASSES].mean().round(4).to_dict())


if __name__ == "__main__":
    main()
