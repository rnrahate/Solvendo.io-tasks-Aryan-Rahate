"""Offline inference script for Problem A entity reconciliation."""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import csv
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from features import build_features, compute_tok_idf, generate_candidates, preprocess


def _resolve_input_path(path: Path) -> Path:
    if path.exists():
        return path
    fallback = Path(__file__).resolve().parent / path.name
    if path.parent == Path(".") and fallback.exists():
        return fallback
    return path


def reconcile(
    register_a_path: Path,
    register_b_path: Path,
    output_path: Path,
    model_path: Path,
) -> int:
    """Run blocking, feature computation, and HGBC scoring to emit matches.csv."""
    t0 = time.perf_counter()
    register_a_path = _resolve_input_path(register_a_path)
    register_b_path = _resolve_input_path(register_b_path)
    artifact = joblib.load(model_path)
    model = artifact["model"]
    threshold = float(artifact["threshold"])

    df_a = pd.read_csv(register_a_path, dtype=str).fillna("")
    df_b = pd.read_csv(register_b_path, dtype=str).fillna("")

    pa = preprocess(df_a)
    pb = preprocess(df_b)
    tok_idf = compute_tok_idf(pa, pb)
    ca, cb = generate_candidates(pa, pb)
    X = build_features(ca, cb, pa, pb, tok_idf)

    probs = model.predict_proba(X)[:, 1] if len(X) else np.empty(0, dtype=np.float32)
    hit_indices = np.flatnonzero(probs >= threshold)

    id_a, id_b = pa["id"], pb["id"]
    matched_pairs = [
        (id_a[int(ca[idx])], id_b[int(cb[idx])]) for idx in hit_indices
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows(matched_pairs)

    elapsed = time.perf_counter() - t0
    print(
        f"Reconciled {pa['n']:,} x {pb['n']:,} records "
        f"({len(ca):,} candidates) -> {len(matched_pairs):,} matches in {elapsed:.2f}s"
    )
    return len(matched_pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline entity reconciliation.")
    parser.add_argument("register_a", type=Path, help="Path to register_a.csv")
    parser.add_argument("register_b", type=Path, help="Path to register_b.csv")
    parser.add_argument("output", type=Path, help="Path to output matches.csv")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "model.joblib",
        help="Path to trained model.joblib",
    )
    args = parser.parse_args()
    reconcile(args.register_a, args.register_b, args.output, args.model)


if __name__ == "__main__":
    main()
