"""Train and 5-fold Group-CV evaluate the entity reconciliation model."""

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
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    FEATURE_NAMES,
    build_features,
    compute_tok_idf,
    generate_candidates,
    preprocess,
)


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parent


def _best_threshold(
    y_true: np.ndarray, probs: np.ndarray, total_positives: int
) -> tuple[float, float, float, float]:
    best_f1 = -1.0
    best_tau = 0.5
    best_p = 0.0
    best_r = 0.0
    for tau in np.linspace(0.20, 0.80, 61):
        preds = probs >= tau
        tp = int(np.sum(preds & (y_true == 1)))
        fp = int(np.sum(preds & (y_true == 0)))
        if tp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / total_positives
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
            best_p = prec
            best_r = rec
    return best_tau, best_p, best_r, best_f1


def _resolve_input_path(path: Path, data_dir: Path) -> Path:
    if path.exists():
        return path
    if path.parent == Path(".") and (data_dir / path.name).exists():
        return data_dir / path.name
    return path


def main() -> None:
    data_dir = _default_data_dir()
    parser = argparse.ArgumentParser(description="Train Problem A reconciler model.")
    parser.add_argument("pos_a", nargs="?", type=Path, help="Optional positional register_a.csv")
    parser.add_argument("pos_b", nargs="?", type=Path, help="Optional positional register_b.csv")
    parser.add_argument("pos_sk", nargs="?", type=Path, help="Optional positional sample_key.csv")
    parser.add_argument("--register-a", type=Path, default=None)
    parser.add_argument("--register-b", type=Path, default=None)
    parser.add_argument("--sample-key", type=Path, default=None)
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path(__file__).resolve().parent / "model.joblib",
    )
    args = parser.parse_args()

    reg_a_path = _resolve_input_path(
        args.register_a or args.pos_a or (data_dir / "register_a.csv"), data_dir
    )
    reg_b_path = _resolve_input_path(
        args.register_b or args.pos_b or (data_dir / "register_b.csv"), data_dir
    )
    sample_key_path = _resolve_input_path(
        args.sample_key or args.pos_sk or (data_dir / "sample_key.csv"), data_dir
    )

    t0 = time.perf_counter()
    df_a = pd.read_csv(reg_a_path, dtype=str).fillna("")
    df_b = pd.read_csv(reg_b_path, dtype=str).fillna("")
    df_key = pd.read_csv(sample_key_path, dtype=str).fillna("")

    pa = preprocess(df_a)
    pb = preprocess(df_b)
    tok_idf = compute_tok_idf(pa, pb)
    ca_all, cb_all = generate_candidates(pa, pb)
    X_all = build_features(ca_all, cb_all, pa, pb, tok_idf)

    a_id2idx = {rid: i for i, rid in enumerate(pa["id"])}
    b_id2idx = {rid: i for i, rid in enumerate(pb["id"])}
    sk_a_idx = sorted({a_id2idx[rid] for rid in df_key["a_record_id"]})
    sk_a_set = set(sk_a_idx)
    true_pairs = {
        (a_id2idx[aid], b_id2idx[bid])
        for aid, bid in zip(df_key["a_record_id"], df_key["b_record_id"])
        if bid
    }
    total_positives = len(true_pairs)

    in_sample = np.array([int(ai) in sk_a_set for ai in ca_all], dtype=bool)
    X_tr = X_all[in_sample]
    ca_tr = ca_all[in_sample]
    cb_tr = cb_all[in_sample]
    y_tr = np.array(
        [(int(ai), int(bi)) in true_pairs for ai, bi in zip(ca_tr, cb_tr)],
        dtype=np.int32,
    )

    blocked_pos = int(y_tr.sum())
    print(
        f"Blocked {len(ca_all):,} full pairs ({len(X_tr):,} for {len(sk_a_idx):,} sample A records) "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    print(
        f"Blocking recall: {blocked_pos}/{total_positives} "
        f"({100.0 * blocked_pos / total_positives:.2f}%)"
    )

    # 5-fold Group CV over ALL 2,500 sample_key A-records (including those with 0 candidates)
    rng = np.random.RandomState(42)
    folds = np.array_split(np.array(sk_a_idx)[rng.permutation(len(sk_a_idx))], 5)

    # Baseline LogisticRegression
    oof_lr = np.zeros(len(y_tr), dtype=np.float64)
    for f_idx in range(5):
        va_set = set(int(x) for x in folds[f_idx])
        va_mask = np.array([int(x) in va_set for x in ca_tr])
        tr_mask = ~va_mask
        lr = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        )
        lr.fit(X_tr[tr_mask], y_tr[tr_mask])
        oof_lr[va_mask] = lr.predict_proba(X_tr[va_mask])[:, 1]
    lr_tau, lr_p, lr_r, lr_f1 = _best_threshold(y_tr, oof_lr, total_positives)
    print(
        f"[Baseline LogisticRegression] tau={lr_tau:.2f} | "
        f"P={lr_p:.4f} R={lr_r:.4f} F1={lr_f1:.4f}"
    )

    # HistGradientBoostingClassifier 5-fold Group CV with nested per-fold threshold tuning
    oof_hgb = np.zeros(len(y_tr), dtype=np.float64)
    fold_metrics = []
    fold_taus = []
    for f_idx in range(5):
        va_set = set(int(x) for x in folds[f_idx])
        va_mask = np.array([int(x) in va_set for x in ca_tr])
        tr_mask = ~va_mask

        clf = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=5,
            l2_regularization=1.0,
            random_state=42 + f_idx,
        )
        clf.fit(X_tr[tr_mask], y_tr[tr_mask])
        va_probs = clf.predict_proba(X_tr[va_mask])[:, 1]
        oof_hgb[va_mask] = va_probs

        va_total_pos = sum(1 for aid, _ in true_pairs if aid in va_set)
        tr_total_pos = total_positives - va_total_pos

        tr_probs = clf.predict_proba(X_tr[tr_mask])[:, 1]
        tau_fold, _, _, _ = _best_threshold(y_tr[tr_mask], tr_probs, tr_total_pos)
        fold_taus.append(tau_fold)

        preds = va_probs >= tau_fold
        tp = int(np.sum(preds & (y_tr[va_mask] == 1)))
        fp = int(np.sum(preds & (y_tr[va_mask] == 0)))
        fn = va_total_pos - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / va_total_pos if va_total_pos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        fold_metrics.append((prec, rec, f1))
        print(
            f"  Fold {f_idx + 1}: tau={tau_fold:.2f} | TP={tp} FP={fp} FN={fn} | "
            f"P={prec:.4f} R={rec:.4f} F1={f1:.4f}"
        )

    mean_p = float(np.mean([m[0] for m in fold_metrics]))
    mean_r = float(np.mean([m[1] for m in fold_metrics]))
    mean_f1 = float(np.mean([m[2] for m in fold_metrics]))
    std_f1 = float(np.std([m[2] for m in fold_metrics]))
    median_tau = float(np.median(fold_taus))

    oof_preds = oof_hgb >= median_tau
    tp_all = int(np.sum(oof_preds & (y_tr == 1)))
    fp_all = int(np.sum(oof_preds & (y_tr == 0)))
    fn_all = total_positives - tp_all
    oof_p = tp_all / (tp_all + fp_all)
    oof_r = tp_all / total_positives
    oof_f1 = 2 * oof_p * oof_r / (oof_p + oof_r)

    print(
        f"[5-Fold Group CV Mean] P={mean_p:.4f} R={mean_r:.4f} "
        f"F1={mean_f1:.4f} +/- {std_f1:.4f}"
    )
    print(
        f"[OOF @ median tau={median_tau:.2f}] TP={tp_all} FP={fp_all} FN={fn_all} | "
        f"P={oof_p:.4f} R={oof_r:.4f} F1={oof_f1:.4f}"
    )

    final_clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=5,
        l2_regularization=1.0,
        random_state=42,
    )
    final_clf.fit(X_tr, y_tr)

    artifact = {
        "model": final_clf,
        "threshold": median_tau,
        "feature_names": list(FEATURE_NAMES),
        "cv_metrics": {
            "mean_precision": round(mean_p, 4),
            "mean_recall": round(mean_r, 4),
            "mean_f1": round(mean_f1, 4),
            "std_f1": round(std_f1, 4),
            "oof_precision": round(oof_p, 4),
            "oof_recall": round(oof_r, 4),
            "oof_f1": round(oof_f1, 4),
            "blocking_recall": round(blocked_pos / total_positives, 4),
            "total_positives": total_positives,
            "sample_a_records": len(sk_a_idx),
            "candidate_pairs": len(X_tr),
        },
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out, compress=3)
    size_kb = os.path.getsize(args.model_out) / 1024.0
    print(f"Saved {args.model_out} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
