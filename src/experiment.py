"""Glue code that turns the cached features + splits into trained models and predictions.

Two evaluation protocols (both speaker-independent):
  1. HOLD-OUT: one fixed train / validation / test split of the 91 actors (stratified by
     sex x race). Used for the saved models, training curves, confusion matrix and XAI.
     Repeated with 3 random seeds to measure training randomness.
  2. 5-FOLD SPEAKER CROSS-VALIDATION: every actor is in the test fold exactly once, so
     group metrics are computed from predictions on ALL 91 actors. This is much more
     reliable for small groups (e.g. only 7 Asian actors) and is our main fairness evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .evaluation import predictions_frame
from .feature_extraction import load_feature_cache
from .mitigation import adversary_labels, group_balanced_weights
from .preprocessing import (apply_normaliser, assert_no_speaker_leakage, cv_inner_val, fit_normaliser)
from .training import predict_proba, save_model, train_model


def load_dataset() -> tuple[np.ndarray, pd.DataFrame]:
    """Features of all USABLE clips + the matching manifest rows (same order)."""
    X, info = load_feature_cache()
    man = pd.read_csv(C.MANIFEST_CSV)
    man = man.merge(info, on="file_id", how="left", validate="one_to_one")
    usable = (man["readable"] & (man["issue"].fillna("") == "") & man["extraction_ok"]
              & man["valid_label"] & man["valid_demo"]).to_numpy()
    meta = man[usable].reset_index(drop=True)
    meta["y"] = meta["emotion"].map({e: i for i, e in enumerate(C.EMOTIONS)}).astype(int)
    meta["row"] = np.flatnonzero(usable)
    # Recording-quality descriptors (from the cached features, no extra audio processing):
    #   energy_range_db = 95th - 10th percentile of frame energy, a simple SNR proxy
    #   no_voiced_pitch = pYIN did not find a single voiced frame (mostly noisy recordings)
    e = np.asarray(X[meta["row"].to_numpy(), 2 * C.N_MFCC + 2, :], dtype=np.float32)
    meta["energy_range_db"] = np.nanpercentile(e, 95, axis=1) - np.nanpercentile(e, 10, axis=1)
    meta["no_voiced_pitch"] = meta["mean_f0_hz"].isna()
    return X, meta


def _xy(X: np.ndarray, meta: pd.DataFrame, idx: np.ndarray, mean, std):
    return apply_normaliser(X[meta["row"].to_numpy()[idx]], mean, std), meta["y"].to_numpy()[idx]


def train_and_predict(X, meta, tr, va, te, method: str, seed: int, verbose=True):
    """Train one model of the given method on index arrays tr/va and predict te."""
    assert_no_speaker_leakage(meta, tr, te)
    assert_no_speaker_leakage(meta, tr, va)
    assert_no_speaker_leakage(meta, va, te)
    mean, std = fit_normaliser(X, meta["row"].to_numpy()[tr])          # training clips only
    Xtr, ytr = _xy(X, meta, tr, mean, std)
    Xva, yva = _xy(X, meta, va, mean, std)
    Xte, _ = _xy(X, meta, te, mean, std)
    mtr = meta.iloc[tr]
    kw = {}
    if method == "reweighted":
        kw["weights"] = group_balanced_weights(mtr)
    elif method == "tempered":
        kw["weights"] = group_balanced_weights(mtr, power=C.MITIGATION["tempered_power"])
    elif method == "adversarial":
        s, r = adversary_labels(mtr)
        kw.update(adv_sex=s, adv_race=r, adv_lambda=C.MITIGATION["adversarial_lambda"])
    model, hist = train_model(Xtr, ytr, Xva, yva, seed=seed, verbose=verbose, **kw)
    proba = predict_proba(model, Xte)
    pred = predictions_frame(meta.iloc[te], proba)
    return model, hist, pred, (mean, std)


def holdout_indices(meta: pd.DataFrame, splits: pd.DataFrame):
    sp = meta["speaker_id"].map(splits.set_index("speaker_id")["split"])
    return [np.flatnonzero(sp.to_numpy() == s) for s in ("train", "val", "test")]


def run_holdout(X, meta, splits, methods, seeds, verbose=True) -> dict:
    """Train every method x seed on the hold-out split; save models and test predictions."""
    tr, va, te = holdout_indices(meta, splits)
    out = {}
    for method in methods:
        for seed in seeds:
            print(f"  [hold-out] training {method} (seed {seed}) on {len(tr)} clips, validating on {len(va)}")
            model, hist, pred, (mean, std) = train_and_predict(X, meta, tr, va, te, method, seed, verbose)
            main = seed == seeds[0]
            mdir = C.MODELS_DIR / C.MITIGATED_MODEL_DIR[method] / ("" if main else f"seed_{seed}")
            save_model(model, mdir, method=method, seed=seed, norm_mean=mean, norm_std=std, history=hist,
                       extra={"protocol": "hold-out", "n_train_clips": len(tr), "n_val_clips": len(va),
                              "n_test_clips": len(te),
                              "train_speakers": sorted(map(int, meta.iloc[tr]["speaker_id"].unique())),
                              "test_speakers": sorted(map(int, meta.iloc[te]["speaker_id"].unique()))})
            pred.to_csv(C.PRED_DIR / f"holdout_{method}_seed{seed}.csv", index=False)
            best = hist.loc[hist["best"]].iloc[0]
            print(f"    -> best epoch {int(best.epoch)}, val macro-F1 {best.val_macro_f1:.3f}, "
                  f"test accuracy {pred['correct'].mean():.3f}")
            out[(method, seed)] = {"pred": pred, "history": hist}
    return out


def run_cv(X, meta, folds, methods, seed, verbose=False) -> dict[str, pd.DataFrame]:
    """5-fold speaker CV; returns out-of-fold predictions (all clips) per method."""
    fold_of = meta["speaker_id"].map(folds.set_index("speaker_id")["fold"]).to_numpy()
    oof = {m: [] for m in methods}
    for k in range(C.SPLIT["cv_folds"]):
        te = np.flatnonzero(fold_of == k)
        rest_spk = folds[folds.fold != k]          # has columns speaker_id, sex, race, fold
        val_spk = cv_inner_val(rest_spk, seed + k)
        is_val = meta["speaker_id"].isin(val_spk).to_numpy()
        va = np.flatnonzero((fold_of != k) & is_val)
        tr = np.flatnonzero((fold_of != k) & ~is_val)
        for method in methods:
            _, hist, pred, _ = train_and_predict(X, meta, tr, va, te, method, seed, verbose)
            pred["fold"] = k
            oof[method].append(pred)
            print(f"  [CV fold {k + 1}/{C.SPLIT['cv_folds']}] {method:11s}: {meta.iloc[te]['speaker_id'].nunique()} test actors, "
                  f"epochs {len(hist)}, test accuracy {pred['correct'].mean():.3f}")
    res = {}
    for m in methods:
        res[m] = pd.concat(oof[m]).sort_values("file_id").reset_index(drop=True)
        res[m].to_csv(C.PRED_DIR / f"cv_oof_{m}.csv", index=False)
    return res
