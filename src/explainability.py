"""Explainable AI: SHAP (expected gradients) for the CNN, plus an occlusion check.

Why SHAP GradientExplainer?
  SHAP (Lundberg & Lee, 2017) assigns every input value a contribution to the
  prediction so that contributions add up to (prediction - average prediction).
  Exact SHAP is impossible for 29,400 inputs per clip, so we use SHAP's
  GradientExplainer, which implements *expected gradients*: an average of
  integrated gradients (Sundararajan et al., 2017) taken from many reference
  clips drawn from the training set. It works directly with PyTorch CNNs.

What we explain: the logit of the emotion the model PREDICTED for each test clip
(the "why did it say anger?" question).

Faithfulness check: SHAP is itself an approximation, so we also measure what
happens to test macro-F1 when a whole feature family (MFCC, delta-MFCC, pitch,
energy) is occluded (set to the training mean, i.e. 0 after normalisation).
If SHAP and occlusion agree on which families matter, we trust the ranking more.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import torch

from . import config as C
from .evaluation import overall_metrics
from .training import predict_proba


def shap_values(model, X_background: np.ndarray, X_explain: np.ndarray, nsamples: int = 100,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values for the PREDICTED class of every clip.

    Returns (values with shape (n_explain, channels, frames), predicted class index per clip).
    ranked_outputs=1 asks SHAP to explain only the top-scoring output, which is ~6x cheaper
    than explaining all six emotions and answers the question we care about.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.eval()
    explainer = shap.GradientExplainer(model, torch.from_numpy(X_background))
    sv, idx = explainer.shap_values(torch.from_numpy(X_explain), nsamples=nsamples, rseed=seed,
                                    ranked_outputs=1, output_rank_order="max")
    sv = np.asarray(sv, dtype=np.float32)
    if sv.ndim == 4:                          # (n, channels, frames, 1) or (1, n, channels, frames)
        sv = sv[..., 0] if sv.shape[-1] == 1 else sv[0]
    return sv, np.asarray(idx).reshape(-1).astype(int)


def channel_importance(sv_pred: np.ndarray) -> pd.DataFrame:
    imp = np.abs(sv_pred).mean(axis=(0, 2))
    fam = {c: f for f, idx in C.FAMILIES.items() for c in idx}
    return pd.DataFrame({"channel": C.CHANNEL_NAMES, "family": [fam[i] for i in range(C.N_CHANNELS)],
                         "mean_abs_shap": imp})


def family_importance(sv_pred: np.ndarray, mask=None) -> pd.DataFrame:
    """Total and per-channel |SHAP| for each feature family.

    'share_total_%' answers "how much of the explanation goes to this family?" (big families
    win partly because they have more channels). 'per_channel' answers "how important is a
    typical channel of this family?" - this is fairer to the 2-channel pitch/energy families.
    """
    s = np.abs(sv_pred if mask is None else sv_pred[mask])
    per_channel = s.mean(axis=(0, 2))
    total = per_channel.sum()
    rows = []
    for f, idx in C.FAMILIES.items():
        rows.append({"family": f, "n_channels": len(idx), "share_total_%": 100 * per_channel[idx].sum() / total,
                     "mean_abs_shap_per_channel": per_channel[idx].mean()})
    return pd.DataFrame(rows)


def time_profile(sv_pred: np.ndarray, n_frames: np.ndarray) -> pd.DataFrame:
    """Mean |SHAP| per position along the clip, with time expressed as % of the real (unpadded) length."""
    bins = np.linspace(0, 100, 21)
    rows = []
    for i in range(len(sv_pred)):
        n = int(n_frames[i])
        prof = np.abs(sv_pred[i, :, :n]).sum(axis=0)
        rel = np.arange(n) / max(n - 1, 1) * 100
        b = np.clip(np.digitize(rel, bins) - 1, 0, 19)
        for k in range(20):
            if np.any(b == k):
                rows.append({"bin": k, "position_%": (bins[k] + bins[k + 1]) / 2, "abs_shap": prof[b == k].mean()})
    return pd.DataFrame(rows).groupby(["bin", "position_%"], as_index=False)["abs_shap"].mean()


def pitch_dependence(sv_pred: np.ndarray, pred: np.ndarray, X_explain: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Per clip: mean normalised log-F0 (voiced frames) and energy vs the total pitch / energy SHAP
    for the predicted emotion."""
    f0_ch = C.FAMILIES["Pitch"][0]
    e_ch = C.FAMILIES["Energy"][0]
    rows = []
    for i in range(len(X_explain)):
        voiced = X_explain[i, f0_ch] != 0
        rows.append({"file_id": meta.iloc[i]["file_id"], "sex": meta.iloc[i]["sex"], "true": meta.iloc[i]["emotion"],
                     "pred": C.EMOTIONS[pred[i]],
                     "mean_logF0_z": float(X_explain[i, f0_ch, voiced].mean()) if voiced.any() else np.nan,
                     "mean_energy_z": float(X_explain[i, e_ch].mean()),
                     "pitch_shap": float(sv_pred[i, C.FAMILIES["Pitch"]].sum()),
                     "energy_shap": float(sv_pred[i, C.FAMILIES["Energy"]].sum())})
    return pd.DataFrame(rows)


def occlusion_test(model, X_test: np.ndarray, y_test: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Macro-F1 / accuracy after removing one feature family at a time (overall and per sex)."""
    rows = []
    variants = {"none (full model)": []} | {f"without {f}": idx for f, idx in C.FAMILIES.items()}
    for name, idx in variants.items():
        Xo = X_test.copy()
        if idx:
            Xo[:, idx, :] = 0.0
        pred = predict_proba(model, Xo).argmax(1)
        for grp, mask in [("all", np.ones(len(y_test), bool))] + [(g, (meta["sex"] == g).to_numpy()) for g in C.SEX_GROUPS]:
            m = overall_metrics(y_test[mask], pred[mask])
            rows.append({"occluded": name, "group": grp, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
    df = pd.DataFrame(rows)
    full = df[df.occluded == "none (full model)"].set_index("group")["macro_f1"]
    df["f1_drop"] = df.apply(lambda r: full[r["group"]] - r["macro_f1"], axis=1)
    return df
