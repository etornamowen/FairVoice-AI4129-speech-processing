"""Group-wise metrics and fairness metrics for multi-class emotion recognition.

Metrics (computed on TEST predictions only):
  * Per-group accuracy, macro precision, macro recall, macro F1 and sample sizes.
  * Macro-F1 gap  = best group macro-F1 - worst group macro-F1   (0 = perfectly equal)
  * Accuracy gap  = best group accuracy - worst group accuracy
  * Worst-group macro-F1 (the group the model serves worst) and the min/max F1 ratio
  * Equalised-odds-style analysis: for every emotion, the gap between groups in
    true-positive rate (recall) and in false-positive rate; we report the mean and
    the maximum over emotions (Hardt et al., 2016, extended to multi-class one-vs-rest).
Uncertainty: a speaker-level bootstrap (speakers, not clips, are resampled, because
clips from the same actor are strongly correlated).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .evaluation import overall_metrics

ATTRIBUTES = {"sex": C.SEX_GROUPS, "race": C.RACE_GROUPS, "ethnicity": C.ETHNICITY_GROUPS}
ATTR_LABEL = {"sex": "Gender (sex)", "race": "Race (CREMA-D 'Race')", "ethnicity": "Ethnicity (Hispanic)",
              "sex_race": "Sex x race"}


def group_metrics(pred: pd.DataFrame, attr: str, groups=None) -> pd.DataFrame:
    groups = groups or ATTRIBUTES[attr]
    rows = []
    for g in groups:
        d = pred[pred[attr] == g]
        if len(d) == 0:
            continue
        m = overall_metrics(d["y_true"], d["y_pred"])
        row = {"attribute": attr, "group": g, "n_test_clips": m["n"], "n_test_speakers": d["speaker_id"].nunique(),
               "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
               "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"]}
        for k, e in enumerate(C.EMOTIONS):
            pos = d["y_true"] == k
            row[f"recall_{e}"] = float((d.loc[pos, "y_pred"] == k).mean()) if pos.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_rates(pred: pd.DataFrame, attr: str, groups=None) -> pd.DataFrame:
    """One-vs-rest TPR and FPR for every emotion in every group."""
    groups = groups or ATTRIBUTES[attr]
    rows = []
    for g in groups:
        d = pred[pred[attr] == g]
        for k, e in enumerate(C.EMOTIONS):
            pos, neg = d["y_true"] == k, d["y_true"] != k
            rows.append({"attribute": attr, "group": g, "emotion": e,
                         "tpr": float((d.loc[pos, "y_pred"] == k).mean()) if pos.any() else np.nan,
                         "fpr": float((d.loc[neg, "y_pred"] == k).mean()) if neg.any() else np.nan,
                         "n_pos": int(pos.sum())})
    return pd.DataFrame(rows)


def fairness_summary(pred: pd.DataFrame, attr: str, groups=None) -> dict:
    gm = group_metrics(pred, attr, groups)
    rates = per_class_rates(pred, attr, groups)
    tpr_gap = rates.groupby("emotion")["tpr"].agg(lambda s: s.max() - s.min())
    fpr_gap = rates.groupby("emotion")["fpr"].agg(lambda s: s.max() - s.min())
    worst = gm.loc[gm["macro_f1"].idxmin()]
    best = gm.loc[gm["macro_f1"].idxmax()]
    return {"attribute": attr, "n_groups": len(gm),
            "best_group": best["group"], "best_group_f1": best["macro_f1"],
            "worst_group": worst["group"], "worst_group_f1": worst["macro_f1"],
            "worst_group_n_speakers": int(worst["n_test_speakers"]),
            "macro_f1_gap": best["macro_f1"] - worst["macro_f1"],
            "f1_ratio_min_over_max": worst["macro_f1"] / best["macro_f1"],
            "accuracy_gap": gm["accuracy"].max() - gm["accuracy"].min(),
            "worst_group_accuracy": gm["accuracy"].min(),
            "mean_tpr_gap": tpr_gap.mean(), "max_tpr_gap": tpr_gap.max(),
            "max_tpr_gap_emotion": tpr_gap.idxmax(),
            "mean_fpr_gap": fpr_gap.mean(), "max_fpr_gap": fpr_gap.max()}


def _stats_for(pred: pd.DataFrame) -> dict:
    """Scalar statistics tracked by the bootstrap."""
    out = {"overall_accuracy": (pred["y_true"] == pred["y_pred"]).mean(),
           "overall_macro_f1": overall_metrics(pred["y_true"], pred["y_pred"])["macro_f1"]}
    for attr in ATTRIBUTES:
        gm = group_metrics(pred, attr)
        if len(gm) < 2:
            continue
        out[f"{attr}_f1_gap"] = gm["macro_f1"].max() - gm["macro_f1"].min()
        out[f"{attr}_acc_gap"] = gm["accuracy"].max() - gm["accuracy"].min()
        out[f"{attr}_worst_f1"] = gm["macro_f1"].min()
        for _, r in gm.iterrows():
            out[f"{attr}={r['group']}_f1"] = r["macro_f1"]
    return out


def speaker_bootstrap(preds: dict[str, pd.DataFrame], n: int = C.BOOTSTRAP["n"],
                      seed: int = C.BOOTSTRAP["seed"]) -> pd.DataFrame:
    """Paired speaker bootstrap for one or more models evaluated on the SAME clips.

    Speakers are resampled inside each sex x race cell (so small groups never vanish),
    and the same resample is applied to every model, which lets us put a confidence
    interval on the DIFFERENCE between the baseline and the mitigated model.
    Returns long-format rows: model, statistic, estimate, ci_low, ci_high
    (and for model 'delta:<a>-<b>' the paired difference).
    """
    rng = np.random.default_rng(seed)
    names = list(preds)
    ref = preds[names[0]]
    cells = ref.groupby(["sex", "race"])["speaker_id"].unique()
    clip_idx = {s: np.flatnonzero(ref["speaker_id"].to_numpy() == s) for s in ref["speaker_id"].unique()}
    point = {m: _stats_for(p) for m, p in preds.items()}
    samples = {m: [] for m in names}
    for _ in range(n):
        idx = np.concatenate([clip_idx[s] for spk in cells for s in rng.choice(spk, size=len(spk), replace=True)])
        for m in names:
            samples[m].append(_stats_for(preds[m].iloc[idx]))
    rows = []
    for m in names:
        S = pd.DataFrame(samples[m])
        for k in S.columns:
            rows.append({"model": m, "statistic": k, "estimate": point[m][k],
                         "ci_low": S[k].quantile(0.025), "ci_high": S[k].quantile(0.975)})
    for m in names[1:]:
        D = pd.DataFrame(samples[m]) - pd.DataFrame(samples[names[0]])
        for k in D.columns:
            rows.append({"model": f"delta:{m}-{names[0]}", "statistic": k,
                         "estimate": point[m][k] - point[names[0]][k],
                         "ci_low": D[k].quantile(0.025), "ci_high": D[k].quantile(0.975),
                         "p_improve": float((D[k] < 0).mean() if ("gap" in k) else (D[k] > 0).mean())})
    return pd.DataFrame(rows)
