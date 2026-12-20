"""Error analysis on test-set predictions.

Questions answered:
  * Which emotion pairs are confused most often?
  * Which demographic groups / speakers receive the most errors?
  * Are errors linked to emotion intensity, to class frequency, or to clips that
    HUMAN listeners also found ambiguous (CREMA-D crowd votes)?
Only anonymous IDs (file ID, actor number) are saved - no personal information.
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def confusion_pairs(pred: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    err = pred[~pred["correct"]]
    t = err.groupby(["true", "pred"]).size().rename("n_errors").reset_index()
    support = pred.groupby("true").size()
    t["%_of_true_class"] = 100 * t["n_errors"] / t["true"].map(support)
    t["true"] = t["true"].map(C.EMOTION_NAMES)
    t["pred"] = t["pred"].map(C.EMOTION_NAMES)
    return t.sort_values("n_errors", ascending=False).head(top).reset_index(drop=True)


def error_rates_by(pred: pd.DataFrame, col: str) -> pd.DataFrame:
    g = pred.groupby(col).agg(n_clips=("correct", "size"), n_speakers=("speaker_id", "nunique"),
                              error_rate=("correct", lambda s: 1 - s.mean()))
    return g.reset_index()


def speaker_accuracy(pred: pd.DataFrame) -> pd.DataFrame:
    g = pred.groupby(["speaker_id", "sex", "race"]).agg(n_clips=("correct", "size"), accuracy=("correct", "mean"))
    if "human_correct" in pred:
        g["human_accuracy"] = pred.groupby(["speaker_id", "sex", "race"])["human_correct"].mean()
    return g.reset_index().sort_values("accuracy")


def human_agreement(pred: pd.DataFrame) -> pd.DataFrame:
    """Model accuracy on clips that human listeners (audio-only) did / did not recognise."""
    if "human_correct" not in pred or pred["human_correct"].isna().all():
        return pd.DataFrame()
    d = pred.dropna(subset=["human_correct"]).copy()
    d["human_label_matches_intended"] = d["human_correct"].astype(bool)
    return (d.groupby("human_label_matches_intended")
            .agg(n_clips=("correct", "size"), model_accuracy=("correct", "mean")).reset_index())


def human_vs_model_by_group(pred: pd.DataFrame, attr: str) -> pd.DataFrame:
    """Compare model accuracy with crowd (human, audio-only) accuracy for each demographic group."""
    if "human_correct" not in pred:
        return pd.DataFrame()
    d = pred.dropna(subset=["human_correct"])
    g = d.groupby(attr).agg(n_clips=("correct", "size"), model_accuracy=("correct", "mean"),
                            human_accuracy=("human_correct", "mean"))
    return g.reset_index()


def misclassified_examples(pred: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """The most CONFIDENT mistakes (most informative), with anonymous IDs only."""
    cols = ["file_id", "speaker_id", "sex", "race", "intensity", "true", "pred", "confidence"]
    if "human_correct" in pred:
        cols.append("human_correct")
    return pred.loc[~pred["correct"], cols].sort_values("confidence", ascending=False).head(n).reset_index(drop=True)


def class_balance_effect(pred: pd.DataFrame, train_meta: pd.DataFrame) -> pd.DataFrame:
    """Training-set frequency of each emotion vs how often it is predicted and recalled on test."""
    rows = []
    for k, e in enumerate(C.EMOTIONS):
        rows.append({"emotion": C.EMOTION_NAMES[e], "train_share_%": 100 * (train_meta["emotion"] == e).mean(),
                     "test_true_share_%": 100 * (pred["y_true"] == k).mean(),
                     "test_pred_share_%": 100 * (pred["y_pred"] == k).mean(),
                     "test_recall": float((pred.loc[pred["y_true"] == k, "y_pred"] == k).mean())})
    return pd.DataFrame(rows)


def recording_quality_effect(pred: pd.DataFrame) -> pd.DataFrame:
    """Accuracy by recording-quality quartile (energy dynamic range = SNR proxy) and by missing pitch."""
    if "energy_range_db" not in pred:
        return pd.DataFrame()
    d = pred.copy()
    d["quality_band"] = pd.qcut(d["energy_range_db"], 4, labels=["Q1 (noisiest)", "Q2", "Q3", "Q4 (cleanest)"])
    a = d.groupby("quality_band", observed=True).agg(n_clips=("correct", "size"), accuracy=("correct", "mean"),
                                                     median_range_db=("energy_range_db", "median")).reset_index()
    a = a.rename(columns={"quality_band": "condition"})
    b = d.groupby("no_voiced_pitch").agg(n_clips=("correct", "size"), accuracy=("correct", "mean")).reset_index()
    b["condition"] = b["no_voiced_pitch"].map({True: "pYIN found no voiced frame", False: "pitch available"})
    return pd.concat([a, b.drop(columns="no_voiced_pitch")], ignore_index=True)
