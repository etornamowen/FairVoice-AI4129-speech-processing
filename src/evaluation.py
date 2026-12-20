"""Overall evaluation metrics: accuracy, macro precision / recall / F1, confusion matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from . import config as C

LABELS = list(range(len(C.EMOTIONS)))


def overall_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return {"n": int(len(y_true)), "accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": p, "macro_recall": r, "macro_f1": f}


def report_table(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=LABELS, target_names=[C.EMOTION_NAMES[e] for e in C.EMOTIONS],
                                output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).T.reset_index().rename(columns={"index": "class"})
    df.loc[df["class"] == "accuracy", ["precision", "recall", "support"]] = [np.nan, np.nan, len(y_true)]
    return df


def confusion(y_true, y_pred, normalize: str | None = None) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=LABELS, normalize=normalize)


def predictions_frame(meta: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    """One row per evaluated clip with true/pred labels, confidence and demographic info."""
    pred = proba.argmax(1)
    out = meta[["file_id", "speaker_id", "sex", "race", "ethnicity", "sentence", "intensity", "emotion"]].copy()
    out = out.rename(columns={"emotion": "true"})
    out["y_true"] = out["true"].map({e: i for i, e in enumerate(C.EMOTIONS)})
    out["y_pred"] = pred
    out["pred"] = [C.EMOTIONS[i] for i in pred]
    out["confidence"] = proba.max(1)
    out["correct"] = out["y_true"] == out["y_pred"]
    for i, e in enumerate(C.EMOTIONS):
        out[f"p_{e}"] = proba[:, i]
    for col in ["human_correct", "energy_range_db", "no_voiced_pitch"]:
        if col in meta:
            out[col] = meta[col].to_numpy()
    return out.reset_index(drop=True)
