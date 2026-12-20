"""Bias-mitigation strategies.

PRIMARY strategy - group-balanced reweighting (a pre-processing / loss-level method):
    Each training clip gets the weight  w = 1 / n(group, emotion),
    where group = sex x race. Weights are rescaled to have mean 1 over the training set.
    Effect: every (demographic group, emotion) cell contributes the SAME total amount to the
    loss, so the Caucasian actors (about two-thirds of the training clips) no longer dominate,
    and the scarce Asian and African American actors count for more.
    Clips of the single actor with race "Unknown" cannot be placed in a race group, so they
    keep a neutral weight of 1.

DIAGNOSTIC (post-hoc) - tempered reweighting, w = n(group, emotion)^-0.5. Added AFTER the primary
    result was known, to test whether extreme weights on very few speakers explain its failure.

EXTENSION strategy - adversarial demographic-invariant training (see model.py):
    a gradient-reversal layer discourages the shared embedding from encoding sex and race.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def group_balanced_weights(meta: pd.DataFrame, max_weight: float = C.MITIGATION["reweight_max"],
                           power: float = C.MITIGATION["reweight_power"]) -> np.ndarray:
    """meta: training rows with columns sex, race, emotion. Returns one weight per row.

    power = 1 gives full inverse-frequency weights (primary method); power = 0.5 gives the
    "tempered" diagnostic variant whose weights are much less extreme.
    """
    known = meta["race"].isin(C.RACE_GROUPS).to_numpy()
    cell = (meta["sex"] + "|" + meta["race"] + "|" + meta["emotion"]).to_numpy()
    counts = pd.Series(cell[known]).value_counts()
    w = np.ones(len(meta), dtype=np.float64)
    w[known] = counts.loc[cell[known]].to_numpy().astype(np.float64) ** (-power)
    w[known] *= known.sum() / w[known].sum()          # mean weight 1 among known-race clips
    w = np.minimum(w, max_weight)
    return (w / w.mean()).astype(np.float32)


def weight_summary(meta: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    """Table of the share of the loss each sex x race group receives before vs after reweighting."""
    df = meta.assign(weight=w)
    g = df.groupby("sex_race").agg(n_clips=("weight", "size"), n_speakers=("speaker_id", "nunique"),
                                   mean_weight=("weight", "mean"), total_weight=("weight", "sum"))
    g["share_of_loss_before_%"] = 100 * g["n_clips"] / g["n_clips"].sum()
    g["share_of_loss_after_%"] = 100 * g["total_weight"] / g["total_weight"].sum()
    return g.drop(columns="total_weight").round(3).reset_index()


def effective_sample_size(w: np.ndarray) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2: how many equally-weighted clips the weighted
    training set is 'worth'. Extreme weights make it much smaller than the number of clips."""
    return float(w.sum() ** 2 / (w ** 2).sum())


def adversary_labels(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Integer targets for the adversarial heads. Race 'Unknown' -> -1 (ignored in the loss)."""
    sex = meta["sex"].map({g: i for i, g in enumerate(C.SEX_GROUPS)}).to_numpy().astype(np.int64)
    race = meta["race"].map({g: i for i, g in enumerate(C.RACE_GROUPS)}).fillna(-1).to_numpy().astype(np.int64)
    return sex, race
