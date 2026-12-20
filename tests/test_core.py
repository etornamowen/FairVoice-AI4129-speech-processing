"""Unit tests for the parts where silent mistakes would invalidate the results.

Run with:  python -m pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.data_loader import parse_filename  # noqa: E402
from src.fairness import fairness_summary, group_metrics  # noqa: E402
from src.mitigation import group_balanced_weights  # noqa: E402
from src.model import EmotionCNN, GradReverse  # noqa: E402
from src.preprocessing import (apply_normaliser, assert_no_speaker_leakage, cv_folds, fit_normaliser,  # noqa: E402
                               fix_length, holdout_split)


def fake_manifest(n_spk=40, clips=12):
    rng = np.random.default_rng(0)
    rows = []
    races = ["Caucasian"] * 25 + ["African American"] * 10 + ["Asian"] * 4 + ["Unknown"]
    for s in range(n_spk):
        sex = "Female" if s % 2 else "Male"
        for c in range(clips):
            rows.append({"file_id": f"{1000 + s}_X_{c}", "speaker_id": 1000 + s, "sex": sex, "race": races[s],
                         "ethnicity": "Not Hispanic", "emotion": C.EMOTIONS[c % 6]})
    m = pd.DataFrame(rows)
    m["sex_race"] = m["sex"] + " / " + m["race"]
    return m, rng


def test_parse_filename():
    d = parse_filename("1091_WSI_SAD_XX")
    assert d == {"file_id": "1091_WSI_SAD_XX", "speaker_id": 1091, "sentence": "WSI", "emotion": "SAD", "intensity": "XX"}


def test_fix_length_pads_and_crops():
    a, n = fix_length(np.ones((3, 10), np.float32), max_frames=20)
    assert a.shape == (3, 20) and n == 10 and np.isnan(a[:, 10:]).all()
    b, n = fix_length(np.arange(30, dtype=np.float32)[None], max_frames=20)
    assert b.shape == (1, 20) and n == 20 and b[0, 0] == 5      # centre crop


def test_normaliser_uses_train_only_and_fills_padding():
    X = np.random.default_rng(0).normal(5, 2, (10, 4, 8)).astype(np.float32)
    X[0, :, 6:] = np.nan
    mean, std = fit_normaliser(X, np.arange(5))
    Z = apply_normaliser(X, mean, std)
    assert np.isfinite(Z).all() and (Z[0, :, 6:] == 0).all()
    assert np.allclose(np.nanmean(X[:5], axis=(0, 2)), mean, atol=1e-5)


def test_holdout_split_is_speaker_independent_and_stratified():
    m, _ = fake_manifest()
    spl = holdout_split(m)
    assert set(spl.split) == {"train", "val", "test"}
    sp = m.speaker_id.map(spl.set_index("speaker_id").split)
    idx = {s: np.flatnonzero(sp == s) for s in ["train", "val", "test"]}
    assert_no_speaker_leakage(m, idx["train"], idx["test"])
    test_races = set(spl[spl.split == "test"].race)
    assert {"Asian", "African American", "Caucasian"} <= test_races
    with pytest.raises(AssertionError):
        assert_no_speaker_leakage(m, idx["train"], idx["train"][:5])


def test_cv_folds_cover_every_speaker_once():
    m, _ = fake_manifest()
    f = cv_folds(m, k=5)
    assert len(f) == m.speaker_id.nunique() and set(f.fold) == set(range(5))
    assert f.groupby("fold").size().max() - f.groupby("fold").size().min() <= 1


def test_group_balanced_weights_equalise_groups():
    m, _ = fake_manifest()
    m = m[m.speaker_id < 1039]                      # drop 'Unknown' for an exact check
    w = group_balanced_weights(m, max_weight=1e9)
    share = pd.Series(w).groupby(m["sex_race"].to_numpy()).sum()
    assert np.allclose(share / share.sum(), 1 / len(share), atol=1e-6)
    assert np.isclose(w.mean(), 1.0)


def test_fairness_metrics_on_known_predictions():
    m, _ = fake_manifest(n_spk=4, clips=6)
    m["y_true"] = m["emotion"].map({e: i for i, e in enumerate(C.EMOTIONS)})
    m["y_pred"] = m["y_true"]
    m.loc[m.sex == "Female", "y_pred"] = (m.loc[m.sex == "Female", "y_true"] + 1) % 6   # females all wrong
    gm = group_metrics(m, "sex")
    assert gm.set_index("group").loc["Male", "accuracy"] == 1.0
    assert gm.set_index("group").loc["Female", "accuracy"] == 0.0
    fs = fairness_summary(m, "sex")
    assert fs["worst_group"] == "Female" and np.isclose(fs["macro_f1_gap"], 1.0) and np.isclose(fs["accuracy_gap"], 1.0)


def test_model_shapes_and_gradient_reversal():
    model = EmotionCNN(n_adv_sex=2, n_adv_race=3)
    x = torch.randn(4, C.N_CHANNELS, C.FEATURES["max_frames"])
    assert model(x).shape == (4, 6)
    y, s, r = model.forward_with_adversary(x)
    assert s.shape == (4, 2) and r.shape == (4, 3)
    z = torch.ones(3, requires_grad=True)
    GradReverse.apply(z, 0.5).sum().backward()
    assert torch.allclose(z.grad, torch.full((3,), -0.5))
