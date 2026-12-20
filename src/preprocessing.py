"""Audio preprocessing, fixed-length padding/cropping, feature normalisation and
speaker-independent data splitting.

Speaker independence: every split is made over ACTORS, never over files, so no
speaker can appear in both the training data and the data the model is tested on.
"""
from __future__ import annotations

import librosa
import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- audio
def load_audio(path, sr: int = C.FEATURES["sample_rate"], top_db: int = C.FEATURES["trim_top_db"]) -> np.ndarray:
    """Load mono audio at a fixed sample rate and trim leading/trailing silence.

    We do NOT peak-normalise the waveform: loudness (energy) is one of the
    emotion cues we want the model to use.
    """
    y, _ = librosa.load(path, sr=sr, mono=True)
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    # If trimming removed almost everything (very quiet clip) fall back to the untrimmed signal.
    return trimmed if len(trimmed) >= sr * 0.3 else y


def fix_length(feat: np.ndarray, max_frames: int = C.FEATURES["max_frames"]) -> tuple[np.ndarray, int]:
    """Centre-crop or right-pad a (channels, frames) matrix to exactly max_frames.

    Padding uses NaN so it can later be replaced by 0 AFTER z-score normalisation
    (0 = the training-set mean, i.e. a neutral value). Returns (matrix, n_real_frames).
    """
    n = feat.shape[1]
    if n >= max_frames:
        start = (n - max_frames) // 2
        return feat[:, start:start + max_frames], max_frames
    out = np.full((feat.shape[0], max_frames), np.nan, dtype=np.float32)
    out[:, :n] = feat
    return out, n


# --------------------------------------------------------------------------- normalisation
def fit_normaliser(X: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std computed ONLY on training clips (ignores NaN padding/unvoiced)."""
    sub = X[idx].astype(np.float32)                  # (n, channels, frames)
    mean = np.nanmean(sub, axis=(0, 2))
    std = np.nanstd(sub, axis=(0, 2))
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def apply_normaliser(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Z = (X.astype(np.float32) - mean[None, :, None]) / std[None, :, None]
    return np.nan_to_num(Z, nan=0.0).astype(np.float32)


# --------------------------------------------------------------------------- splitting
def _speaker_table(manifest: pd.DataFrame) -> pd.DataFrame:
    return manifest.groupby("speaker_id")[["sex", "race"]].first().reset_index()


def holdout_split(manifest: pd.DataFrame, seed: int = C.SPLIT["seed"]) -> pd.DataFrame:
    """Assign every speaker to train / val / test, stratified by sex x race.

    Inside each sex x race cell the speakers are shuffled and allocated so that
    every cell with >= 2 speakers has at least one test speaker. This matters for
    small groups such as Asian female actors (only 2 in the whole dataset).
    """
    rng = np.random.default_rng(seed)
    spk = _speaker_table(manifest)
    spk["split"] = "train"
    for _, cell in spk.groupby(["sex", "race"]):
        ids = cell["speaker_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, int(round(n * C.SPLIT["test_fraction"]))) if n >= 2 else 0
        n_val = max(1, int(round(n * C.SPLIT["val_fraction"]))) if n >= 4 else 0
        spk.loc[spk.speaker_id.isin(ids[:n_test]), "split"] = "test"
        spk.loc[spk.speaker_id.isin(ids[n_test:n_test + n_val]), "split"] = "val"
    return spk


def cv_folds(manifest: pd.DataFrame, k: int = C.SPLIT["cv_folds"], seed: int = C.SPLIT["seed"]) -> pd.DataFrame:
    """Speaker-level k-fold assignment, stratified by sex x race (round-robin inside each cell)."""
    rng = np.random.default_rng(seed + 1)
    spk = _speaker_table(manifest)
    spk["fold"] = -1
    offset = 0
    for _, cell in spk.groupby(["sex", "race"]):
        ids = cell["speaker_id"].to_numpy().copy()
        rng.shuffle(ids)
        for j, s in enumerate(ids):
            spk.loc[spk.speaker_id == s, "fold"] = (offset + j) % k
        offset += len(ids)   # continue the round-robin so fold sizes stay balanced
    return spk


def cv_inner_val(train_speakers: pd.DataFrame, seed: int) -> set:
    """Pick ~10% of the training speakers (stratified by sex) as an early-stopping validation set."""
    rng = np.random.default_rng(seed)
    val = []
    for _, cell in train_speakers.groupby("sex"):
        ids = cell["speaker_id"].to_numpy().copy()
        rng.shuffle(ids)
        val.extend(ids[:max(1, int(round(len(ids) * C.SPLIT["val_fraction"])))])
    return set(val)


def assert_no_speaker_leakage(manifest: pd.DataFrame, idx_a, idx_b) -> None:
    a = set(manifest.iloc[idx_a]["speaker_id"])
    b = set(manifest.iloc[idx_b]["speaker_id"])
    overlap = a & b
    if overlap:
        raise AssertionError(f"Speaker leakage detected: {sorted(overlap)}")
