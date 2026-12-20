"""Frame-level acoustic features: MFCC, pitch (F0) and energy.

For every clip we compute a (84 channels x 350 frames) matrix, 10 ms per frame:
  * 40 MFCCs + 40 delta-MFCCs  - spectral envelope (vocal-tract shape, timbre) and its change
  * log-F0 + voicing probability (pYIN pitch tracker)  - intonation / prosody
  * log RMS energy + its delta  - loudness / vocal effort
The result is cached in data/features so it is computed only once.
"""
from __future__ import annotations

import json

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .preprocessing import fix_length, load_audio

P = C.FEATURES


def extract_mfcc(y: np.ndarray, sr: int) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=P["n_mfcc"], n_fft=P["n_fft"],
                                hop_length=P["hop_length"], n_mels=P["n_mels"])
    d = librosa.feature.delta(mfcc, width=P["delta_width"], mode="nearest") if mfcc.shape[1] >= P["delta_width"] \
        else np.zeros_like(mfcc)
    return np.vstack([mfcc, d])                                    # (80, T)


def extract_pitch(y: np.ndarray, sr: int) -> np.ndarray:
    """pYIN fundamental frequency. Unvoiced frames get NaN log-F0 (filled after normalisation)."""
    f0, _voiced, vprob = librosa.pyin(y, fmin=P["pitch_fmin"], fmax=P["pitch_fmax"], sr=sr,
                                      frame_length=P["pitch_frame_length"], hop_length=P["hop_length"])
    log_f0 = np.log2(f0)                     # log scale: equal steps = equal musical intervals
    return np.vstack([log_f0, np.nan_to_num(vprob, nan=0.0)])     # (2, T)


def extract_energy(y: np.ndarray) -> np.ndarray:
    rms = librosa.feature.rms(y=y, frame_length=P["n_fft"], hop_length=P["hop_length"])[0]
    log_e = 20 * np.log10(rms + 1e-5)        # decibels
    d = librosa.feature.delta(log_e, width=P["delta_width"], mode="nearest") if len(log_e) >= P["delta_width"] \
        else np.zeros_like(log_e)
    return np.vstack([log_e, d])                                   # (2, T)


def extract_features(path) -> tuple[np.ndarray, dict]:
    """Return a (N_CHANNELS, max_frames) float32 matrix and a few utterance-level statistics."""
    sr = P["sample_rate"]
    y = load_audio(path)
    parts = [extract_mfcc(y, sr), extract_pitch(y, sr), extract_energy(y)]
    T = min(p.shape[1] for p in parts)        # the three extractors can differ by 1 frame
    feat = np.vstack([p[:, :T] for p in parts]).astype(np.float32)
    fixed, n_frames = fix_length(feat)
    f0 = 2 ** feat[2 * C.N_MFCC]
    stats = {"trimmed_duration_s": len(y) / sr, "n_frames": n_frames,
             "mean_f0_hz": float(np.nanmean(f0)) if np.any(np.isfinite(f0)) else np.nan,
             "voiced_fraction": float(np.mean(np.isfinite(f0))),
             "mean_energy_db": float(np.mean(feat[2 * C.N_MFCC + 2]))}
    return fixed, stats


def _safe_extract(i: int, path) -> tuple[int, np.ndarray | None, dict]:
    try:
        feat, stats = extract_features(path)
        if not np.any(np.isfinite(feat[:2 * C.N_MFCC])):
            raise ValueError("MFCCs are all non-finite")
        return i, feat, stats | {"extraction_ok": True, "extraction_error": ""}
    except Exception as exc:   # record the failure; the clip is excluded later
        return i, None, {"extraction_ok": False, "extraction_error": str(exc)[:200]}


def build_feature_cache(manifest: pd.DataFrame, n_jobs: int = -2, force: bool = False) -> None:
    """Extract features for every clip in the manifest and save them to disk (float16)."""
    cfg = {"features": P, "channels": C.CHANNEL_NAMES, "n_files": len(manifest),
           "librosa_version": librosa.__version__}
    if (not force and C.FEATURES_NPY.exists() and C.FEATURE_CONFIG_JSON.exists()
            and json.loads(C.FEATURE_CONFIG_JSON.read_text()) == cfg):
        print(f"  feature cache is up to date ({C.FEATURES_NPY.name}) - skipping extraction")
        return
    paths = [C.CREMA_DIR / p for p in manifest["path"]]
    print(f"  extracting MFCC + pitch + energy for {len(paths)} clips (this takes a few minutes)...")
    out = Parallel(n_jobs=n_jobs, verbose=0, batch_size=16)(
        delayed(_safe_extract)(i, p) for i, p in enumerate(paths))
    X = np.zeros((len(paths), C.N_CHANNELS, P["max_frames"]), dtype=np.float16)
    info = []
    for i, feat, stats in sorted(out, key=lambda t: t[0]):
        if feat is not None:
            X[i] = feat.astype(np.float16)      # NaN (padding / unvoiced) survives the cast
        info.append({"file_id": manifest.iloc[i]["file_id"]} | stats)
    C.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(C.FEATURES_NPY, X)
    pd.DataFrame(info).to_csv(C.FEATURE_INFO_CSV, index=False)
    C.FEATURE_CONFIG_JSON.write_text(json.dumps(cfg, indent=2))
    n_fail = sum(not r["extraction_ok"] for r in info)
    print(f"  saved {C.FEATURES_NPY} ({X.nbytes / 1e6:.0f} MB); extraction failures: {n_fail}")


def load_feature_cache() -> tuple[np.ndarray, pd.DataFrame]:
    return np.load(C.FEATURES_NPY, mmap_mode="r"), pd.read_csv(C.FEATURE_INFO_CSV)
