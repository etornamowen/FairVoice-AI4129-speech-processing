"""Central configuration for the FairVoice (AI4129) project.

Every path is relative to the project root, so the project runs on any machine
without editing hard-coded paths. All hyper-parameters live here so that the
pipeline, the notebook and the report read exactly the same settings.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]

# The CREMA-D folder can be moved elsewhere by setting the CREMA_D_DIR environment variable.
CREMA_DIR = Path(os.environ.get("CREMA_D_DIR", ROOT / "data" / "raw" / "crema_d"))
AUDIO_DIR = CREMA_DIR / "AudioWAV"
DEMOGRAPHICS_CSV = CREMA_DIR / "VideoDemographics.csv"
VOTES_CSV = CREMA_DIR / "summaryTable.csv"          # crowd-sourced (human) perception votes

PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
METRIC_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"
REPORT_DIR = ROOT / "reports"

MANIFEST_CSV = PROCESSED_DIR / "manifest.csv"
SPLITS_CSV = PROCESSED_DIR / "speaker_splits.csv"
FEATURES_NPY = FEATURES_DIR / "features_f16.npy"
FEATURE_INFO_CSV = FEATURES_DIR / "feature_index.csv"
FEATURE_CONFIG_JSON = FEATURES_DIR / "feature_config.json"

# --------------------------------------------------------------------------- labels
EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
EMOTION_NAMES = {"ANG": "Anger", "DIS": "Disgust", "FEA": "Fear",
                 "HAP": "Happy", "NEU": "Neutral", "SAD": "Sad"}
INTENSITY_NAMES = {"LO": "Low", "MD": "Medium", "HI": "High", "XX": "Unspecified"}
SENTENCES = ["IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI"]

# CREMA-D stores "Race" (African American / Asian / Caucasian / Unknown) and a separate
# "Ethnicity" column (Hispanic / Not Hispanic). The exam paper calls the demographic
# attribute "ethnicity"; we analyse BOTH columns and say clearly which one is used.
SEX_GROUPS = ["Female", "Male"]
RACE_GROUPS = ["African American", "Asian", "Caucasian"]   # "Unknown" (1 actor) is reported but not ranked
ETHNICITY_GROUPS = ["Hispanic", "Not Hispanic"]

# --------------------------------------------------------------------------- audio / features
FEATURES = {
    "sample_rate": 16000,       # CREMA-D is recorded at 16 kHz; no resampling needed
    "trim_top_db": 30,          # remove leading/trailing silence quieter than peak-30 dB
    "n_fft": 400,               # 25 ms analysis window
    "hop_length": 160,          # 10 ms hop -> 100 frames per second
    "n_mels": 64,
    "n_mfcc": 40,
    "delta_width": 9,
    "pitch_fmin": 65.0,         # Hz, below the lowest male voice in CREMA-D
    "pitch_fmax": 500.0,        # Hz, above the highest (shouted) female voice
    "pitch_frame_length": 1024, # 64 ms window for pYIN (needs >= 2 periods of fmin)
    "max_frames": 350,          # 3.5 s; longer clips are centre-cropped, shorter are zero-padded
}
N_MFCC = FEATURES["n_mfcc"]
CHANNEL_NAMES = ([f"MFCC_{i}" for i in range(N_MFCC)] + [f"dMFCC_{i}" for i in range(N_MFCC)]
                 + ["logF0", "voicing_prob", "log_energy", "d_log_energy"])
N_CHANNELS = len(CHANNEL_NAMES)
FAMILIES = {   # channel index ranges of the feature families (used by the XAI analysis)
    "MFCC": list(range(0, N_MFCC)),
    "Delta-MFCC": list(range(N_MFCC, 2 * N_MFCC)),
    "Pitch": [2 * N_MFCC, 2 * N_MFCC + 1],
    "Energy": [2 * N_MFCC + 2, 2 * N_MFCC + 3],
}

# --------------------------------------------------------------------------- splitting
SPLIT = {
    "seed": 2026,
    "test_fraction": 0.20,      # of speakers, stratified by sex x race
    "val_fraction": 0.10,
    "cv_folds": 5,              # speaker-independent cross-validation for robust fairness estimates
}

# --------------------------------------------------------------------------- training
TRAIN = {
    "batch_size": 64,
    "max_epochs": 60,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 10,   # epochs without validation macro-F1 improvement
    "lr_patience": 4,
    "lr_factor": 0.5,
    "time_mask_frames": 40,          # light SpecAugment-style time masking (training only)
    "channel_mask": 8,
    "holdout_seeds": [42, 7, 123],   # the first seed is the "main" saved model
    "device": "auto",                # auto = Apple GPU (mps) or CUDA if available, else CPU.
                                     # Set FAIRVOICE_DEVICE=cpu for bit-for-bit repeatable runs (slower).
}

# Bias mitigation settings (fixed BEFORE looking at test results)
MITIGATION = {
    "primary": "reweighting",
    "reweight_groups": "sex_x_race",      # weights = 1 / n(group, emotion), normalised to mean 1
    "reweight_max": 10.0,                 # safety cap on any single weight
    "reweight_power": 1.0,                # w = n^-power; 1 = full inverse frequency (primary method)
    "tempered_power": 0.5,                # post-hoc DIAGNOSTIC variant (added after the primary result)
    "adversarial_lambda": 0.5,            # gradient-reversal strength for the extension model
}

EXPLAIN = {
    "n_background": 100,
    "n_explain": 300,
    "nsamples": 100,           # expected-gradients samples per explained clip
    "seed": 0,
}

BOOTSTRAP = {"n": 1000, "seed": 0}

METHODS = {
    "baseline": "Baseline CNN (unweighted cross-entropy)",
    "reweighted": "Mitigated CNN: group-balanced reweighting (primary mitigation)",
    "adversarial": "Extension: adversarial (gradient-reversal) demographic-invariant CNN",
    "tempered": "Post-hoc diagnostic: tempered reweighting (weights proportional to n^-0.5)",
}
MITIGATED_MODEL_DIR = {"baseline": "baseline", "reweighted": "mitigated", "adversarial": "extension_adversarial",
                       "tempered": "diagnostic_tempered_reweighting"}


def ensure_dirs() -> None:
    for d in [PROCESSED_DIR, FEATURES_DIR, FIG_DIR, TABLE_DIR, METRIC_DIR, PRED_DIR, REPORT_DIR,
              *[MODELS_DIR / d for d in MITIGATED_MODEL_DIR.values()]]:
        d.mkdir(parents=True, exist_ok=True)
