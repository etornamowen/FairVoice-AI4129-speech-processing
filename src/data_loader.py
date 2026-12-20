"""Load CREMA-D: parse filenames, attach demographics and human votes, validate audio files.

CREMA-D filenames look like ``1001_DFA_ANG_XX.wav``:
    1001 -> actor (speaker) ID
    DFA  -> one of 12 fixed sentences
    ANG  -> intended emotion (ANG, DIS, FEA, HAP, NEU, SAD)
    XX   -> emotion intensity (LO, MD, HI or XX = unspecified)
Demographics (sex, race, ethnicity, age) come from VideoDemographics.csv, joined on actor ID.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import soundfile as sf

from . import config as C

DATASET_HELP = f"""
CREMA-D was not found at: {C.CREMA_DIR}

How to obtain it (free, Open Database License):
  1. Official repository: https://github.com/CheyneyComputerScience/CREMA-D
     (the audio is stored with Git LFS:  git lfs install && git clone <repo URL>)
     or the Kaggle mirror: https://www.kaggle.com/datasets/ejlok1/cremad
  2. Put the files so that the project contains
        data/raw/crema_d/AudioWAV/1001_DFA_ANG_XX.wav   (7,442 .wav files)
        data/raw/crema_d/VideoDemographics.csv
        data/raw/crema_d/summaryTable.csv              (optional: human perception votes)
  3. Or set an environment variable pointing at an existing copy:
        export CREMA_D_DIR=/path/to/crema_d
"""


class DatasetMissingError(RuntimeError):
    pass


def check_dataset() -> None:
    """Fail loudly (never silently) when the dataset is not in place."""
    if not C.AUDIO_DIR.is_dir() or not C.DEMOGRAPHICS_CSV.is_file():
        raise DatasetMissingError(DATASET_HELP)
    n = sum(1 for _ in C.AUDIO_DIR.glob("*.wav"))
    if n == 0:
        raise DatasetMissingError(DATASET_HELP)


def parse_filename(stem: str) -> dict:
    actor, sentence, emotion, intensity = stem.split("_")
    return {"file_id": stem, "speaker_id": int(actor), "sentence": sentence,
            "emotion": emotion, "intensity": intensity}


def validate_audio(path) -> dict:
    """Open one file and report basic quality information (no feature extraction here)."""
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception as exc:  # unreadable / corrupted header
        return {"readable": False, "sr": np.nan, "duration_s": np.nan, "peak": np.nan, "issue": f"unreadable: {exc}"}
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration = len(audio) / sr if sr else 0.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    issue = ""
    if not np.all(np.isfinite(audio)):
        issue = "non-finite samples"
    elif duration < 0.5:
        issue = "too short (<0.5 s)"
    elif peak < 1e-3:
        issue = "silent (peak < 0.001)"
    elif sr != C.FEATURES["sample_rate"]:
        issue = f"unexpected sample rate {sr}"
    return {"readable": True, "sr": sr, "duration_s": duration, "peak": peak, "issue": issue}


def load_demographics() -> pd.DataFrame:
    demo = pd.read_csv(C.DEMOGRAPHICS_CSV)
    demo = demo.rename(columns={"ActorID": "speaker_id", "Age": "age", "Sex": "sex",
                                "Race": "race", "Ethnicity": "ethnicity"})
    demo["sex"] = demo["sex"].str.strip()
    demo["race"] = demo["race"].str.strip()
    demo["ethnicity"] = demo["ethnicity"].str.strip()
    return demo


def load_human_votes() -> pd.DataFrame | None:
    """Audio-only majority vote of the CREMA-D crowd raters (used for label-quality analysis)."""
    if not C.VOTES_CSV.is_file():
        return None
    v = pd.read_csv(C.VOTES_CSV)
    letter = {"A": "ANG", "D": "DIS", "F": "FEA", "H": "HAP", "N": "NEU", "S": "SAD"}
    out = pd.DataFrame({"file_id": v["FileName"].astype(str)})
    # VoiceVote can contain ties such as "A:D"; we keep the full string and check membership.
    out["human_voice_vote"] = v["VoiceVote"].astype(str).apply(
        lambda s: ":".join(letter.get(x, x) for x in s.split(":")))
    out["human_voice_level"] = pd.to_numeric(v["VoiceLevel"], errors="coerce")
    return out


def build_manifest(validate: bool = True) -> pd.DataFrame:
    """Create one row per audio file with labels, demographics and quality checks."""
    check_dataset()
    rows = [parse_filename(p.stem) | {"path": str(p.relative_to(C.CREMA_DIR))}
            for p in sorted(C.AUDIO_DIR.glob("*.wav"))]
    df = pd.DataFrame(rows)
    df = df.merge(load_demographics(), on="speaker_id", how="left", validate="many_to_one")
    if validate:
        q = pd.DataFrame([validate_audio(C.CREMA_DIR / p) for p in df["path"]])
        df = pd.concat([df, q], axis=1)
    votes = load_human_votes()
    if votes is not None:
        df = df.merge(votes, on="file_id", how="left")
        df["human_correct"] = [
            (e in str(v).split(":")) if isinstance(v, str) and v != "nan" else np.nan
            for e, v in zip(df["emotion"], df["human_voice_vote"])]
    # Labels / demographics that could not be parsed are treated as invalid rows.
    df["valid_label"] = df["emotion"].isin(C.EMOTIONS)
    df["valid_demo"] = df["sex"].isin(C.SEX_GROUPS)
    df["sex_race"] = df["sex"] + " / " + df["race"]
    return df
