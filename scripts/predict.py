"""Load a saved FairVoice model and predict the emotion of one audio file (no re-training).

Examples (run from the project root):
    python scripts/predict.py data/raw/crema_d/AudioWAV/1001_DFA_ANG_XX.wav
    python scripts/predict.py my_recording.wav --model models/mitigated

Any mono or stereo WAV/FLAC/MP3 that librosa can read works; it is resampled to 16 kHz.
Reminder: the output is the model's guess about the *expressed* emotion category of an acted
sentence. It is NOT a measurement of how a person really feels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.feature_extraction import extract_features  # noqa: E402
from src.preprocessing import apply_normaliser  # noqa: E402
from src.training import load_model  # noqa: E402


def predict_file(audio_path: str | Path, model_dir: str | Path = C.MODELS_DIR / "baseline") -> dict:
    model, ckpt = load_model(Path(model_dir))
    raw, _ = extract_features(audio_path)                         # (84, 350) with NaN padding
    x = apply_normaliser(raw[None], ckpt["norm_mean"], ckpt["norm_std"])  # training-set statistics
    with torch.no_grad():
        proba = torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()[0]
    order = np.argsort(-proba)
    return {"file": str(audio_path), "model": ckpt["method"],
            "prediction": C.EMOTION_NAMES[ckpt["emotions"][order[0]]],
            "probabilities": {C.EMOTION_NAMES[ckpt["emotions"][i]]: float(proba[i]) for i in order}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict the emotion of an audio file with a saved FairVoice CNN.")
    ap.add_argument("audio", help="path to an audio file")
    ap.add_argument("--model", default=str(C.MODELS_DIR / "baseline"),
                    help="model folder: models/baseline, models/mitigated or models/extension_adversarial")
    args = ap.parse_args()
    out = predict_file(args.audio, args.model)
    print(f"File:       {out['file']}\nModel:      {out['model']}\nPrediction: {out['prediction']}")
    for k, v in out["probabilities"].items():
        print(f"  {k:8s} {v:6.3f}  {'#' * int(round(v * 40))}")


if __name__ == "__main__":
    main()
