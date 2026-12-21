"""Create and execute notebooks/FairVoice_Complete_Analysis.ipynb.

The notebook re-uses the project modules (src/) and the artefacts produced by run_pipeline.py.
It re-computes the key numbers live (from the saved models, cached features and saved
predictions) and checks that they agree with the pipeline, so the notebook and the report
can never silently disagree.

    python scripts/build_notebook.py            # build + execute (about 2-4 minutes)
    python scripts/build_notebook.py --no-exec  # build only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "FairVoice_Complete_Analysis.ipynb"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from findings import findings_markdown  # noqa: E402

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def build() -> nbf.NotebookNode:
    S = json.loads((ROOT / "results" / "metrics" / "summary.json").read_text())
    # ------------------------------------------------------------------ 1 introduction
    md("""
# FairVoice: Bias and Explainability in Speech Emotion Recognition
**AI4129 – Speech Processing · Project 2 · Academic City University**
**Student:** Owen Etornam Dzeni-Tutu

## 1. Project introduction
Speech emotion recognition (SER) systems guess the emotion expressed in a voice recording. If such a system works
better for some demographic groups than for others, deploying it can lead to unfair outcomes. This notebook documents
the complete FairVoice study on the **CREMA-D** dataset:

1. a **1-D CNN** trained on frame-level **MFCC, pitch and energy** features;
2. **group-wise evaluation** (accuracy, macro-F1, sample sizes) by **gender (sex)**, **race** and **ethnicity**;
3. **fairness metrics** for multi-class classification (macro-F1 gap, accuracy gap, worst-group performance,
   equalised-odds-style true/false-positive-rate gaps) with speaker-bootstrap confidence intervals;
4. **explainability** with **SHAP** (expected gradients) plus an occlusion faithfulness check;
5. **bias mitigation** with **group-balanced reweighting** (primary) and adversarial demographic-invariant training
   (extension), compared before vs after;
6. **error analysis**, limitations and ethical considerations.

**How this notebook relates to the pipeline.** `python run_pipeline.py` performs every expensive step (feature
extraction, training 24 CNNs, bootstrap, SHAP) and saves the artefacts in `data/`, `models/` and `results/`.
This notebook *loads* those artefacts, re-computes the key numbers live, and checks they match. Cells that need the
CREMA-D audio are marked **[needs dataset]**.
""")
    # ------------------------------------------------------------------ 2 imports
    md("## 2. Library imports")
    code("""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, torch, librosa, shap, sklearn
import matplotlib.pyplot as plt
from IPython.display import Image, display

from src import config as C
from src import data_loader, preprocessing as PP, feature_extraction as FE, evaluation as EV
from src import fairness as F, explainability as XAI, mitigation, error_analysis as EA, visualisation as V
from src.experiment import load_dataset, holdout_indices
from src.model import EmotionCNN, count_parameters
from src.training import load_model, predict_proba

pd.set_option("display.precision", 3); pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
FIG, TAB = C.FIG_DIR, C.TABLE_DIR
S = json.loads((C.METRIC_DIR / "summary.json").read_text())
show = lambda name, width=850: display(Image(filename=str(FIG / name), width=width))
print("torch", torch.__version__, "| librosa", librosa.__version__, "| shap", shap.__version__, "| scikit-learn", sklearn.__version__)
""")
    # ------------------------------------------------------------------ 3 dataset loading
    md("""
## 3. Dataset loading  **[needs dataset]**
CREMA-D contains 7,442 clips from 91 actors (48 male, 43 female) reading 12 sentences in six emotions
(anger, disgust, fear, happy, neutral, sad). Labels come from the **filename** (`ActorID_Sentence_Emotion_Intensity.wav`);
demographics come from `VideoDemographics.csv`. Note that CREMA-D has a `Race` column (African American, Asian,
Caucasian, Unknown) and a separate `Ethnicity` column (Hispanic / Not Hispanic); the exam's "ethnicity" analysis
uses **both**.
""")
    code("""
data_loader.check_dataset()                     # raises a clear error with download instructions if missing
print(data_loader.parse_filename("1001_DFA_ANG_XX"))
manifest = pd.read_csv(C.MANIFEST_CSV)          # built and validated by run_pipeline.py (stage 1)
print(manifest.shape)
manifest[["file_id", "speaker_id", "sentence", "emotion", "intensity", "sex", "race", "ethnicity", "age",
          "duration_s", "issue", "human_voice_vote"]].head()
""")
    # ------------------------------------------------------------------ 4 exploration
    md("""
## 4. Dataset exploration
Every file was opened and checked (readable, ≥0.5 s, not silent, finite samples, 16 kHz). Problem files are listed
below and excluded from all experiments.
""")
    code("""
issues = pd.read_csv(TAB / "data_quality_issues.csv"); display(issues)
X, meta = load_dataset()                        # cached features + usable clips only
print(f"usable clips: {len(meta)} of {len(manifest)}; actors: {meta.speaker_id.nunique()}; feature tensor: {X.shape}")
print("duration (s):", manifest.duration_s.describe()[["min", "50%", "max"]].round(2).to_dict())
display(pd.read_csv(TAB / "dataset_emotion_counts.csv"))
""")
    # ------------------------------------------------------------------ 5 visualisations
    md("## 5. Dataset visualisations")
    code("""
for f in ["eda_emotion_distribution.png", "eda_gender_distribution.png", "eda_race_distribution.png",
          "eda_ethnicity_distribution.png", "eda_emotion_by_gender.png", "eda_emotion_by_race.png",
          "eda_emotion_by_ethnicity.png"]:
    show(f, 760)
""")
    # ------------------------------------------------------------------ 6 demographics
    md("""
## 6. Demographic distribution analysis
The emotions are almost perfectly balanced inside every group (each actor recorded every emotion), but the
**groups themselves are very unequal**: Caucasian actors dominate and there are only 7 Asian actors (2 female).
Because clips from one actor are highly correlated, the number of **speakers** – not clips – limits how reliable a
group result is.
""")
    code("""
display(pd.read_csv(TAB / "dataset_sex_by_race.csv"))
display(pd.read_csv(TAB / "dataset_ethnicity_counts.csv"))
print("Recording quality by group (energy range = SNR proxy; % clips where pYIN found no voiced frame):")
for col in ["sex", "race"]:
    display(pd.read_csv(TAB / f"dataset_recording_quality_by_{col}.csv"))
show("eda_pitch_energy_by_emotion_sex.png", 900)
""")
    # ------------------------------------------------------------------ 7 preprocessing
    md("""
## 7. Audio preprocessing  **[needs dataset]**
Steps: load mono at 16 kHz → trim leading/trailing silence (30 dB below peak) → no peak normalisation (loudness is
an emotion cue) → features at 10 ms frames → centre-crop / zero-pad to **350 frames (3.5 s)**, which covers
about 99% of the trimmed clips → per-channel z-score using **training-set statistics only**; padding and unvoiced
pitch frames become 0 (the training mean).
""")
    code("""
path = C.CREMA_DIR / "AudioWAV" / "1001_DFA_ANG_XX.wav"
y_raw, sr = librosa.load(path, sr=16000)
y = PP.load_audio(path)
print(f"original {len(y_raw)/sr:.2f} s  ->  trimmed {len(y)/sr:.2f} s")
fig, ax = plt.subplots(figsize=(9, 2.6))
ax.plot(np.arange(len(y_raw))/sr, y_raw, color="#bbbbbb", label="original")
start = librosa.effects.trim(y_raw, top_db=30)[1][0]
ax.plot((np.arange(len(y)) + start)/sr, y, color="#257de0", label="kept after trimming")
ax.set(title="Silence trimming of one clip", xlabel="Time (s)", ylabel="Amplitude"); ax.legend(); plt.show()
show("eda_durations.png", 650)
""")
    # ------------------------------------------------------------------ 8 features
    md("""
## 8. Feature extraction  **[needs dataset]**
For every 10 ms frame: **40 MFCCs + 40 delta-MFCCs** (spectral envelope and its change), **log-F0 + voicing
probability** from the pYIN pitch tracker, and **log RMS energy + its delta**: 84 channels × 350 frames.
The whole dataset takes a few minutes and is cached in `data/features/` (float16) so it is computed once.
""")
    code("""
feat, stats = FE.extract_features(path)
print("feature matrix:", feat.shape, "| channels:", C.CHANNEL_NAMES[:3], "...", C.CHANNEL_NAMES[-4:])
print(stats)
cached = np.asarray(X[manifest.index[manifest.file_id == "1001_DFA_ANG_XX"][0]], dtype=np.float32)
print("matches the cache (float16 precision):", np.allclose(np.nan_to_num(feat), np.nan_to_num(cached), atol=0.5))
print(json.loads(C.FEATURE_CONFIG_JSON.read_text())["features"])
show("features_example_clip.png", 800)
""")
    # ------------------------------------------------------------------ 9 baseline
    md("""
## 9. Baseline model: loading and evaluation
Speaker-independent hold-out split (stratified by sex × race, **no actor in more than one split**) and a
1-D CNN (4 convolution blocks over time, mean+max pooling, MLP head). Trained with AdamW, cross-entropy,
light time/channel masking, LR-on-plateau and early stopping on validation macro-F1. We **load** the saved model,
re-predict the test set and check the numbers equal the pipeline's.
""")
    code("""
display(pd.read_csv(TAB / "split_sizes.csv"))
splits = pd.read_csv(C.SPLITS_CSV)
tr, va, te = holdout_indices(meta, splits)
PP.assert_no_speaker_leakage(meta, tr, te); PP.assert_no_speaker_leakage(meta, va, te)
print("no speaker leakage between train / val / test")

model, ckpt = load_model(C.MODELS_DIR / "baseline")
print(model); print("trainable parameters:", count_parameters(model))
Xte = PP.apply_normaliser(X[meta.row.to_numpy()[te]], ckpt["norm_mean"], ckpt["norm_std"])
proba = predict_proba(model, Xte)
pred_live = EV.predictions_frame(meta.iloc[te], proba)
pred = pd.read_csv(C.PRED_DIR / "holdout_baseline_seed42.csv")
agree = (pred_live.sort_values("file_id")["y_pred"].to_numpy() == pred.sort_values("file_id")["y_pred"].to_numpy()).mean()
print(f"live predictions agree with the pipeline's saved predictions on {100*agree:.2f}% of test clips")
display(pd.DataFrame([EV.overall_metrics(pred_live.y_true, pred_live.y_pred)]))
display(EV.report_table(pred.y_true, pred.y_pred))
""")
    code("""
show("training_curves_baseline.png", 820)
show("confusion_matrix_baseline.png", 560)
display(pd.read_csv(TAB / "holdout_seed_summary.csv")[["model", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std"]])
""")
    # ------------------------------------------------------------------ 10 group-wise
    md("""
## 10. Group-wise demographic evaluation
All numbers below come from **test-set predictions** only. Two protocols:
* **hold-out test** (19 actors) – the fixed split above;
* **5-fold speaker cross-validation** – every actor is tested exactly once by a model that never heard them, so the
  group results use **all 91 actors**. This is far more reliable for small groups (Asian: 7 actors).
""")
    code("""
cv = {m: pd.read_csv(C.PRED_DIR / f"cv_oof_{m}.csv") for m in ["baseline", "reweighted", "adversarial"]}
for name, p in [("HOLD-OUT", pred), ("5-FOLD CV", cv["baseline"])]:
    print(f"--- {name}: baseline group metrics ---")
    display(pd.concat([F.group_metrics(p, a) for a in ["sex", "race", "ethnicity"]])
            [["attribute", "group", "n_test_clips", "n_test_speakers", "accuracy", "macro_precision", "macro_recall", "macro_f1"]])
for f in ["holdout_gender_accuracy_baseline.png", "holdout_gender_f1_baseline.png", "holdout_race_accuracy_baseline.png",
          "holdout_race_f1_baseline.png", "cv_gender_f1_baseline.png", "cv_race_f1_baseline.png"]:
    show(f, 560)
""")
    md("**Which emotions are hardest for which group?** Per-emotion recall (true-positive rate) by group:")
    code("""
show("cv_gender_class_recall_baseline.png", 650); show("cv_race_class_recall_baseline.png", 650)
""")
    # ------------------------------------------------------------------ 11 fairness
    md("""
## 11. Fairness metric calculations
* **Macro-F1 gap** = best group's macro-F1 − worst group's (0 means equal quality).
* **Accuracy gap** = highest − lowest group accuracy.
* **Worst-group macro-F1** = how well the model serves its worst-served group.
* **Equalised-odds-style gaps**: for each emotion, the difference between groups in true-positive rate (recall) and
  false-positive rate; we report the mean and maximum over emotions.
* **95% CIs** from a speaker-level bootstrap (resampling actors inside each sex × race cell, 1,000 times).
""")
    code("""
fs_live = pd.DataFrame([F.fairness_summary(cv["baseline"], a) for a in ["sex", "race", "ethnicity"]])
display(fs_live)
saved = pd.read_csv(TAB / "cv_fairness_summary.csv").query("model == 'baseline'")
print("matches the pipeline:", np.allclose(fs_live.macro_f1_gap.to_numpy(), saved.macro_f1_gap.to_numpy()))
boot = pd.read_csv(TAB / "cv_bootstrap_ci.csv")
display(boot[(boot.model == "baseline") & boot.statistic.str.contains("gap|worst")])
show("cv_fairness_baseline.png", 900)
""")
    # ------------------------------------------------------------------ 12 XAI
    md("""
## 12. Explainability with SHAP
SHAP's `GradientExplainer` (expected gradients) attributes the predicted-class score to each of the 84 × 350
inputs, using training clips as the reference distribution. Below we run it **live on a small sample** to show how
it works, then display the full results (300 test clips) from the pipeline. An **occlusion test** (remove one
feature family, measure the macro-F1 drop) checks whether SHAP's ranking is faithful.
""")
    code("""
rng = np.random.default_rng(0)
Xtr_bg = PP.apply_normaliser(X[meta.row.to_numpy()[rng.choice(tr, 50, replace=False)]], ckpt["norm_mean"], ckpt["norm_std"])
small = Xte[rng.choice(len(Xte), 20, replace=False)]
svp, pred_small = XAI.shap_values(model, Xtr_bg, small, nsamples=50)
print("SHAP array:", svp.shape, "(clips, channels, frames) for the predicted emotion of each clip")
display(XAI.family_importance(svp))
print("Full-scale result (pipeline, 300 test clips):")
display(pd.read_csv(TAB / "xai_family_importance.csv"))
""")
    code("""
for f in ["xai_shap_family_importance.png", "xai_shap_top_channels_baseline.png", "xai_shap_family_by_emotion_baseline.png",
          "xai_shap_time_profile.png", "xai_shap_individual_examples.png", "xai_shap_pitch_dependence_baseline.png",
          "xai_occlusion_baseline.png"]:
    show(f, 860)
display(pd.read_csv(TAB / "xai_occlusion_baseline.csv"))
""")
    md("""
**Critical discussion – what the SHAP explanation does and does not show**

*Shows:* which feature channels and time frames the score of the predicted emotion is most sensitive to, relative to
typical training clips. The model relies mainly on MFCC / delta-MFCC dynamics, energy is the strongest single channel, and
confident correct predictions use short, plausible regions (e.g. the loudest part of an angry sentence). Occlusion gives
the same family ranking, which supports these family-level conclusions.

*Does not show:* (i) causation or *why* a pattern means an emotion; (ii) a clean split between correlated features – MFCCs
also encode energy (MFCC 0 ≈ log-energy) and some pitch, so a small pitch share does not prove pitch information is unused;
(iii) exact values – expected gradients are a sampled approximation that depends on the reference clips, and only the
predicted class of 300 test clips was explained; (iv) fairness – similar attribution for women and men does not mean equal
accuracy; (v) robustness to sanity checks such as model randomisation, which we did not run. SHAP is evidence about what
the model *uses*, not proof that its reasoning is right.
""")
    # ------------------------------------------------------------------ 13 mitigation
    md("""
## 13. Bias mitigation evaluation
**Primary strategy – group-balanced reweighting.** Each training clip is weighted by 1 / n(sex × race group, emotion),
normalised to mean 1 (cap 10). Every group-emotion cell then contributes equally to the loss.
**Extension – adversarial training.** A gradient-reversal layer (λ = 0.5, ramped up) penalises the shared embedding
for carrying sex and race information. Both were fixed **before** looking at test results; all models use the same
architecture, data, seeds and early-stopping rule.
""")
    code("""
display(pd.read_csv(TAB / "reweighting_weights_by_group.csv"))
w = mitigation.group_balanced_weights(meta.iloc[tr])
print(f"weights: min {w.min():.2f}, max {w.max():.2f}, mean {w.mean():.2f}")
""")
    # ------------------------------------------------------------------ 14 before/after
    md("## 14. Before-and-after comparisons")
    code("""
comp = pd.read_csv(TAB / "before_after_comparison.csv")
cols = ["protocol", "model", "accuracy", "macro_f1", "sex_f1_gap", "sex_worst_f1", "race_f1_gap", "race_worst_group",
        "race_worst_f1", "ethnicity_f1_gap"]
display(comp[cols])
b = pd.read_csv(TAB / "cv_bootstrap_ci.csv")
display(b[b.model.str.startswith("delta") & b.statistic.isin(["overall_macro_f1", "sex_f1_gap", "race_f1_gap",
                                                              "race_worst_f1", "ethnicity_f1_gap"])])
for f in ["cv_mitigation_overall.png", "cv_mitigation_fairness.png", "cv_mitigation_worst_group.png",
          "cv_mitigation_delta_ci.png", "cv_gender_f1_before_after.png", "cv_race_f1_before_after.png",
          "holdout_mitigation_fairness.png"]:
    show(f, 860)
""")
    # ------------------------------------------------------------------ 15 errors
    md("""
## 15. Error analysis
Which emotions are confused, which groups and speakers get more errors, and are errors related to class balance,
emotional intensity, recording quality, or clips that **human listeners** also found ambiguous?
""")
    code("""
display(EA.confusion_pairs(pred, 8))
display(EA.error_rates_by(pred, "intensity"))
display(pd.read_csv(TAB / "error_class_balance_baseline.csv"))
display(pd.read_csv(TAB / "error_human_agreement_baseline.csv"))
display(pd.read_csv(TAB / "error_human_vs_model_by_race_cv.csv"))
display(pd.read_csv(TAB / "error_recording_quality_cv_baseline.csv"))
display(pd.read_csv(TAB / "misclassified_examples_baseline.csv").head(10))
for f in ["error_confusion_pairs_baseline.png", "error_speaker_accuracy_baseline.png", "error_human_vs_model_by_race_cv.png",
          "error_accuracy_by_intensity_baseline.png"]:
    show(f, 700)
""")
    # ------------------------------------------------------------------ 16 observations
    md("## 16. Final observations\n\n" + findings_markdown(S))
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    args = ap.parse_args()
    nb = build()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_exec:
        print("  executing notebook (all cells)...", flush=True)
        NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(NB_PATH.parent)}}).execute()
        errors = [c for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
        if errors:
            raise RuntimeError(f"{len(errors)} notebook cell(s) failed")
    nbf.write(nb, NB_PATH)
    print(f"  wrote {NB_PATH} ({len(nb.cells)} cells{'' if args.no_exec else ', executed without errors'})")


if __name__ == "__main__":
    main()
