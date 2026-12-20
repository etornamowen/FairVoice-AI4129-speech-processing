"""Write README.md. The prose is fixed; the results table is filled from results/metrics/summary.json.

    python scripts/build_readme.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from findings import R, findings_markdown, load_summary  # noqa: E402


def results_table(S) -> str:
    r = R(S)
    lab = {"baseline": "Baseline CNN", "reweighted": "Reweighted (primary mitigation)", "adversarial": "Adversarial (extension)",
           "tempered": "Tempered reweighting (post-hoc diagnostic)"}
    rows = ["| Model (5-fold speaker CV, all 91 actors) | Accuracy | Macro-F1 | Gender F1 gap | Race F1 gap | Worst race group (F1) |",
            "|---|---|---|---|---|---|"]
    for m in lab:
        if not any(x["model"] == m for x in S["cv"]["overall"]):
            continue
        rows.append(f"| {lab[m]} | {r.ov('cv', m, 'accuracy'):.3f} | {r.ov('cv', m, 'macro_f1'):.3f} | "
                    f"{r.fair('cv', m, 'sex', 'macro_f1_gap'):.3f} | {r.fair('cv', m, 'race', 'macro_f1_gap'):.3f} | "
                    f"{r.fair('cv', m, 'race', 'worst_group')} ({r.fair('cv', m, 'race', 'worst_group_f1'):.3f}) |")
    return "\n".join(rows)


def main() -> None:
    S = load_summary()
    info_path = ROOT / "reports" / "report_build_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    url_txt = (ROOT / "GIT_REPOSITORY_URL.txt").read_text() if (ROOT / "GIT_REPOSITORY_URL.txt").exists() else ""
    url = next((w for w in url_txt.split() if w.startswith(("http", "git@"))), "")
    text = f"""# FairVoice: Bias and Explainability in Speech Emotion Recognition

**AI4129 – Speech Processing · Project 2 · Academic City University**
Student: **Owen Etornam Dzeni-Tutu** · Lecturer: Jeremiah Ishaya · December 2026
{f"Repository: {url}" if url.startswith("http") or url.startswith("git@") else ""}

## 1. Project overview
FairVoice is a complete, reproducible speech emotion recognition (SER) study. A **1-D CNN** recognises six acted emotions
(anger, disgust, fear, happy, neutral, sad) in the **CREMA-D** dataset from frame-level **MFCC, pitch and energy**
features. The project then asks whether the model works equally well for different **genders, race groups and
ethnicities**, explains *what* the model listens to with **SHAP**, and tests **bias-mitigation** strategies with a
before-and-after comparison.

## 2. Problem being addressed
SER systems can perform unevenly across demographic groups, which can lead to unfair outcomes and reduced trust. The exam
asks for a model that is evaluated for fairness and is explainable: (i) quantify performance gaps, (ii) provide
interpretable evidence for model behaviour, (iii) evaluate at least one bias-mitigation strategy.

## 3. Objectives
1. Reproducible data preparation and MFCC + pitch + energy feature extraction without speaker leakage.
2. A CNN baseline evaluated with accuracy, macro precision / recall / F1, a confusion matrix and a classification report.
3. Group-wise results (with sample sizes) for gender, race and ethnicity, and fairness metrics (macro-F1 gap, accuracy gap,
   worst-group F1, equalised-odds-style TPR/FPR gaps) with speaker-bootstrap confidence intervals.
4. SHAP explanations, checked with a feature-occlusion test.
5. Bias mitigation (group-balanced reweighting; adversarial training as an extension) compared before vs after, plus error
   analysis, limitations and ethics.

## 4. Headline results (all numbers produced by `python run_pipeline.py`)
{results_table(S)}

{findings_markdown(S)}

## 5. Dataset
**CREMA-D** (Cao et al., 2014): 7,442 clips, 91 actors (48 male / 43 female; 61 Caucasian, 22 African American, 7 Asian,
1 unknown race; 10 Hispanic), 12 sentences, 6 emotions, 16 kHz. Licence: Open Database License 1.0. The audio is **not**
included in this repository or the ZIP (size and licence); see [`data/README.md`](data/README.md) for how to download it.

## 6. Technologies and libraries
Python 3.11 · PyTorch (CNN; Apple-GPU/CUDA/CPU) · librosa (MFCC, pYIN pitch, RMS energy) · NumPy · pandas · scikit-learn
(metrics) · SHAP (GradientExplainer) · matplotlib · Jupyter (nbclient) · python-docx (Word report) · pytest.
Exact versions are pinned in `requirements.txt`.

## 7. Project structure
```
FairVoice_AI4129/
├── run_pipeline.py            # ONE command that regenerates every artefact
├── requirements.txt, README.md, LICENSE, .gitignore, GIT_REPOSITORY_URL.txt
├── data/
│   ├── raw/crema_d/           # CREMA-D goes here (not committed)
│   ├── processed/             # manifest.csv (labels, demographics, audio checks), speaker_splits.csv
│   └── features/              # cached features (.npy, regenerated) + feature_config.json, feature_index.csv
├── src/
│   ├── config.py              # all paths and hyper-parameters
│   ├── data_loader.py         # filename parsing, demographics, audio validation, human votes
│   ├── preprocessing.py       # trimming, padding/cropping, normalisation, speaker-independent splits
│   ├── feature_extraction.py  # MFCC + delta, pYIN pitch, RMS energy; cached
│   ├── model.py               # 1-D CNN (+ gradient-reversal adversarial heads)
│   ├── training.py            # training loop, early stopping, checkpoint save/load
│   ├── evaluation.py          # accuracy, macro P/R/F1, confusion matrix
│   ├── fairness.py            # group metrics, gaps, worst group, TPR/FPR gaps, speaker bootstrap
│   ├── explainability.py      # SHAP expected gradients, occlusion test
│   ├── mitigation.py          # group-balanced reweighting, effective sample size, adversary labels
│   ├── error_analysis.py      # confusions, speaker / intensity / recording-quality / human-agreement analysis
│   ├── visualisation.py       # every figure
│   └── experiment.py          # hold-out and 5-fold CV experiment runners
├── models/
│   ├── baseline/              # model.pt, model_config.json, training_history.csv (+ seed_7, seed_123)
│   ├── mitigated/             # reweighted model (primary mitigation)
│   ├── extension_adversarial/ # adversarial model (extension)
│   └── diagnostic_tempered_reweighting/
├── results/
│   ├── figures/               # all PNG figures
│   ├── tables/                # CSV behind every figure and table
│   ├── metrics/summary.json   # every headline number; metrics_<model>.json
│   └── predictions/           # per-clip test predictions (hold-out per seed, CV out-of-fold)
├── notebooks/FairVoice_Complete_Analysis.ipynb
├── reports/FairVoice_Technical_Report.docx / .pdf
├── scripts/                   # predict.py, build_notebook.py, build_report.py, build_readme.py, make_submission.py
└── tests/test_core.py         # unit tests (parsing, splits, leakage, weights, fairness metrics, model)
```

## 8. Installation and virtual environment (macOS / Linux)
```bash
cd FairVoice_AI4129
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## 9. Dataset setup
Download CREMA-D (see [`data/README.md`](data/README.md)) so that `data/raw/crema_d/AudioWAV/*.wav` and
`data/raw/crema_d/VideoDemographics.csv` exist, or `export CREMA_D_DIR=/path/to/crema_d`. If the dataset is missing,
the pipeline stops at stage 1 with these instructions.

## 10. Run the complete pipeline (single command)
```bash
python run_pipeline.py
```
This validates the data, extracts features (cached after the first run, ~6 min on 10 CPU cores), trains 32 CNNs
(4 methods × [3 hold-out seeds + 5 CV folds]; a complete from-scratch run took 66 min on an Apple M4), evaluates
fairness, runs SHAP, the mitigation comparison and error analysis, executes the notebook and builds the Word + PDF report.
Options: `--reuse-models` (skip re-training when saved models exist), `--skip-docs`, `--force-features`.
Set `FAIRVOICE_DEVICE=cpu` for bit-for-bit repeatable (slower) training. Run the tests with `python -m pytest -q`.

## 11. Open the Jupyter Notebook
```bash
pip install jupyterlab        # only needed to view interactively
jupyter lab notebooks/FairVoice_Complete_Analysis.ipynb
```
The notebook is already executed. It loads the saved models and results, re-computes the key numbers and checks that
they match the pipeline.

## 12. View the results
* Report: `reports/FairVoice_Technical_Report.pdf` (and `.docx`) – {info.get('pdf_pages', '?')} PDF pages
* Figures: `results/figures/` (e.g. `confusion_matrix_baseline.png`, `cv_race_f1_before_after.png`,
  `xai_shap_family_importance.png`, `cv_mitigation_fairness.png`)
* Tables: `results/tables/` (e.g. `cv_fairness_summary.csv`, `before_after_comparison.csv`, `cv_bootstrap_ci.csv`)
* All headline numbers: `results/metrics/summary.json`

## 13. Load a trained model and predict
```bash
python scripts/predict.py data/raw/crema_d/AudioWAV/1001_DFA_ANG_XX.wav --model models/baseline
python scripts/predict.py my_recording.wav --model models/mitigated
```
In Python:
```python
from scripts.predict import predict_file
print(predict_file("data/raw/crema_d/AudioWAV/1001_DFA_ANG_XX.wav", "models/baseline"))
# or: from src.training import load_model; model, ckpt = load_model("models/baseline")
```

## 14. Reproduce the experiments
Every random choice is seeded (split seed 2026; training seeds {", ".join(map(str, S['seeds']))}; SHAP seed 0; bootstrap
seed 0). The speaker split and fold of every actor are saved in `data/processed/speaker_splits.csv`. Re-running
`python run_pipeline.py` regenerates all models, tables, figures, the notebook and the report. We verified this: a
from-scratch run in a clean copy (no cached features, models or results) reproduced every prediction and every number in
`before_after_comparison.csv` exactly. GPU determinism is not guaranteed on other hardware or library versions; use
`FAIRVOICE_DEVICE=cpu` if exact repetition matters more than speed.

## 15. Limitations
* One acted, studio-recorded, English corpus; 91 actors, only 7 Asian (2 female) and no African or Ghanaian speakers.
* Labels are *intended acted* emotions; human listeners matched them on only ~{100 * S['dataset']['human_audio_accuracy']:.0f}% of clips.
* Group gaps have wide confidence intervals; the hold-out test has only 19 actors, so single-split fairness claims are unreliable.
* pYIN found no voiced frame in {100 * S['dataset']['no_pitch_rate']:.1f}% of clips (more often for male voices).
* SHAP explanations are approximate and describe model sensitivity, not causation.
* **This is not a psychological or medical diagnosis tool** and must not be used to make decisions about people.

## 16. GitHub
See `GIT_REPOSITORY_URL.txt`. The raw dataset, the virtual environment and the feature cache are excluded by `.gitignore`.

## Licence
Code: MIT (see `LICENSE`). CREMA-D: ODbL 1.0 / DbCL 1.0 (not redistributed here).
"""
    (ROOT / "README.md").write_text(text)
    print("  wrote README.md")


if __name__ == "__main__":
    main()
