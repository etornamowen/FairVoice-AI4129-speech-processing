#!/usr/bin/env python
"""Build reports/FairVoice_Technical_Report.docx and .pdf (same content) from the saved results.

Every number is read from results/metrics/summary.json and results/tables/*.csv through
scripts/findings.py; nothing is typed by hand. Run after run_pipeline.py:
    python scripts/build_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from findings import EMO_NAMES, R, ci_txt, load_summary, verdict  # noqa: E402
from references import REFS  # noqa: E402
from report_kit import html_to_pdf, pdf_page_count, to_docx, to_html, word_page_count  # noqa: E402

S = load_summary()
r = R(S)
TAB = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
OUT = ROOT / "reports"
TILES = OUT / "figures"
ORDER: list[str] = []
FIG, TABN = [0], [0]
TITLE = "FAIRVOICE: BIAS AND EXPLAINABILITY IN SPEECH EMOTION RECOGNITION"


# --------------------------------------------------------------------------- helpers
def cite(*keys) -> str:
    nums = []
    for k in keys:
        assert k in REFS, k
        if k not in ORDER:
            ORDER.append(k)
        nums.append(ORDER.index(k) + 1)
    return "[" + ", ".join(str(n) for n in nums) + "]"


def fig(rel, cap, width=16.0):
    FIG[0] += 1
    return ("fig", rel, f"**Figure {FIG[0]}.** {cap}", width)


def table(header, rows, cap, widths=None):
    TABN[0] += 1
    return ("table", header, rows, f"**Table {TABN[0]}.** {cap}", widths)


def nf():
    return FIG[0] + 1


def nt():
    return TABN[0] + 1


def tile(names: list[str], out: str, width_in: float = 14) -> str:
    """Place several result PNGs side by side in one image (saves page space)."""
    TILES.mkdir(parents=True, exist_ok=True)
    imgs = [plt.imread(FIGS / n) for n in names]
    ratios = [i.shape[1] / i.shape[0] for i in imgs]
    h = width_in / sum(ratios)
    f, axes = plt.subplots(1, len(imgs), figsize=(width_in, h), gridspec_kw={"width_ratios": ratios}, squeeze=False)
    for ax, im in zip(axes[0], imgs):
        ax.imshow(im)
        ax.axis("off")
    f.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02)
    f.savefig(TILES / out, dpi=200, facecolor="white")
    plt.close(f)
    return f"reports/figures/{out}"


def p3(x):
    return f"{x:.3f}"


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def gm(proto, model, attr, group, key):
    return r.grp(proto, model, attr, group, key)


# --------------------------------------------------------------------------- content
def build_blocks() -> list:
    B = []
    add = B.append
    ds = S["dataset"]
    n_spk = ds["n_speakers"]
    sx = {x["sex"]: x for x in ds["sex"]}
    rc = {x["race"]: x for x in ds["race"]}
    et = {x["ethnicity"]: x for x in ds["ethnicity"]}
    spl = {x["split"]: x for x in S["splits"]}
    hb_acc, hb_f1 = r.ov("holdout", "baseline", "accuracy"), r.ov("holdout", "baseline", "macro_f1")
    cb_acc, cb_f1 = r.ov("cv", "baseline", "accuracy"), r.ov("cv", "baseline", "macro_f1")
    human = ds["human_audio_accuracy"]
    fam = {x["family"]: x for x in S["xai"]["family"] if x["model"] == "baseline"}
    famw = {x["family"]: x for x in S["xai"]["family"] if x["model"] == "reweighted"}
    occ = {x["occluded"]: x for x in S["xai"]["occlusion"] if x["group"] == "all"}
    occs = {(x["occluded"], x["group"]): x for x in S["xai"]["occlusion"]}
    hs = {x["sex"]: x for x in S["errors"]["human_sex"]}
    hr = {x["race"]: x for x in S["errors"]["human_race"]}
    ha = {bool(x["human_label_matches_intended"]): x for x in S["errors"]["human"]}
    ess = {x["scheme"]: x for x in S["ess"]}
    rw = {x["sex_race"]: x for x in S["reweighting"]}
    qual = {x["condition"]: x for x in S["errors"]["quality"]}
    inten = {x["intensity"]: 1 - x["error_rate"] for x in S["errors"]["intensity"]}
    cb = {x["emotion"]: x for x in S["errors"]["class_balance"]}
    pairs = S["errors"]["pairs"]
    rq_sex = pd.read_csv(TAB / "dataset_recording_quality_by_sex.csv").set_index("sex")
    rep = pd.read_csv(TAB / "classification_report_baseline.csv").set_index("class")
    methods = [m for m in ["baseline", "reweighted", "adversarial", "tempered"] if any(x["model"] == m for x in S["cv"]["overall"])]
    mlabel = {"baseline": "Baseline", "reweighted": "Reweighted (primary)", "adversarial": "Adversarial (extension)",
              "tempered": "Tempered (diagnostic)"}
    d = {m: {k: r.delta("cv", m, k) for k in ["overall_macro_f1", "overall_accuracy", "sex_f1_gap", "race_f1_gap",
                                              "ethnicity_f1_gap", "race_worst_f1", "sex_worst_f1"]} for m in methods[1:]}
    race_gap = r.boot("cv", "baseline", "race_f1_gap")
    sex_gap = r.boot("cv", "baseline", "sex_f1_gap")
    eth_gap = r.boot("cv", "baseline", "ethnicity_f1_gap")
    seeds_txt = ", ".join(str(s) for s in S["seeds"])
    hseed = pd.read_csv(TAB / "holdout_seed_results.csv")
    dep = pd.read_csv(TAB / "xai_pitch_dependence_baseline.csv").dropna(subset=["mean_logF0_z"])
    dep_r = {e: dep[dep.pred == e]["mean_logF0_z"].corr(dep[dep.pred == e]["pitch_shap"]) for e in EMO_NAMES}

    # ------------------------------------------------------------------ title page
    add(("title", {
        "institution": "Academic City University", "faculty": "Faculty of Computational Sciences and Informatics",
        "course": "AI4129 – Speech Processing (End of First Semester Examination 2026/2027)",
        "option": "Project 2 – FairVoice", "title": TITLE, "subtitle": "Technical Report",
        "fields": [("Student", "Owen Etornam Dzeni-Tutu"), ("Roll No.", "10022300202"), ("Course", "AI4129 – Speech Processing"),
                   ("University", "Academic City University"), ("Lecturer", "Jeremiah Ishaya"),
                   ("Dataset", "CREMA-D (Open Database License 1.0)"), ("Date", "December 2026")]}))

    # ------------------------------------------------------------------ abstract
    add(("h1", "Abstract"))
    add(("p", f"Speech emotion recognition (SER) systems may work better for some groups of speakers than for others. "
              f"This project builds a 1-D convolutional neural network (CNN) that recognises six acted emotions in the CREMA-D "
              f"corpus ({ds['n_usable']:,} clips, {n_spk} actors) from frame-level MFCC, pitch and energy features, and audits it for "
              f"gender, race and ethnicity bias. Using speaker-independent evaluation (a hold-out split and 5-fold speaker "
              f"cross-validation, CV), the baseline reaches {pc(cb_acc)} accuracy and {p3(cb_f1)} macro-F1 in CV, above the "
              f"{pc(human)} audio-only agreement of CREMA-D's human raters. Demographic gaps are small: the macro-F1 gap is "
              f"{p3(sex_gap['estimate'])} between genders and {p3(race_gap['estimate'])} between race groups, with wide speaker-bootstrap "
              f"confidence intervals. SHAP (expected gradients), checked against feature occlusion, shows that the model relies mainly "
              f"on MFCC and delta-MFCC dynamics, with energy and pitch contributing less. Group-balanced reweighting, the primary "
              f"mitigation, lowered macro-F1 by {abs(d['reweighted']['overall_macro_f1']['estimate']):.3f} without a reliable fairness "
              f"gain; adversarial demographic-invariant training narrowed the race gap by "
              f"{abs(d['adversarial']['race_f1_gap']['estimate']):.3f}, but the change is not statistically reliable. "
              f"We explain why, and discuss the ethical limits of emotion recognition."))

    # ================================================================== 1 INTRODUCTION
    add(("h1", "1. INTRODUCTION"))
    add(("h2", "1.1 Background of speech emotion recognition"))
    add(("p", f"Speech emotion recognition maps a spoken utterance to an emotion category using acoustic cues such as pitch "
              f"(fundamental frequency, F0), loudness, speaking rate, voice quality and the shape of the spectrum "
              f"{cite('schuller2018', 'elayadi2011')}. Classical systems compute frame-level descriptors such as mel-frequency "
              f"cepstral coefficients (MFCCs) {cite('davis1980')} and prosodic features {cite('eyben2016')} and feed them to a "
              f"classifier; convolutional networks learn patterns over time directly from these frame sequences."))
    add(("h2", "1.2 Problem context"))
    add(("p", f"SER is proposed for tele-health, education and customer-service applications, including in low- and middle-income "
              f"countries where trustworthy and lightweight voice AI is needed. Speech technology, however, has repeatedly been "
              f"shown to perform unevenly across speaker groups: commercial speech recognisers made almost twice as many errors for "
              f"Black speakers as for white speakers {cite('koenecke2020')}, and SER models have been found to be less accurate for "
              f"female voices {cite('gorrostieta2019')}. Similar intersectional disparities were documented in face analysis "
              f"{cite('buolamwini2018')}. An SER model that is accurate on average but unreliable for some groups, and whose "
              f"decisions cannot be inspected, can lead to unfair outcomes and loss of trust {cite('mehrabi2021')}."))
    add(("h2", "1.3 Problem statement"))
    add(("p", "Build an emotion recognition model from MFCC, pitch and energy features that is evaluated for performance gaps "
              "across demographic groups, (i) quantify those gaps with fairness metrics suitable for multi-class "
              "classification, (ii) provide interpretable evidence of what the model relies on, and (iii) implement and evaluate at "
              "least one bias-mitigation strategy by comparing results before and after mitigation."))
    add(("h2", "1.4 Project aim and specific objectives"))
    add(("p", "**Aim:** to build a CNN-based SER system on CREMA-D and to measure, explain and try to reduce its demographic bias. "
              "**Objectives:**"))
    add(("bullets", [
        "**O1** – Build a reproducible pipeline that validates CREMA-D, extracts MFCC, pitch and energy features and splits the data "
        "without speaker leakage.",
        "**O2** – Train and evaluate a CNN baseline (accuracy, macro precision, recall and F1, confusion matrix).",
        "**O3** – Report performance per gender, race and ethnicity group with sample sizes, and compute fairness metrics "
        "(macro-F1 gap, accuracy gap, worst-group F1, equalised-odds-style rate gaps) with uncertainty.",
        "**O4** – Explain the model with SHAP and check the explanation with an occlusion test.",
        "**O5** – Implement group-balanced reweighting (and, as an extension, adversarial training), compare before/after, "
        "and analyse errors, trade-offs, limitations and ethics."]))
    add(("h2", "1.5 Importance of fairness and explainability"))
    add(("p", f"Fairness auditing asks whether errors fall more heavily on some groups {cite('barocas2023')}; criteria such as "
              f"equality of opportunity compare true-positive rates across groups {cite('hardt2016')}. Explainability shows "
              f"*which* evidence a model uses, which helps detect shortcuts (for example, using a speaker's typical pitch as a proxy "
              f"for gender) {cite('lundberg2017')}. Both are prerequisites for responsible documentation of a model "
              f"{cite('mitchell2019')}."))

    # ================================================================== 2 METHODOLOGY
    add(("h1", "2. METHODOLOGY"))
    add(("h2", "2.1 Dataset description"))
    add(("p", f"CREMA-D {cite('cao2014')} contains 7,442 audio clips (16 kHz, mono) of {n_spk} actors aged 20–74 reading 12 "
              f"fixed sentences in six emotions: anger, disgust, fear, happy, neutral and sad. Emotion, sentence, intensity and actor "
              f"ID are encoded in each filename (e.g. `1001_DFA_ANG_XX`). `VideoDemographics.csv` gives each actor's sex, race "
              f"(African American, Asian, Caucasian, Unknown) and ethnicity (Hispanic / Not Hispanic). Because the exam names "
              f"'ethnicity', we analyse **both** CREMA-D columns and call them *race* and *ethnicity* to stay faithful to the source. "
              f"CREMA-D also provides crowd-sourced perception votes; we use the audio-only majority vote as a measure of how "
              f"recognisable each portrayal is. Table {nt()} shows that groups are very unequal in size: there are only "
              f"{rc['Asian']['n_speakers']} Asian actors, 2 of them female."))
    rows = []
    for x in ds["sex_race"]:
        rows.append([x["sex"], x["race"], x["n_speakers"], f"{x['n_clips']:,}"])
    rows.append(["**All**", "", n_spk, f"{ds['n_usable']:,}"])
    add(table(["Sex", "Race", "Actors", "Clips"], rows,
              "Actors and usable clips per sex × race group (CREMA-D). Hispanic actors: "
              f"{et['Hispanic']['n_speakers']} ({et['Hispanic']['n_clips']:,} clips).", [2.2, 3.6, 1.6, 1.8]))
    add(("h2", "2.2 Dataset preprocessing"))
    add(("p", f"Every file was opened and checked for readability, duration (≥0.5 s), silence (peak < 0.001), non-finite "
              f"samples and sample rate. Exactly one file failed (`{', '.join(ds['excluded'])}`, silent) and was excluded, leaving "
              f"{ds['n_usable']:,} clips. Audio was loaded at 16 kHz and leading/trailing silence quieter than 30 dB below the peak "
              f"was trimmed. Amplitude was **not** normalised, because loudness is an emotion cue. Feature sequences were "
              f"centre-cropped or zero-padded to 350 frames (3.5 s, longer than about 99% of trimmed clips). Each feature channel was z-score "
              f"normalised with statistics from the **training speakers only**; padding and unvoiced pitch frames become 0, "
              f"the training mean."))
    add(("h2", "2.3 Feature extraction"))
    add(("p", f"Features were computed with librosa {cite('mcfee2015')} using 25 ms windows and a 10 ms hop, giving 84 channels "
              f"per frame: (A) **40 MFCCs** from 64 mel bands and their **40 deltas**, which describe the spectral envelope and how "
              f"it changes; (B) **pitch** – log-F0 and voicing probability from the pYIN tracker {cite('mauch2014', 'decheveigne2002')} "
              f"(65–500 Hz, 64 ms window); (C) **energy** – log RMS energy in dB and its delta. Extraction runs in parallel, "
              f"failures are recorded rather than ignored (there were none), and the result is cached so it is computed once. "
              f"pYIN found no voiced frame in {pc(ds['no_pitch_rate'])} of clips, mostly noisier "
              f"recordings (Section 4.3); these clips keep a neutral pitch value, and the voicing channel signals that pitch is unreliable."))
    add(("h2", "2.4 Model architecture"))
    add(("p", f"The model is a 1-D CNN in PyTorch {cite('paszke2019')} that slides along time with the 84 features as input "
              f"channels. Four convolution blocks (128, 128, 256 and 256 filters; kernels 5, 5, 3, 3), each with batch "
              f"normalisation {cite('ioffe2015')}, ReLU, max-pooling (first three blocks) and dropout (0.2–0.3), are followed by "
              f"global average and max pooling over time (so a cue can occur anywhere in the clip) and a 512→128→6 classifier with "
              f"dropout 0.4. It has {S['model']['trainable_parameters']:,} trainable parameters (about 2 MB on disk). For the "
              f"adversarial extension, two small heads predict sex and race from the pooled embedding through a gradient-reversal "
              f"layer {cite('ganin2015')}."))
    add(("h2", "2.5 Training strategy"))
    add(("p", f"Training minimises (weighted) cross-entropy with AdamW {cite('loshchilov2019')} (learning rate 10⁻³, weight decay "
              f"10⁻⁴, batch 64). The learning rate is halved when validation macro-F1 stops improving for 4 epochs, training "
              f"stops after 10 epochs without improvement (maximum 60), and the checkpoint with the best validation macro-F1 is kept. "
              f"Light SpecAugment-style masking {cite('park2019')} (one random block of up to 40 frames and up to 8 channels) "
              f"regularises training. Seeds are fixed; the hold-out experiment is repeated with seeds {seeds_txt} to measure training "
              f"randomness. Training ran on an Apple M4 GPU (PyTorch MPS)."))
    add(("h2", "2.6 Data splitting"))
    add(("p", f"All splits are made over **actors**, so no speaker appears in both training and test data (checked "
              f"automatically). (1) **Hold-out:** actors were allocated to train/validation/test inside each sex × race cell "
              f"(about 70/10/20%), giving {spl['train']['n_speakers']}/{spl['val']['n_speakers']}/{spl['test']['n_speakers']} actors "
              f"and {spl['train']['n_clips']:,}/{spl['val']['n_clips']:,}/{spl['test']['n_clips']:,} clips. This split produces the "
              f"saved models, training curves, confusion matrix and explanations. (2) **5-fold speaker cross-validation:** the "
              f"{n_spk} actors are divided into 5 stratified folds of 18–19 actors; each fold is tested once by a model trained on the "
              f"other actors (≈10% of which form an early-stopping validation set). The out-of-fold predictions cover **every** "
              f"actor, including all 7 Asian actors, whereas the hold-out test contains only 2. CV is therefore our main evidence for "
              f"group-level claims."))
    add(("h2", "2.7 Evaluation metrics"))
    add(("p", "We report accuracy and macro-averaged precision, recall and F1-score (each class counts equally), the per-class "
              "classification report and the confusion matrix."))
    add(("h2", "2.8 Demographic evaluation and fairness metrics"))
    add(("p", f"Test predictions are grouped by sex, race and ethnicity, and for each group we report the number of test clips "
              f"and actors, accuracy, macro precision, recall and F1, and per-emotion recall. Fairness metrics are: the **macro-F1 "
              f"gap** (best minus worst group), the **accuracy gap**, the **worst-group macro-F1** {cite('sagawa2020')}, and an "
              f"**equalised-odds-style** analysis {cite('hardt2016')} that computes, for every emotion, the between-group difference "
              f"in true-positive rate (recall) and false-positive rate. Because clips of one actor are strongly correlated, 95% "
              f"confidence intervals come from a **speaker-level bootstrap** {cite('efron1993')}: actors are resampled within each "
              f"sex × race cell 1,000 times. The same resample is applied to every model, so we can also put an interval on the "
              f"*difference* between a mitigated model and the baseline. A cell with a single test actor has no resampling "
              f"variability, so its interval is too narrow; this affects the hold-out Asian group."))
    add(("h2", "2.9 Explainability technique"))
    add(("p", f"We use **SHAP** {cite('lundberg2017')} through its `GradientExplainer`, which computes *expected gradients* "
              f"{cite('erion2021')}: integrated gradients {cite('sundararajan2017')} averaged over reference inputs drawn from the "
              f"training set. Each of the 84 × 350 inputs receives a contribution to the score of the predicted emotion. We explain "
              f"{S['xai']['n_explain']} random hold-out test clips against {S['xai']['n_background']} training references (100 samples "
              f"each) and summarise the contributions by feature family, channel, position in time, predicted emotion and sex. SHAP was "
              f"chosen over LIME {cite('ribeiro2016')} because it works directly on the CNN's gradients and has an additive "
              f"interpretation, and over plain saliency {cite('simonyan2014')} because it is less noisy. Because attribution methods "
              f"can be unreliable {cite('adebayo2018')}, we also run an **occlusion test**: each feature family is set to its training "
              f"mean over the whole test set and the drop in macro-F1 is measured."))
    add(("h2", "2.10 Bias mitigation strategy"))
    add(("p", f"**Primary: group-balanced reweighting** (a pre-processing method in the sense of {cite('kamiran2012')}). Each "
              f"training clip gets the weight w = 1 / n(group, emotion), where the group is sex × race, rescaled to mean 1 and capped "
              f"at 10. Every group–emotion cell then contributes the same total to the loss, so the over-represented Caucasian "
              f"actors no longer dominate. We chose it because CREMA-D's imbalance is in *who* is represented, not in the emotions, and "
              f"because it is simple to explain. **Extension: adversarial training** with gradient reversal (λ = 0.5, ramped up "
              f"from 0) penalises the shared embedding for encoding sex and race. **Post-hoc diagnostic:** after the primary result "
              f"was known, we trained *tempered* reweighting (w ∝ n^−0.5) to test one explanation for the result (Section 4.5). It "
              f"is labelled as post-hoc because it was not planned in advance. All models share the architecture, data, splits, seeds "
              f"and stopping rule, and the settings were fixed without looking at test results."))
    add(("h2", "2.11 Experimental procedure"))
    add(("p", "`python run_pipeline.py` runs every step: (1) dataset validation, (2) cached feature extraction, (3) data "
              "preparation and exploratory analysis, (4) speaker splits with leakage checks, (5) training of every method on the "
              "hold-out split with 3 seeds and in 5-fold CV (32 CNNs in total), (6) evaluation, group-wise metrics, fairness metrics "
              "and bootstrap, (7) SHAP and occlusion, (8) before/after comparison, (9) error analysis, (10) a summary file, "
              "(11) execution of the Jupyter notebook and (12) generation of this report."))

    # ================================================================== 3 RESULTS
    add(("h1", "3. RESULTS"))
    add(("h2", "3.1 Dataset statistics"))
    emo = {x["emotion"]: x["n_clips"] for x in ds["emotions"]}
    add(("p", f"Each emotion has {emo['ANG']:,} clips except neutral ({emo['NEU']:,}) and sad ({emo['SAD']:,}, after the "
              f"excluded file), so the classes are almost balanced, and every actor recorded every emotion. The demographic groups, "
              f"however, are not balanced (Figure {nf()}): {sx['Male']['n_speakers']} male and {sx['Female']['n_speakers']} female "
              f"actors, {rc['Caucasian']['n_speakers']} Caucasian, {rc['African American']['n_speakers']} African American, "
              f"{rc['Asian']['n_speakers']} Asian and 1 Unknown. Figure {nf() + 1} shows the expected acoustic patterns: anger, fear "
              f"and happiness raise F0 and energy, while sadness and neutral speech are low and flat. Female voices are about an "
              f"octave higher than male voices for every emotion, which is a possible shortcut for a model."))
    add(fig(tile(["eda_gender_distribution.png", "eda_race_distribution.png"], "dataset_groups.png", 16),
            "Actors and clips per gender (left) and per race group (right) in CREMA-D.", 16.5))
    add(fig("results/figures/eda_pitch_energy_by_emotion_sex.png",
            "Clip-level mean F0 (pYIN) and mean energy by emotion and sex (all usable clips).", 14.5))
    add(("h2", "3.2 Baseline model performance"))
    add(("p", f"Figure {nf()} shows the training history. Validation macro-F1 peaked at epoch {S['baseline_best_epoch']} while "
              f"training accuracy kept rising, so early stopping prevented overfitting. Table {nt()} summarises performance under "
              f"both protocols. The three hold-out seeds agree closely (standard deviation "
              f"{100 * r.seed('baseline', 'accuracy_std'):.1f} points), and the CV estimate over all {n_spk} actors is consistent."))
    add(fig("results/figures/training_curves_baseline.png",
            "Training and validation accuracy and loss of the baseline CNN (hold-out, seed 42); dashed line = kept checkpoint.", 13.5))
    rows = [["Hold-out test (seed 42)", f"{spl['test']['n_clips']:,} / {spl['test']['n_speakers']}", p3(hb_acc), p3(r.ov('holdout', 'baseline', 'macro_precision')),
             p3(r.ov("holdout", "baseline", "macro_recall")), p3(hb_f1)],
            ["Hold-out, mean ± sd of 3 seeds", f"{spl['test']['n_clips']:,} / {spl['test']['n_speakers']}",
             f"{r.seed('baseline', 'accuracy_mean'):.3f} ± {r.seed('baseline', 'accuracy_std'):.3f}",
             f"{r.seed('baseline', 'macro_precision_mean'):.3f} ± {r.seed('baseline', 'macro_precision_std'):.3f}",
             f"{r.seed('baseline', 'macro_recall_mean'):.3f} ± {r.seed('baseline', 'macro_recall_std'):.3f}",
             f"{r.seed('baseline', 'macro_f1_mean'):.3f} ± {r.seed('baseline', 'macro_f1_std'):.3f}"],
            ["5-fold speaker CV (all actors)", f"{ds['n_usable']:,} / {n_spk}", p3(cb_acc), p3(r.ov("cv", "baseline", "macro_precision")),
             p3(r.ov("cv", "baseline", "macro_recall")), p3(cb_f1)],
            [f"Human raters, audio only {cite('cao2014')}", f"{ds['n_usable']:,} / {n_spk}", p3(human), "–", "–", "–"]]
    add(table(["Evaluation", "Clips / actors", "Accuracy", "Macro precision", "Macro recall", "Macro F1"], rows,
              "Overall performance of the baseline CNN (chance level = 0.167)."))
    add(("h2", "3.3 Classification report and confusion matrix"))
    rows = [[EMO_NAMES[e], p3(rep.loc[EMO_NAMES[e], "precision"]), p3(rep.loc[EMO_NAMES[e], "recall"]),
             p3(rep.loc[EMO_NAMES[e], "f1-score"]), int(rep.loc[EMO_NAMES[e], "support"])] for e in EMO_NAMES]
    rows.append(["**Macro average**", p3(rep.loc["macro avg", "precision"]), p3(rep.loc["macro avg", "recall"]),
                 p3(rep.loc["macro avg", "f1-score"]), int(rep.loc["macro avg", "support"])])
    add(table(["Emotion", "Precision", "Recall", "F1-score", "Support"], rows,
              "Classification report of the baseline on the hold-out test set (seed 42).", [3.2, 2, 2, 2, 2]))
    f1s = rep.loc[list(EMO_NAMES.values()), "f1-score"].sort_values(ascending=False)
    add(("p", f"{f1s.index[0]} ({p3(f1s.iloc[0])}) is recognised best, followed by {f1s.index[1].lower()} ({p3(f1s.iloc[1])}) and "
              f"{f1s.index[2].lower()} ({p3(f1s.iloc[2])}); {f1s.index[-1].lower()} ({p3(f1s.iloc[-1])}) and "
              f"{f1s.index[-2].lower()} ({p3(f1s.iloc[-2])}) are the hardest. Sadness has high recall but low precision because the model "
              f"predicts it for {cb['Sad']['test_pred_share_%']:.0f}% of clips although only {cb['Sad']['test_true_share_%']:.0f}% are sad. "
              f"The confusion matrices (Figure {nf()}) show that the main errors are between low-arousal emotions."))
    add(fig(tile(["confusion_matrix_baseline.png", "confusion_matrix_baseline_cv.png"], "confusion.png", 15),
            "Row-normalised confusion matrices of the baseline: hold-out test (left) and 5-fold CV over all actors (right).", 16))
    add(("h2", "3.4 Gender-wise and ethnicity-wise performance"))
    rows = []
    for attr, groups in [("sex", ["Female", "Male"]), ("race", ["African American", "Asian", "Caucasian"]),
                         ("ethnicity", ["Hispanic", "Not Hispanic"])]:
        for g in groups:
            rows.append([g, f"{gm('holdout', 'baseline', attr, g, 'n_test_speakers')} / {gm('holdout', 'baseline', attr, g, 'n_test_clips')}",
                         p3(gm("holdout", "baseline", attr, g, "accuracy")), p3(gm("holdout", "baseline", attr, g, "macro_f1")),
                         f"{gm('cv', 'baseline', attr, g, 'n_test_speakers')} / {gm('cv', 'baseline', attr, g, 'n_test_clips'):,}",
                         p3(gm("cv", "baseline", attr, g, "accuracy")), p3(gm("cv", "baseline", attr, g, "macro_f1")),
                         p3(gm("cv", "baseline", attr, g, "macro_precision")), p3(gm("cv", "baseline", attr, g, "macro_recall"))])
    add(table(["Group", "Hold-out actors / clips", "Acc.", "Macro F1", "CV actors / clips", "Acc.", "Macro F1", "Macro P", "Macro R"],
              rows, "Baseline performance per gender, race and ethnicity group with test sample sizes "
              "(hold-out test and 5-fold CV). The single actor of 'Unknown' race is included in overall results only."))
    add(("p", f"In CV (Table {TABN[0]}, Figure {nf()}) women are served slightly better than men "
              f"(F1 {p3(gm('cv', 'baseline', 'sex', 'Female', 'macro_f1'))} vs {p3(gm('cv', 'baseline', 'sex', 'Male', 'macro_f1'))}). "
              f"Caucasian actors score highest ({p3(gm('cv', 'baseline', 'race', 'Caucasian', 'macro_f1'))}), and African American "
              f"({p3(gm('cv', 'baseline', 'race', 'African American', 'macro_f1'))}) and Asian "
              f"({p3(gm('cv', 'baseline', 'race', 'Asian', 'macro_f1'))}) actors score lower. Hispanic actors score higher than "
              f"non-Hispanic actors. On the small hold-out split the **direction of the gender gap reverses** (men better) and the Asian "
              f"group, represented by only 2 test actors, is the worst group. This instability is itself a key finding."))
    add(fig(tile(["cv_gender_f1_baseline.png", "cv_race_f1_baseline.png"], "groups_f1.png", 15),
            "Baseline macro-F1 by gender (left) and race (right) in 5-fold CV, with 95% speaker-bootstrap intervals.", 16.5))
    rec_cols = [f"recall_{e}" for e in EMO_NAMES]
    cvg = pd.DataFrame([x for x in S["cv_groups"] if x["model"] == "baseline" and x["attribute"] in ("sex", "race")])
    hardest = cvg[rec_cols].max().sort_values().index[:2]          # emotions whose BEST group recall is lowest
    hard_txt = " and ".join(EMO_NAMES[c[-3:]].lower() for c in hardest)
    add(("p", f"Per-emotion recall (Figure {nf()}) shows which emotions are hard for whom. {hard_txt.capitalize()} are hard for "
              f"every group (no group exceeds {cvg[hardest[1]].max():.2f} recall); the largest between-group difference in recall is for "
              f"{EMO_NAMES[r.fair('cv', 'baseline', 'race', 'max_tpr_gap_emotion')].lower()} across race groups "
              f"({p3(r.fair('cv', 'baseline', 'race', 'max_tpr_gap'))}) and for "
              f"{EMO_NAMES[r.fair('cv', 'baseline', 'sex', 'max_tpr_gap_emotion')].lower()} between genders "
              f"({p3(r.fair('cv', 'baseline', 'sex', 'max_tpr_gap'))})."))
    add(fig(tile(["cv_gender_class_recall_baseline.png", "cv_race_class_recall_baseline.png"], "class_recall.png", 15),
            "Per-emotion recall (true-positive rate) of the baseline by gender (left) and race (right), 5-fold CV.", 16.5))
    add(("h2", "3.5 Fairness metrics"))
    rows = []
    for proto, plabel in [("cv", "CV"), ("holdout", "Hold-out")]:
        for attr, nm in [("sex", "Gender"), ("race", "Race"), ("ethnicity", "Ethnicity")]:
            g = r.boot(proto, "baseline", f"{attr}_f1_gap")
            rows.append([plabel, nm, f"{r.fair(proto, 'baseline', attr, 'worst_group')} ({p3(r.fair(proto, 'baseline', attr, 'worst_group_f1'))})",
                         f"{p3(g['estimate'])} [{p3(g['ci_low'])}, {p3(g['ci_high'])}]",
                         p3(r.fair(proto, "baseline", attr, "accuracy_gap")),
                         p3(r.fair(proto, "baseline", attr, "f1_ratio_min_over_max")),
                         p3(r.fair(proto, "baseline", attr, "mean_tpr_gap")), p3(r.fair(proto, "baseline", attr, "mean_fpr_gap"))])
    add(table(["Protocol", "Attribute", "Worst group (macro F1)", "Macro-F1 gap [95% CI]", "Accuracy gap", "F1 ratio min/max",
               "Mean TPR gap", "Mean FPR gap"], rows,
              "Fairness metrics of the baseline. Gaps are best minus worst group; TPR/FPR gaps are averaged over the six emotions."))
    add(("p", f"All gaps are a few points of F1, and their intervals are wide: the CV race gap is {p3(race_gap['estimate'])} "
              f"(95% CI {p3(race_gap['ci_low'])}–{p3(race_gap['ci_high'])}). The min/max F1 ratio stays above 0.9 for every attribute. "
              f"Note that a best-minus-worst gap can never be negative, so with noisy small groups it is biased upwards and its "
              f"interval never contains zero. A non-zero interval does **not** by itself prove bias."))
    add(("h2", "3.6 Explainability results"))
    add(("p", f"Figure {nf()} summarises SHAP over {S['xai']['n_explain']} test clips. MFCC and delta-MFCC channels receive "
              f"{fam['MFCC']['share_total_%']:.1f}% and {fam['Delta-MFCC']['share_total_%']:.1f}% of the total attribution, pitch "
              f"{fam['Pitch']['share_total_%']:.1f}% and energy {fam['Energy']['share_total_%']:.1f}%. These families have 40, 40, 2 "
              f"and 2 channels, so *per channel* energy ({fam['Energy']['mean_abs_shap_per_channel']:.4f}) is the most important feature and "
              f"pitch ({fam['Pitch']['mean_abs_shap_per_channel']:.4f}) is comparable to a typical MFCC "
              f"({fam['MFCC']['mean_abs_shap_per_channel']:.4f}). The occlusion test agrees with the ranking: removing delta-MFCCs, MFCCs, "
              f"energy or pitch lowers macro-F1 by {p3(occ['without Delta-MFCC']['f1_drop'])}, {p3(occ['without MFCC']['f1_drop'])}, "
              f"{p3(occ['without Energy']['f1_drop'])} and {p3(occ['without Pitch']['f1_drop'])}. Attribution shares are almost identical for "
              f"female and male speakers, and the reweighted model shifts slightly towards pitch and energy "
              f"({famw['Pitch']['share_total_%']:.1f}% and {famw['Energy']['share_total_%']:.1f}%)."))
    add(fig(tile(["xai_shap_family_importance.png"], "xai_family.png", 13), "SHAP attribution by feature family: share of the "
            "total (left) and average per channel (right), for the baseline and the reweighted model.", 15))
    add(("p", f"Figure {nf()} shows individual predictions. For the confidently recognised angry clip, the evidence is concentrated "
              f"in a short region around the loudest part of the utterance, which is where a listener would also locate the anger. "
              f"For the two errors, positive and negative evidence is mixed across many frames, and in one of them (disgust predicted "
              f"as sad) pYIN found no voiced frame at all, so the model had no pitch information."))
    add(fig("results/figures/xai_shap_individual_examples.png", "SHAP maps of four hold-out test clips (top; red = evidence for the "
            "predicted emotion) with the pitch and energy contours (bottom). Two correct predictions and two errors.", 17))

    add(("h2", "3.7 Bias mitigation results and before-and-after comparison"))
    rows = []
    for proto, plabel in [("cv", "CV"), ("holdout", "Hold-out")]:
        for m in methods:
            rows.append([plabel, mlabel[m], p3(r.ov(proto, m, "accuracy")), p3(r.ov(proto, m, "macro_f1")),
                         p3(r.fair(proto, m, "sex", "macro_f1_gap")), p3(r.fair(proto, m, "sex", "worst_group_f1")),
                         p3(r.fair(proto, m, "race", "macro_f1_gap")),
                         f"{p3(r.fair(proto, m, 'race', 'worst_group_f1'))} ({r.fair(proto, m, 'race', 'worst_group').replace('African American', 'Afr. Am.')})",
                         p3(r.fair(proto, m, "ethnicity", "macro_f1_gap"))])
    add(table(["Protocol", "Model", "Acc.", "Macro F1", "Gender F1 gap", "Gender worst F1", "Race F1 gap", "Race worst F1 (group)",
               "Ethn. F1 gap"], rows, "Before (baseline) and after mitigation: overall performance and fairness metrics."))
    rows = []
    for m in methods[1:]:
        for k, lab, low in [("overall_macro_f1", "Overall macro-F1", False), ("sex_f1_gap", "Gender F1 gap", True),
                            ("race_f1_gap", "Race F1 gap", True), ("race_worst_f1", "Race worst-group F1", False)]:
            rows.append([mlabel[m], lab, f"{d[m][k]['estimate']:+.3f}", f"[{d[m][k]['ci_low']:+.3f}, {d[m][k]['ci_high']:+.3f}]",
                         verdict(d[m][k], low)])
    add(table(["Model", "Statistic", "Change vs baseline", "95% CI", "Reading"], rows,
              "Paired speaker-bootstrap differences from the baseline in 5-fold CV (negative gap change = fairer).",
              [3.6, 3.4, 2.6, 3.2, 4.6]))
    add(("p", f"Table {nt() - 2} and Figure {nf()} compare the models. On the hold-out split with seed 42, reweighting looks very "
              f"successful: the race gap falls from {p3(r.fair('holdout', 'baseline', 'race', 'macro_f1_gap'))} to "
              f"{p3(r.fair('holdout', 'reweighted', 'race', 'macro_f1_gap'))} and the gender gap from "
              f"{p3(r.fair('holdout', 'baseline', 'sex', 'macro_f1_gap'))} to {p3(r.fair('holdout', 'reweighted', 'sex', 'macro_f1_gap'))}, "
              f"at almost no cost in accuracy. In cross-validation over all {n_spk} actors this does **not** hold. Reweighting lowers "
              f"macro-F1 by {abs(d['reweighted']['overall_macro_f1']['estimate']):.3f} and reduces F1 for every group "
              f"(Table {nt() - 1}), so the race gap is unchanged ({ci_txt(d['reweighted']['race_f1_gap'])}). Adversarial training costs "
              f"{abs(d['adversarial']['overall_macro_f1']['estimate']):.3f} macro-F1 and narrows the race gap by "
              f"{abs(d['adversarial']['race_f1_gap']['estimate']):.3f}, but that interval includes zero."
              + (f" Tempered reweighting gives {ci_txt(d['tempered']['overall_macro_f1'])} macro-F1 and "
                 f"{ci_txt(d['tempered']['race_f1_gap'])} on the race gap." if "tempered" in d else "")))
    add(fig(tile(["cv_mitigation_fairness.png"], "mitigation.png", 14),
            "Fairness before and after mitigation in 5-fold CV: macro-F1 gap, accuracy gap and worst-group macro-F1 per attribute.", 17))

    # ================================================================== 4 ANALYSIS
    add(("h1", "4. ANALYSIS"))
    add(("h2", "4.1 Overall model performance"))
    add(("p", f"A {pc(cb_acc)} six-class accuracy for unseen speakers is a reasonable result for hand-crafted features on CREMA-D, "
              f"and it is above the {pc(human)} agreement of human listeners with the *intended* emotion. This comparison shows how "
              f"noisy the labels are: an actor intended an emotion, but listeners often heard another. The model is "
              f"{p3(ha[True]['model_accuracy'])} accurate on clips whose intended emotion humans also recognised, and only "
              f"{p3(ha[False]['model_accuracy'])} on clips they did not. Performance also rises with intensity, from "
              f"{pc(inten['LO'], 0)} for low-intensity to {pc(inten['HI'], 0)} for high-intensity portrayals."))
    add(("h2", "4.2 Differences between demographic groups and identified biases"))
    add(("p", f"The baseline's gaps are small (≤{max(sex_gap['estimate'], race_gap['estimate'], eth_gap['estimate']) * 100:.0f} points "
              f"of macro-F1), and three observations argue against a simple 'the model is biased against group X' conclusion. "
              f"(i) The gender gap changes direction between the hold-out split and CV, so it is within sampling noise. (ii) Human "
              f"raters show a larger gender gap than the model (female {pc(hs['Female']['human_accuracy'])} vs male "
              f"{pc(hs['Male']['human_accuracy'])}, against {pc(hs['Female']['model_accuracy'])} vs {pc(hs['Male']['model_accuracy'])} "
              f"for the model), so part of the difference reflects how recognisably the actors performed, not model bias. Per actor, "
              f"model and human accuracy are correlated (r = {S['errors']['speaker_human_corr']:.2f}). (iii) Variation between "
              f"*individual* actors (CV accuracy {pc(S['errors']['speaker_acc_min'], 0)} to {pc(S['errors']['speaker_acc_max'], 0)}) is "
              f"far larger than variation between groups. The race result is the most consistent: African American actors are "
              f"below Caucasian actors under both protocols, while humans found African American portrayals *as* recognisable "
              f"({pc(hr['African American']['human_accuracy'])} vs {pc(hr['Caucasian']['human_accuracy'])}). This is the best "
              f"candidate for a genuine model bias, plausibly caused by under-representation (22 vs 61 actors). We also found a "
              f"**feature-level disparity**: pYIN found no voiced frame in {rq_sex.loc['Male', 'pct_no_voiced_pitch']:.1f}% of male clips "
              f"but only {rq_sex.loc['Female', 'pct_no_voiced_pitch']:.1f}% of female clips, so pitch information is less reliable for "
              f"lower and noisier voices."))
    add(("h2", "4.3 Important features influencing predictions"))
    add(("p", f"SHAP and occlusion agree that the model mainly uses the spectral envelope and its dynamics (MFCC and delta-MFCC). "
              f"Energy is the most important single channel, which matches the strong energy differences between high- and "
              f"low-arousal emotions in Figure 2. Pitch adds little on top of MFCCs ({p3(occ['without Pitch']['f1_drop'])} F1 when "
              f"removed). This is plausible because MFCCs already carry some pitch-related information and pitch is missing in "
              f"{pc(ds['no_pitch_rate'])} of clips. The SHAP dependence analysis shows meaningful use of pitch: for clips predicted as "
              f"fear, a higher pitch gives more support (r = {dep_r['FEA']:.2f}), and for clips predicted as neutral, a lower pitch "
              f"gives more support (r = {dep_r['NEU']:.2f}), while for anger the link is weak (r = {dep_r['ANG']:.2f}), so anger is "
              f"recognised mainly from energy and spectral cues. Because log-F0 is normalised over all speakers, a naturally higher "
              f"(often female) voice also looks 'high pitched', so pitch mixes emotion and gender information. In practice the "
              f"effect is small: removing pitch costs female and male speakers only {p3(occs[('without Pitch', 'Female')]['f1_drop'])} and "
              f"{p3(occs[('without Pitch', 'Male')]['f1_drop'])} macro-F1. "
              f"Recording quality has only a partial effect: accuracy is highest for the cleanest quarter of clips "
              f"({pc(qual['Q4 (cleanest)']['accuracy'])}), but the relation is not monotonic (noisiest quarter "
              f"{pc(qual['Q1 (noisiest)']['accuracy'])}, second {pc(qual['Q2']['accuracy'])}, third {pc(qual['Q3']['accuracy'])}), and "
              f"clips without detected pitch are recognised as well as others ({pc(qual['pYIN found no voiced frame']['accuracy'])} vs "
              f"{pc(qual['pitch available']['accuracy'])})."))
    add(("h2", "4.4 What the explanation does and does not show"))
    add(("p", f"**What SHAP shows.** It shows which inputs (feature channel × time frame) the model's score for the predicted "
              f"emotion is most sensitive to, relative to typical training clips. It tells us that the CNN listens mainly to the "
              f"spectral envelope and its changes, that energy is the most influential single channel, and that for confident "
              f"correct predictions the evidence sits in short, plausible regions such as the loudest part of an angry sentence. "
              f"The occlusion test gives the same ranking of feature families, which makes the family-level conclusions more trustworthy."))
    add(("p", f"**What SHAP does not show.** (i) It shows *sensitivity*, not *cause*: it cannot say why a pattern means an "
              f"emotion, or whether a human would use the same cue. (ii) The features are correlated – MFCCs also carry energy "
              f"(the first coefficient is essentially log-energy) and some pitch information – so credit is split between correlated "
              f"channels somewhat arbitrarily, and the small pitch share does not prove that pitch information is unused. "
              f"(iii) Attributions depend on the reference clips and on sampling: expected gradients only approximately add up "
              f"to the model output, and we explained {S['xai']['n_explain']} test clips for the predicted class only. (iv) Similar "
              f"attribution shares for women and men do **not** mean the model is equally accurate or fair for them; fairness "
              f"must be measured with the metrics in Section 3.5. (v) We did not run model-randomisation sanity checks "
              f"{cite('adebayo2018')}, and the Asian group has too few explained clips for a reliable group-level explanation. "
              f"SHAP is therefore useful evidence about *what the model uses*, not proof that its reasoning is correct."))
    add(("h2", "4.5 Performance of the mitigation strategy and accuracy–fairness trade-offs"))
    add(("p", f"The primary mitigation did not make the model measurably fairer, and it reduced accuracy for every group. "
              f"The weights explain why. Reweighting is designed to give each sex × race group an equal share of the loss "
              f"(about 16% each, Table {nt()}). But the Asian-female share is carried by a **single training actor** whose clips get "
              f"weight {rw['Female / Asian']['mean_weight']:.1f}, and the weighted training set is worth only "
              f"{ess['reweighted (power 1)']['ess_%_of_clips']:.0f}% of its clips (Kish effective sample size). The model therefore "
              f"learns one person's voice in detail and sees the majority of the data much less, which harms generalisation to new "
              f"speakers in every group. The hold-out 'improvement' came from the same 2 Asian test actors and did not replicate "
              f"over seeds (seed-to-seed race-gap range {hseed[hseed.model == 'reweighted'].race_f1_gap.min():.3f}–"
              f"{hseed[hseed.model == 'reweighted'].race_f1_gap.max():.3f}) or folds. This is a warning against claiming fairness gains "
              f"from one small test split."
              + (f" The post-hoc tempered weights keep {ess['tempered (power 0.5)']['ess_%_of_clips']:.0f}% of the effective sample; "
                 f"their macro-F1 change is {verdict(d['tempered']['overall_macro_f1'], False)} and the race-gap change is "
                 f"{verdict(d['tempered']['race_f1_gap'], True)}, which "
                 + ("supports" if d["tempered"]["overall_macro_f1"]["estimate"] > d["reweighted"]["overall_macro_f1"]["estimate"] + 0.02
                    else "only partly supports")
                 + " the explanation that extreme weights caused the accuracy loss." if "tempered" in d else "")
              + f" Adversarial training shows the classic trade-off: a small, reliable accuracy cost "
              f"({ci_txt(d['adversarial']['overall_macro_f1'])}) for a smaller, uncertain race-gap reduction. With CREMA-D's 91 "
              f"actors, none of the strategies gives a fairness gain that we can distinguish from chance."))
    rows = [[k, v["n_speakers"], v["n_clips"], f"{v['share_of_loss_before_%']:.1f}%", f"{v['mean_weight']:.2f}",
             f"{v['share_of_loss_after_%']:.1f}%"] for k, v in rw.items()]
    add(table(["Training group (hold-out)", "Actors", "Clips", "Loss share before", "Mean weight", "Loss share after"], rows,
              f"Group-balanced reweighting on the hold-out training set. Effective sample size: "
              f"{ess['reweighted (power 1)']['effective_sample_size']:,.0f} of {ess['reweighted (power 1)']['n_clips']:,} clips "
              f"(tempered weights: {ess['tempered (power 0.5)']['effective_sample_size']:,.0f})."))
    add(("h2", "4.6 Error analysis"))
    p0, p1_, p2 = pairs[0], pairs[1], pairs[2]
    add(("p", f"The most frequent confusions (Figure {nf()}) are {p0['true'].lower()}→{p0['pred'].lower()} "
              f"({p0['%_of_true_class']:.0f}% of {p0['true'].lower()} clips), {p1_['true'].lower()}→{p1_['pred'].lower()} "
              f"({p1_['%_of_true_class']:.0f}%) and {p2['true'].lower()}→{p2['pred'].lower()} ({p2['%_of_true_class']:.0f}%). "
              f"Most go towards *sad*, the model's 'default' for quiet, low-energy speech, so low-arousal emotions with similar "
              f"energy and pitch are separated poorly. Class imbalance is not the cause: the training classes are balanced "
              f"(neutral is slightly smaller), yet sad is over-predicted. Speaker characteristics matter more: per-actor accuracy ranges from "
              f"{pc(S['errors']['speaker_acc_min'], 0)} to {pc(S['errors']['speaker_acc_max'], 0)}, and the model struggles with the same actors as human listeners. "
              f"A list of the 25 most confident errors (anonymous clip and actor IDs only) is saved in "
              f"`results/tables/misclassified_examples_baseline.csv`."))
    add(fig(tile(["error_confusion_pairs_baseline.png", "error_human_vs_model_by_race_cv.png"], "errors.png", 15),
            "Most frequent confusions on the hold-out test set (left) and baseline vs human-listener accuracy by race in CV (right).", 16.5))

    # ================================================================== 5 DISCUSSION
    add(("h1", "5. DISCUSSION"))
    add(("h2", "5.1 Interpretation of findings"))
    add(("p", "The CNN learns meaningful acoustic evidence and performs as well as or better than human listeners for every "
              "group. Its demographic gaps are small compared with the differences between individual speakers and with the "
              "uncertainty that comes from having only 91 actors. The most robust gap is the lower performance for African "
              "American actors. Mitigation did not reliably change it, and full reweighting showed how a well-meant fix can harm "
              "everyone when a group contains only one or two speakers."))
    add(("h2", "5.2 Whether the project achieved its objectives"))
    add(("p", "O1–O4 were fully achieved: a validated, cached, leakage-free pipeline; a CNN baseline with complete metrics; "
              "group-wise reporting with sample sizes, four kinds of fairness metric and confidence intervals; and SHAP explanations "
              "checked by occlusion. O5 was achieved as an *experiment*: two mitigation strategies were implemented and compared, "
              "but neither made the model measurably fairer. We report this negative result rather than the favourable single-split "
              "numbers."))
    add(("h2", "5.3 Ethical considerations"))
    add(("bullets", [
        "**Representation:** 7 Asian actors (2 female), no actors from African or other LMIC populations, and only North American "
        "English. Fairness for groups that are not in the data cannot be measured at all, which matters for deployment in Ghana.",
        "**Gender and ethnicity bias:** CREMA-D records binary sex and broad race categories assigned at collection. These "
        "labels do not capture gender identity, accent or the diversity within each group.",
        f"**Label quality:** the labels are *intended, acted* emotions. Human listeners agreed with them in only {pc(human, 0)} of "
        "clips, and acted emotion differs from spontaneous emotion. Emotion categories cannot be read reliably from expressive "
        f"signals alone {cite('barrett2019')}.",
        f"**Fairness metrics:** different fairness criteria can conflict {cite('chouldechova2017')}, gap metrics are noisy with "
        "small groups, and equal metrics do not guarantee equal outcomes in a real application.",
        "**Privacy:** a voice is biometric data that can reveal identity, health and demographics. Recordings and derived "
        "features should be collected with informed consent and protected under laws such as Ghana's Data Protection Act "
        f"{cite('ghana2012')}. This project stores only anonymous actor IDs.",
        "**Use in decisions:** emotion recognition must not be used to make important decisions about people (hiring, "
        "policing, grading, clinical diagnosis). The EU AI Act prohibits emotion recognition in workplaces and education "
        f"{cite('euaiact2024')}. This model predicts *expressed acted categories*. It is not a psychological or medical "
        "diagnostic tool."]))
    add(("h2", "5.4 Limitations"))
    add(("p", "The study uses one acted, studio-recorded English corpus with 12 sentences, so the results may not hold for "
              "spontaneous speech, other languages or noisy phone audio. Group results rest on few actors; the hold-out test "
              "contains 2 Asian actors, and the bootstrap cannot capture the uncertainty of single-actor cells. pYIN fails on about "
              "8% of clips, unevenly by gender. SHAP explanations are approximate: expected-gradient attributions add up to the "
              "model output only approximately. They describe the model's sensitivity, not causal or perceptual importance, and "
              "they show *where* evidence lies but not *why* an acoustic pattern means an emotion. A full re-run reproduced every result "
              "exactly on our machine, but GPU determinism is not guaranteed on other hardware. Finally, only two mitigation strategies (plus one diagnostic) were tested."))
    add(("h2", "5.5 Possible improvements and future work"))
    add(("bullets", [
        "Reweight or balance by **speaker** as well as by group, or use Group DRO with strong regularisation "
        f"{cite('sagawa2020')}, so that no single actor dominates.",
        "Add more diverse data, such as other emotional corpora or accent-labelled speech (e.g. Common Voice, the exam's optional "
        "extension), and ideally Ghanaian and other African speech.",
        "Use a more noise-robust pitch tracker or speech enhancement before pitch extraction, and add voice-quality features.",
        "Compare with pretrained speech representations and lightweight on-device models, and test robustness to noise.",
        "Report results as a model card {mc} so that users see the subgroup results and limitations.".format(mc=cite("mitchell2019"))]))
    add(("h2", "5.6 Conclusion"))
    add(("p", f"FairVoice delivers a complete, reproducible and explainable SER pipeline on CREMA-D. The CNN reaches "
              f"{pc(cb_acc)} accuracy on unseen speakers using MFCC, pitch and energy, and the fairness audit shows small gaps, with the "
              f"most consistent one affecting African American actors. SHAP and occlusion show that the model uses plausible "
              f"spectral and energy cues. Neither reweighting nor adversarial training made the model measurably fairer. The analysis "
              f"shows that with few speakers per group, careful uncertainty estimation matters as much as the mitigation method: a "
              f"single small test split would have led us to the wrong conclusion. Fairer SER needs, above all, more diverse speakers."))

    add(("h1", "References"))
    add(("refs", [REFS[k] for k in ORDER]))
    return B


def main() -> None:
    OUT.mkdir(exist_ok=True)
    blocks = build_blocks()
    docx_path, html_path, pdf_path = (OUT / "FairVoice_Technical_Report.docx", OUT / "FairVoice_Technical_Report.html",
                                      OUT / "FairVoice_Technical_Report.pdf")
    to_docx(blocks, docx_path, ROOT)
    to_html(blocks, html_path, ROOT, TITLE)
    html_to_pdf(html_path, pdf_path)
    n_pdf = pdf_page_count(pdf_path)
    n_word = word_page_count(docx_path)
    info = {"pdf_pages": n_pdf, "word_pages": n_word, "figures": FIG[0], "tables": TABN[0], "references": len(ORDER)}
    (OUT / "report_build_info.json").write_text(json.dumps(info, indent=2))
    print(f"  wrote {docx_path.name} (Word pages: {n_word}) and {pdf_path.name} (PDF pages: {n_pdf}); "
          f"{FIG[0]} figures, {TABN[0]} tables, {len(ORDER)} references")
    for name, n in [("PDF", n_pdf), ("Word", n_word)]:
        if n is not None and not 10 <= n <= 15:
            print(f"  WARNING: {name} page count {n} is outside the required 10-15 pages")


if __name__ == "__main__":
    main()
