"""FairVoice - single command that regenerates every artefact of the project.

    python run_pipeline.py                # full run (features are cached after the first run)
    python run_pipeline.py --reuse-models # skip re-training if saved models/predictions exist
    python run_pipeline.py --skip-docs    # do not rebuild the notebook and report
    python run_pipeline.py --force-features

Stages
  1  dataset validation            7  explainability (SHAP + occlusion)
  2  feature extraction (cached)   8  bias-mitigation comparison (hold-out + 5-fold CV)
  3  data preparation + EDA        9  error analysis
  4  speaker-independent splits   10  summary.json
  5  training (baseline, mitigated, extension) x seeds   11  notebook execution
  6  evaluation + fairness metrics                        12  technical report (Word + PDF)
                                                          13  README results section
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src import config as C
from src import data_loader, error_analysis as EA, evaluation as EV, explainability as XAI, fairness as F
from src import feature_extraction as FE, mitigation, preprocessing as PP, visualisation as V
from src.experiment import holdout_indices, load_dataset, run_cv, run_holdout
from src.training import load_model, predict_proba

METHODS = ["baseline", "reweighted", "adversarial", "tempered"]
T0 = time.time()


def stage(n: int, title: str) -> None:
    print(f"\n{'=' * 78}\n[Stage {n:2d}] {title}   (elapsed {(time.time() - T0) / 60:.1f} min)\n{'=' * 78}", flush=True)


def tab(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_csv(C.TABLE_DIR / name, index=False)
    return df


# --------------------------------------------------------------------------- stages
def validate_dataset() -> pd.DataFrame:
    stage(1, "Dataset validation")
    try:
        data_loader.check_dataset()
    except data_loader.DatasetMissingError as e:
        print(e)
        sys.exit(1)
    man = data_loader.build_manifest(validate=True)
    man.to_csv(C.MANIFEST_CSV, index=False)
    issues = man[(man["issue"].fillna("") != "") | ~man["readable"] | ~man["valid_label"] | ~man["valid_demo"]]
    tab(issues[["file_id", "speaker_id", "emotion", "duration_s", "peak", "issue"]], "data_quality_issues.csv")
    print(f"  {len(man)} audio files, {man.speaker_id.nunique()} actors; files with problems: {len(issues)}")
    for _, r in issues.iterrows():
        print(f"    - {r.file_id}: {r.issue}")
    return man


def extract_features(man: pd.DataFrame, force: bool) -> None:
    stage(2, "Feature extraction: 40 MFCC + 40 delta-MFCC + pitch (pYIN) + energy, 10 ms frames")
    FE.build_feature_cache(man, force=force)


def data_preparation() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    stage(3, "Data preparation and exploratory analysis")
    X, meta = load_dataset()
    man = pd.read_csv(C.MANIFEST_CSV).merge(pd.read_csv(C.FEATURE_INFO_CSV), on="file_id")
    excluded = man[~man.file_id.isin(meta.file_id)]
    tab(excluded[["file_id", "issue", "extraction_ok", "extraction_error"]], "excluded_clips.csv")
    print(f"  usable clips: {len(meta)} / {len(man)} (excluded {len(excluded)}: {', '.join(excluded.file_id)})")
    # --- tables
    emo = meta["emotion"].value_counts().reindex(C.EMOTIONS).rename("n_clips").reset_index()
    emo["emotion_name"] = emo["emotion"].map(C.EMOTION_NAMES)
    emo["percent"] = 100 * emo["n_clips"] / emo["n_clips"].sum()
    tab(emo, "dataset_emotion_counts.csv")
    demo = (meta.groupby(["sex", "race"]).agg(n_speakers=("speaker_id", "nunique"), n_clips=("file_id", "size"))
            .reset_index())
    tab(demo, "dataset_sex_by_race.csv")
    for col in ["sex", "race", "ethnicity"]:
        t = meta.groupby(col).agg(n_speakers=("speaker_id", "nunique"), n_clips=("file_id", "size")).reset_index()
        t["percent_of_clips"] = 100 * t["n_clips"] / t["n_clips"].sum()
        tab(t, f"dataset_{col}_counts.csv")
        tab(pd.crosstab(meta[col], meta["emotion"]).reset_index(), f"dataset_emotion_by_{col}.csv")
    tab(meta.groupby(["sex", "emotion"])[["mean_f0_hz", "mean_energy_db", "voiced_fraction", "trimmed_duration_s"]]
        .mean().round(3).reset_index(), "dataset_prosody_by_sex_emotion.csv")
    tab(meta.groupby("intensity").size().rename("n_clips").reset_index(), "dataset_intensity_counts.csv")
    # --- recording-quality check: is pitch missing / is the recording noisier for some groups?
    for col in ["sex", "race", "ethnicity"]:
        q = meta.groupby(col).agg(n_clips=("file_id", "size"),
                                  pct_no_voiced_pitch=("no_voiced_pitch", lambda s: 100 * s.mean()),
                                  median_energy_range_db=("energy_range_db", "median"),
                                  mean_voiced_fraction=("voiced_fraction", "mean")).reset_index()
        tab(q.round(3), f"dataset_recording_quality_by_{col}.csv")
    print(f"  clips where pYIN found no voiced frame: {meta.no_voiced_pitch.sum()} "
          f"({100 * meta.no_voiced_pitch.mean():.1f}%); median energy range {meta.energy_range_db.median():.1f} dB")
    # --- figures
    V.plot_emotion_distribution(meta)
    V.plot_gender_distribution(meta)
    V.plot_race_distribution(meta)
    V.plot_ethnicity_distribution(meta)
    V.plot_emotion_by(meta, "sex", C.SEX_GROUPS, "eda_emotion_by_gender.png", "Emotion distribution by gender")
    V.plot_emotion_by(meta, "race", C.RACE_GROUPS + ["Unknown"], "eda_emotion_by_race.png",
                      "Emotion distribution by race (ethnicity group)")
    V.plot_emotion_by(meta, "ethnicity", C.ETHNICITY_GROUPS, "eda_emotion_by_ethnicity.png",
                      "Emotion distribution by ethnicity (Hispanic / Not Hispanic)")
    V.plot_prosody_eda(meta)
    V.plot_duration(meta)
    ex = meta[(meta.file_id == "1001_DFA_ANG_XX")].index
    i = int(ex[0]) if len(ex) else 0
    V.plot_feature_example(np.asarray(X[meta.loc[i, "row"]], dtype=np.float32), int(meta.loc[i, "n_frames"]),
                           f"Extracted features for clip {meta.loc[i, 'file_id']} (anger)")
    return X, meta, man


def make_splits(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stage(4, "Speaker-independent splits (hold-out + 5-fold speaker cross-validation)")
    hold = PP.holdout_split(meta)
    folds = PP.cv_folds(meta)
    spl = hold.merge(folds[["speaker_id", "fold"]], on="speaker_id")
    spl.to_csv(C.SPLITS_CSV, index=False)
    m = meta.merge(spl[["speaker_id", "split", "fold"]], on="speaker_id")
    sizes = (m.groupby(["split", "sex", "race"]).agg(n_speakers=("speaker_id", "nunique"), n_clips=("file_id", "size"))
             .reset_index())
    tab(sizes, "split_sizes_by_group.csv")
    tot = m.groupby("split").agg(n_speakers=("speaker_id", "nunique"), n_clips=("file_id", "size")).reindex(
        ["train", "val", "test"]).reset_index()
    tot["percent_clips"] = 100 * tot["n_clips"] / tot["n_clips"].sum()
    tab(tot, "split_sizes.csv")
    fold_spk = pd.crosstab(folds["fold"], folds["race"]).add_prefix("speakers_")
    fold_spk["speakers_female"] = folds[folds.sex == "Female"].groupby("fold").size()
    fold_spk["n_speakers"] = folds.groupby("fold").size()
    fold_spk["n_clips"] = m.groupby("fold").size()
    tab(fold_spk.reset_index(), "cv_fold_sizes.csv")
    for _, r in tot.iterrows():
        print(f"  {r.split:5s}: {r.n_speakers:2d} actors, {r.n_clips:4d} clips ({r.percent_clips:.1f}%)")
    tr, va, te = holdout_indices(meta, hold)
    PP.assert_no_speaker_leakage(meta, tr, te)
    PP.assert_no_speaker_leakage(meta, va, te)
    print("  leakage check passed: no actor appears in more than one split")
    w = mitigation.group_balanced_weights(meta.iloc[tr])
    tab(mitigation.weight_summary(meta.iloc[tr], w), "reweighting_weights_by_group.csv")
    wt = mitigation.group_balanced_weights(meta.iloc[tr], power=C.MITIGATION["tempered_power"])
    tab(mitigation.weight_summary(meta.iloc[tr], wt), "reweighting_tempered_weights_by_group.csv")
    ess = pd.DataFrame([{"scheme": n, "n_clips": len(tr), "max_weight": float(v.max()),
                         "effective_sample_size": mitigation.effective_sample_size(v)}
                        for n, v in [("baseline (no weights)", np.ones(len(tr))), ("reweighted (power 1)", w),
                                     ("tempered (power 0.5)", wt)]])
    ess["ess_%_of_clips"] = 100 * ess["effective_sample_size"] / ess["n_clips"]
    tab(ess, "reweighting_effective_sample_size.csv")
    print(ess.round(2).to_string(index=False))
    return hold, folds


def train_all(X, meta, hold, folds, reuse: bool) -> tuple[dict, dict]:
    stage(5, "Training: baseline, reweighted (primary mitigation), adversarial (extension), tempered (diagnostic)")
    seeds = C.TRAIN["holdout_seeds"]
    hold_res, cv_res = {}, {}
    for m in METHODS:
        mdir = C.MODELS_DIR / C.MITIGATED_MODEL_DIR[m]
        hold_files = [C.PRED_DIR / f"holdout_{m}_seed{s}.csv" for s in seeds]
        cv_file = C.PRED_DIR / f"cv_oof_{m}.csv"
        if reuse and all(f.exists() for f in hold_files + [cv_file]) and (mdir / "model.pt").exists():
            print(f"  --reuse-models: {m}: loading saved models' predictions instead of re-training")
            for s in seeds:
                d = mdir / ("" if s == seeds[0] else f"seed_{s}")
                hold_res[(m, s)] = {"pred": pd.read_csv(C.PRED_DIR / f"holdout_{m}_seed{s}.csv"),
                                    "history": pd.read_csv(d / "training_history.csv")}
            cv_res[m] = pd.read_csv(cv_file)
            continue
        hold_res |= run_holdout(X, meta, hold, [m], seeds, verbose=False)
        print(f"  5-fold speaker cross-validation for {m} (5 models)")
        cv_res |= run_cv(X, meta, folds, [m], seed=seeds[0])
    return hold_res, cv_res


def evaluate_and_fairness(hold_res, cv_res, meta) -> dict:
    stage(6, "Evaluation, group-wise metrics and fairness metrics")
    seeds = C.TRAIN["holdout_seeds"]
    main = {m: hold_res[(m, seeds[0])]["pred"] for m in METHODS}
    out = {}
    for m in METHODS:
        V.plot_training_curves(hold_res[(m, seeds[0])]["history"], m)
        tab(EV.report_table(main[m]["y_true"], main[m]["y_pred"]), f"classification_report_{m}.csv")
        cm = EV.confusion(main[m]["y_true"], main[m]["y_pred"])
        pd.DataFrame(cm, index=C.EMOTIONS, columns=C.EMOTIONS).to_csv(C.TABLE_DIR / f"confusion_matrix_{m}.csv")
        V.plot_confusion(cm, f"Confusion matrix - {V.MODEL_LABEL[m]} (hold-out test)", f"confusion_matrix_{m}.csv".replace(".csv", ".png"))
    V.plot_train_vs_val({m: hold_res[(m, seeds[0])]["history"] for m in METHODS})
    cv_cm = EV.confusion(cv_res["baseline"]["y_true"], cv_res["baseline"]["y_pred"])
    V.plot_confusion(cv_cm, "Confusion matrix - Baseline (5-fold CV, all 91 actors)", "confusion_matrix_baseline_cv.png")

    for proto, preds in [("holdout", main), ("cv", cv_res)]:
        ov = pd.DataFrame([{"model": m} | EV.overall_metrics(p["y_true"], p["y_pred"]) for m, p in preds.items()])
        tab(ov, f"{proto}_overall_metrics.csv")
        gm = pd.concat([F.group_metrics(p, a).assign(model=m) for m, p in preds.items() for a in F.ATTRIBUTES]
                       + [F.group_metrics(p, "sex_race", sorted(p["sex_race"].unique()) if "sex_race" in p else None)
                          .assign(model=m) for m, p in preds.items() if "sex_race" in p])
        tab(gm, f"{proto}_group_metrics.csv")
        fs = pd.DataFrame([{"model": m} | F.fairness_summary(p, a) for m, p in preds.items() for a in F.ATTRIBUTES])
        tab(fs, f"{proto}_fairness_summary.csv")
        rates = pd.concat([F.per_class_rates(p, a).assign(model=m) for m, p in preds.items() for a in F.ATTRIBUTES])
        tab(rates, f"{proto}_class_rates_by_group.csv")
        print(f"  [{proto}] bootstrap (1,000 paired speaker resamples)...", flush=True)
        boot = F.speaker_bootstrap(preds)
        tab(boot, f"{proto}_bootstrap_ci.csv")
        out[proto] = {"overall": ov, "groups": gm, "fairness": fs, "boot": boot}
        label = "hold-out test set" if proto == "holdout" else "5-fold CV, all actors"
        for attr, nm in [("sex", "gender"), ("race", "race"), ("ethnicity", "ethnicity")]:
            for metric, mn in [("accuracy", "accuracy"), ("macro_f1", "f1")]:
                V.plot_group_metric(gm, attr, metric, boot if metric == "macro_f1" else None,
                                    f"{'Accuracy' if metric == 'accuracy' else 'Macro F1'} by {nm} - baseline, {label}",
                                    f"{proto}_{nm}_{mn}_baseline.png")
                V.plot_group_metric(gm, attr, metric, boot if metric == "macro_f1" else None,
                                    f"{'Accuracy' if metric == 'accuracy' else 'Macro F1'} by {nm}: before vs after mitigation ({label})",
                                    f"{proto}_{nm}_{mn}_before_after.png", models=tuple(METHODS))
            V.plot_group_class_recall(gm[gm.model == "baseline"], attr, f"{proto}_{nm}_class_recall_baseline.png",
                                      f"Per-emotion recall by {nm} - baseline ({label})")
        V.plot_fairness_comparison(fs[fs.model == "baseline"], f"Fairness metrics of the baseline ({label})",
                                   f"{proto}_fairness_baseline.png", ["baseline"])
        for m, d in ov.set_index("model").iterrows():
            print(f"    {m:11s} accuracy {d.accuracy:.3f}  macro-F1 {d.macro_f1:.3f}")
        print(fs[fs.model == "baseline"][["attribute", "best_group", "worst_group", "macro_f1_gap", "accuracy_gap",
                                          "worst_group_f1"]].round(3).to_string(index=False))

    # seed variability on the hold-out split
    rows = []
    for (m, s), r in hold_res.items():
        p = r["pred"]
        row = {"model": m, "seed": s} | EV.overall_metrics(p["y_true"], p["y_pred"])
        for a in F.ATTRIBUTES:
            fsum = F.fairness_summary(p, a)
            row |= {f"{a}_f1_gap": fsum["macro_f1_gap"], f"{a}_acc_gap": fsum["accuracy_gap"],
                    f"{a}_worst_f1": fsum["worst_group_f1"]}
        rows.append(row)
    seeds_df = tab(pd.DataFrame(rows), "holdout_seed_results.csv")
    agg = seeds_df.drop(columns="seed").groupby("model").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    out["seed_summary"] = tab(agg.reset_index(), "holdout_seed_summary.csv")
    return out


def explainability(meta, hold) -> dict:
    stage(7, "Explainability: SHAP (expected gradients) + occlusion faithfulness check")
    import torch
    torch.set_num_threads(8)
    X, _ = FE.load_feature_cache()
    tr, _, te = holdout_indices(meta, hold)
    rng = np.random.default_rng(C.EXPLAIN["seed"])
    bg_idx = np.sort(rng.choice(tr, C.EXPLAIN["n_background"], replace=False))
    ex_idx = np.sort(rng.choice(te, min(C.EXPLAIN["n_explain"], len(te)), replace=False))
    rows_all = meta["row"].to_numpy()
    fam_rows, ch_tabs, tp_rows, res = [], {}, [], {}
    for m in ["baseline", "reweighted"]:
        model, ck = load_model(C.MODELS_DIR / C.MITIGATED_MODEL_DIR[m])
        norm = lambda idx: PP.apply_normaliser(X[rows_all[idx]], ck["norm_mean"], ck["norm_std"])  # noqa: E731
        Xbg, Xex = norm(bg_idx), norm(ex_idx)
        t = time.time()
        svp, pred = XAI.shap_values(model, Xbg, Xex, nsamples=C.EXPLAIN["nsamples"])
        assert np.array_equal(pred, predict_proba(model, Xex).argmax(1))
        print(f"  {m}: SHAP (predicted class) for {len(ex_idx)} test clips in {time.time() - t:.0f} s")
        fam = XAI.family_importance(svp).assign(model=m)
        fam_rows.append(fam)
        ch = XAI.channel_importance(svp)
        ch_tabs[m] = ch
        tab(ch, f"xai_channel_importance_{m}.csv")
        tp_rows.append(XAI.time_profile(svp, meta.iloc[ex_idx]["n_frames"].to_numpy()).assign(model=m))
        by_emo = pd.DataFrame({C.EMOTION_NAMES[e]: XAI.family_importance(svp, pred == k).set_index("family")["share_total_%"]
                               for k, e in enumerate(C.EMOTIONS) if np.any(pred == k)}).T
        tab(by_emo.reset_index().rename(columns={"index": "predicted_emotion"}), f"xai_family_by_emotion_{m}.csv")
        sexes = meta.iloc[ex_idx]["sex"].to_numpy()
        by_sex = pd.concat([XAI.family_importance(svp, sexes == s).assign(sex=s) for s in C.SEX_GROUPS])
        tab(by_sex, f"xai_family_by_sex_{m}.csv")
        res[m] = {"svp": svp, "pred": pred, "Xex": Xex, "by_emo": by_emo, "by_sex": by_sex, "model": model}
    fam = tab(pd.concat(fam_rows), "xai_family_importance.csv")
    tp = tab(pd.concat(tp_rows), "xai_time_profile.csv")
    V.plot_family_importance(fam, "SHAP feature-family importance (hold-out test clips)", "xai_shap_family_importance.png")
    V.plot_top_channels(ch_tabs["baseline"], "Top-20 feature channels by mean |SHAP| (baseline)", "xai_shap_top_channels_baseline.png")
    V.plot_family_by_emotion(res["baseline"]["by_emo"], "Share of SHAP attribution per family, by predicted emotion (baseline)",
                             "xai_shap_family_by_emotion_baseline.png")
    V.plot_time_profile(tp, "xai_shap_time_profile.png")
    b = res["baseline"]
    em = meta.iloc[ex_idx].reset_index(drop=True)
    dep = XAI.pitch_dependence(b["svp"], b["pred"], b["Xex"], em)
    tab(dep, "xai_pitch_dependence_baseline.csv")
    V.plot_pitch_dependence(dep, "xai_shap_pitch_dependence_baseline.png")
    # individual examples: two confident correct predictions and two confident errors (one per sex)
    proba = predict_proba(b["model"], b["Xex"])
    conf = proba.max(1)
    correct = b["pred"] == em["y"].to_numpy()
    picks = []
    for want_correct, sex in [(True, "Female"), (True, "Male"), (False, "Female"), (False, "Male")]:
        cand = np.flatnonzero((correct == want_correct) & (em["sex"].to_numpy() == sex))
        cand = [c for c in cand[np.argsort(-conf[cand])] if em.loc[c, "emotion"] not in [em.loc[p, "emotion"] for p in picks]]
        if cand:
            picks.append(cand[0])
    examples = []
    for p in picks:
        raw = np.asarray(X[rows_all[ex_idx[p]]], dtype=np.float32)
        examples.append({"title": f"{em.loc[p, 'file_id']} ({em.loc[p, 'sex']})\ntrue {C.EMOTION_NAMES[em.loc[p, 'emotion']]}, "
                                  f"predicted {C.EMOTION_NAMES[C.EMOTIONS[b['pred'][p]]]} ({conf[p]:.2f})",
                         "shap": b["svp"][p], "n_frames": int(em.loc[p, "n_frames"]),
                         "f0": 2 ** raw[2 * C.N_MFCC], "energy": raw[2 * C.N_MFCC + 2]})
    V.plot_shap_examples(examples, "xai_shap_individual_examples.png")
    tab(pd.DataFrame([{"file_id": em.loc[p, "file_id"], "sex": em.loc[p, "sex"], "true": em.loc[p, "emotion"],
                       "pred": C.EMOTIONS[b["pred"][p]], "confidence": conf[p]} for p in picks]), "xai_examples.csv")
    # occlusion on the FULL hold-out test set
    model, ck = load_model(C.MODELS_DIR / "baseline")
    Xte = PP.apply_normaliser(X[rows_all[te]], ck["norm_mean"], ck["norm_std"])
    occ = tab(XAI.occlusion_test(model, Xte, meta.iloc[te]["y"].to_numpy(), meta.iloc[te]), "xai_occlusion_baseline.csv")
    V.plot_occlusion(occ, "xai_occlusion_baseline.png")
    print(fam.round(3).to_string(index=False))
    print(occ[occ.group == "all"].round(3).to_string(index=False))
    return {"family": fam, "occlusion": occ, "by_emotion": b["by_emo"], "by_sex": b["by_sex"], "n_explain": len(ex_idx),
            "n_background": len(bg_idx), "examples": picks}


def mitigation_comparison(ev: dict) -> pd.DataFrame:
    stage(8, "Bias mitigation: before-and-after comparison")
    rows = []
    for proto in ["holdout", "cv"]:
        ov = ev[proto]["overall"].set_index("model")
        fs = ev[proto]["fairness"]
        gm = ev[proto]["groups"]
        for m in METHODS:
            r = {"protocol": proto, "model": m, "accuracy": ov.loc[m, "accuracy"], "macro_f1": ov.loc[m, "macro_f1"]}
            for a in F.ATTRIBUTES:
                f = fs[(fs.model == m) & (fs.attribute == a)].iloc[0]
                r |= {f"{a}_f1_gap": f.macro_f1_gap, f"{a}_acc_gap": f.accuracy_gap,
                      f"{a}_worst_group": f.worst_group, f"{a}_worst_f1": f.worst_group_f1,
                      f"{a}_mean_tpr_gap": f.mean_tpr_gap}
                for _, g in gm[(gm.model == m) & (gm.attribute == a)].iterrows():
                    r |= {f"{a}={g.group}_acc": g.accuracy, f"{a}={g.group}_f1": g.macro_f1}
            rows.append(r)
        V.plot_overall_before_after(ov.reset_index(), f"Overall performance before vs after mitigation ({'hold-out test' if proto == 'holdout' else '5-fold CV'})",
                                    f"{proto}_mitigation_overall.png", METHODS)
        V.plot_fairness_comparison(fs, f"Fairness before vs after mitigation ({'hold-out test' if proto == 'holdout' else '5-fold CV, all actors'})",
                                   f"{proto}_mitigation_fairness.png", METHODS)
        V.plot_worst_group(fs, f"Worst-group macro-F1 before vs after mitigation ({'hold-out' if proto == 'holdout' else '5-fold CV'})",
                           f"{proto}_mitigation_worst_group.png", METHODS)
        labels = {"overall_macro_f1": "Overall macro-F1", "overall_accuracy": "Overall accuracy",
                  "sex_f1_gap": "Gender macro-F1 gap", "race_f1_gap": "Race macro-F1 gap",
                  "ethnicity_f1_gap": "Ethnicity macro-F1 gap", "sex_worst_f1": "Gender worst-group F1",
                  "race_worst_f1": "Race worst-group F1", "ethnicity_worst_f1": "Ethnicity worst-group F1"}
        V.plot_delta_ci(ev[proto]["boot"], list(labels), labels,
                        f"Is the change real? Paired speaker-bootstrap ({'hold-out' if proto == 'holdout' else '5-fold CV'})",
                        f"{proto}_mitigation_delta_ci.png")
    comp = tab(pd.DataFrame(rows), "before_after_comparison.csv")
    print(comp[["protocol", "model", "accuracy", "macro_f1", "sex_f1_gap", "race_f1_gap", "race_worst_f1"]].round(3).to_string(index=False))
    return comp


def error_analysis_stage(ev, hold_res, cv_res, meta, hold) -> dict:
    stage(9, "Error analysis")
    p = hold_res[("baseline", C.TRAIN["holdout_seeds"][0])]["pred"]
    tr, _, _ = holdout_indices(meta, hold)
    cp = tab(EA.confusion_pairs(p, 10), "error_confusion_pairs_baseline.csv")
    V.plot_confusion_pairs(cp, "error_confusion_pairs_baseline.png")
    for col in ["sex", "race", "ethnicity", "intensity", "sentence"]:
        tab(EA.error_rates_by(p, col), f"error_rate_by_{col}_baseline.csv")
    V.plot_intensity(EA.error_rates_by(p, "intensity"), "error_accuracy_by_intensity_baseline.png")
    sa = tab(EA.speaker_accuracy(cv_res["baseline"]), "error_speaker_accuracy_cv_baseline.csv")
    V.plot_speaker_accuracy(EA.speaker_accuracy(p), "error_speaker_accuracy_baseline.png")
    ha = tab(EA.human_agreement(p), "error_human_agreement_baseline.csv")
    hs = tab(EA.human_vs_model_by_group(cv_res["baseline"], "sex"), "error_human_vs_model_by_sex_cv.csv")
    hr = tab(EA.human_vs_model_by_group(cv_res["baseline"], "race"), "error_human_vs_model_by_race_cv.csv")
    V.plot_human_vs_model(hr, "race", "error_human_vs_model_by_race_cv.png",
                          "Human listeners vs baseline CNN by race (5-fold CV, all actors)")
    V.plot_human_vs_model(hs, "sex", "error_human_vs_model_by_sex_cv.png",
                          "Human listeners vs baseline CNN by gender (5-fold CV, all actors)")
    mis = tab(EA.misclassified_examples(p, 25), "misclassified_examples_baseline.csv")
    cb = tab(EA.class_balance_effect(p, meta.iloc[tr]), "error_class_balance_baseline.csv")
    rq = tab(EA.recording_quality_effect(cv_res["baseline"]), "error_recording_quality_cv_baseline.csv")
    print(rq.round(3).to_string(index=False))
    corr = np.corrcoef(sa["accuracy"], sa["human_accuracy"])[0, 1] if "human_accuracy" in sa else np.nan
    print(cp.head(5).round(1).to_string(index=False))
    print(f"  per-speaker CV accuracy ranges {sa.accuracy.min():.2f}-{sa.accuracy.max():.2f}; "
          f"correlation with human accuracy per speaker r = {corr:.2f}")
    return {"pairs": cp, "speaker": sa, "human": ha, "human_sex": hs, "human_race": hr, "mis": mis, "class_balance": cb,
            "speaker_human_corr": corr, "quality": rq}


def write_summary(meta, man, hold, ev, xai, comp, err) -> None:
    stage(10, "Writing results/metrics/summary.json")
    seeds = C.TRAIN["holdout_seeds"]
    hist = pd.read_csv(C.MODELS_DIR / "baseline" / "training_history.csv")

    def rec(df):
        return json.loads(df.to_json(orient="records"))

    summary = {
        "dataset": {"n_files": int(len(man)), "n_usable": int(len(meta)), "n_speakers": int(meta.speaker_id.nunique()),
                    "excluded": pd.read_csv(C.TABLE_DIR / "excluded_clips.csv")["file_id"].tolist(),
                    "emotions": rec(pd.read_csv(C.TABLE_DIR / "dataset_emotion_counts.csv")),
                    "sex": rec(pd.read_csv(C.TABLE_DIR / "dataset_sex_counts.csv")),
                    "race": rec(pd.read_csv(C.TABLE_DIR / "dataset_race_counts.csv")),
                    "ethnicity": rec(pd.read_csv(C.TABLE_DIR / "dataset_ethnicity_counts.csv")),
                    "sex_race": rec(pd.read_csv(C.TABLE_DIR / "dataset_sex_by_race.csv")),
                    "human_audio_accuracy": float(meta["human_correct"].mean()),
                    "no_pitch_rate": float(meta["no_voiced_pitch"].mean())},
        "splits": rec(pd.read_csv(C.TABLE_DIR / "split_sizes.csv")),
        "split_groups": rec(pd.read_csv(C.TABLE_DIR / "split_sizes_by_group.csv")),
        "reweighting": rec(pd.read_csv(C.TABLE_DIR / "reweighting_weights_by_group.csv")),
        "ess": rec(pd.read_csv(C.TABLE_DIR / "reweighting_effective_sample_size.csv")),
        "model": json.loads((C.MODELS_DIR / "baseline" / "model_config.json").read_text()),
        "baseline_best_epoch": int(hist.loc[hist["best"], "epoch"].iloc[0]),
        "epochs_run": {m: json.loads((C.MODELS_DIR / C.MITIGATED_MODEL_DIR[m] / "model_config.json").read_text())["epochs_run"]
                       for m in METHODS},
        "holdout": {k: rec(ev["holdout"][k]) for k in ["overall", "fairness"]},
        "cv": {k: rec(ev["cv"][k]) for k in ["overall", "fairness"]},
        "holdout_groups": rec(ev["holdout"]["groups"]),
        "cv_groups": rec(ev["cv"]["groups"]),
        "holdout_boot": rec(ev["holdout"]["boot"]),
        "cv_boot": rec(ev["cv"]["boot"]),
        "seed_summary": rec(ev["seed_summary"]),
        "seeds": seeds,
        "comparison": rec(comp),
        "xai": {"family": rec(xai["family"]), "occlusion": rec(xai["occlusion"]),
                "by_emotion": rec(xai["by_emotion"].reset_index().rename(columns={"index": "emotion"})),
                "by_sex": rec(xai["by_sex"]), "n_explain": xai["n_explain"], "n_background": xai["n_background"]},
        "errors": {"pairs": rec(err["pairs"]), "human": rec(err["human"]), "human_sex": rec(err["human_sex"]),
                   "human_race": rec(err["human_race"]), "class_balance": rec(err["class_balance"]), "quality": rec(err["quality"]),
                   "speaker_human_corr": err["speaker_human_corr"],
                   "speaker_acc_min": float(err["speaker"]["accuracy"].min()),
                   "speaker_acc_max": float(err["speaker"]["accuracy"].max()),
                   "intensity": rec(pd.read_csv(C.TABLE_DIR / "error_rate_by_intensity_baseline.csv"))},
        "runtime_minutes": (time.time() - T0) / 60,
    }
    (C.METRIC_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for m in METHODS:
        (C.METRIC_DIR / f"metrics_{m}.json").write_text(json.dumps({
            "holdout_overall": rec(ev["holdout"]["overall"][ev["holdout"]["overall"].model == m]),
            "cv_overall": rec(ev["cv"]["overall"][ev["cv"]["overall"].model == m]),
            "holdout_fairness": rec(ev["holdout"]["fairness"][ev["holdout"]["fairness"].model == m]),
            "cv_fairness": rec(ev["cv"]["fairness"][ev["cv"]["fairness"].model == m])}, indent=2, default=float))
    print(f"  wrote {C.METRIC_DIR / 'summary.json'}")


def build_docs() -> None:
    for n, title, script in [(11, "Building and executing the Jupyter notebook", "scripts/build_notebook.py"),
                             (12, "Building the technical report (Word + PDF)", "scripts/build_report.py"),
                             (13, "Writing README.md with the latest results", "scripts/build_readme.py")]:
        stage(n, title)
        subprocess.run([sys.executable, str(C.ROOT / script)], check=True, cwd=C.ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse-models", action="store_true", help="reuse saved models/predictions instead of re-training")
    ap.add_argument("--force-features", action="store_true", help="re-extract features even if the cache is valid")
    ap.add_argument("--skip-docs", action="store_true", help="do not rebuild the notebook and the report")
    args = ap.parse_args()
    C.ensure_dirs()
    man = validate_dataset()
    extract_features(man, args.force_features)
    X, meta, man = data_preparation()
    meta["sex_race"] = meta["sex"] + " / " + meta["race"]
    hold, folds = make_splits(meta)
    hold_res, cv_res = train_all(X, meta, hold, folds, args.reuse_models)
    for d in list(cv_res.values()) + [r["pred"] for r in hold_res.values()]:
        d["sex_race"] = d["sex"] + " / " + d["race"]
    ev = evaluate_and_fairness(hold_res, cv_res, meta)
    xai = explainability(meta, hold)
    comp = mitigation_comparison(ev)
    err = error_analysis_stage(ev, hold_res, cv_res, meta, hold)
    write_summary(meta, man, hold, ev, xai, comp, err)
    if not args.skip_docs:
        build_docs()
    print(f"\nDone in {(time.time() - T0) / 60:.1f} minutes. Results: {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
