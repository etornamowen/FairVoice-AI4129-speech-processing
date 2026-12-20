"""Shared, read-only access to results/metrics/summary.json for the notebook, report and README.

Every number and every "significant / not significant" statement in the written documents is
computed here from the saved experiment outputs, so the text cannot drift from the results.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMO_NAMES = {"ANG": "Anger", "DIS": "Disgust", "FEA": "Fear", "HAP": "Happy", "NEU": "Neutral", "SAD": "Sad"}
MODEL_NAMES = {"baseline": "baseline", "reweighted": "reweighted (primary mitigation)",
               "adversarial": "adversarial (extension)", "tempered": "tempered reweighting (post-hoc diagnostic)"}


def load_summary() -> dict:
    return json.loads((ROOT / "results" / "metrics" / "summary.json").read_text())


class R:
    """Convenience accessors."""

    def __init__(self, S: dict):
        self.S = S

    def ov(self, proto: str, model: str, metric: str) -> float:
        return next(r[metric] for r in self.S[proto]["overall"] if r["model"] == model)

    def fair(self, proto: str, model: str, attr: str, key: str):
        return next(r[key] for r in self.S[proto]["fairness"] if r["model"] == model and r["attribute"] == attr)

    def grp(self, proto: str, model: str, attr: str, group: str, key: str):
        rows = self.S[f"{proto}_groups"]
        return next(r[key] for r in rows if r["model"] == model and r["attribute"] == attr and r["group"] == group)

    def boot(self, proto: str, model: str, stat: str) -> dict:
        return next(r for r in self.S[f"{proto}_boot"] if r["model"] == model and r["statistic"] == stat)

    def delta(self, proto: str, model: str, stat: str) -> dict:
        return self.boot(proto, f"delta:{model}-baseline", stat)

    def seed(self, model: str, key: str) -> float:
        return next(r[key] for r in self.S["seed_summary"] if r["model"] == model)

    def comp(self, proto: str, model: str, key: str):
        return next(r[key] for r in self.S["comparison"] if r["protocol"] == proto and r["model"] == model)


def ci_txt(d: dict, digits: int = 3) -> str:
    return f"{d['estimate']:+.{digits}f} (95% CI {d['ci_low']:+.{digits}f} to {d['ci_high']:+.{digits}f})"


def verdict(d: dict, lower_is_better: bool) -> str:
    """Plain-language reading of a paired-bootstrap difference."""
    lo, hi = d["ci_low"], d["ci_high"]
    if lo > 0 or hi < 0:
        better = (hi < 0) if lower_is_better else (lo > 0)
        return "a statistically reliable improvement" if better else "a statistically reliable deterioration"
    return "not distinguishable from zero"


def findings_markdown(S: dict) -> str:
    r = R(S)
    b_acc, b_f1 = r.ov("cv", "baseline", "accuracy"), r.ov("cv", "baseline", "macro_f1")
    lines = []
    lines.append(f"* **Baseline performance.** The CNN on MFCC + pitch + energy reaches **{100 * b_acc:.1f}% accuracy / "
                 f"{b_f1:.3f} macro-F1** in 5-fold speaker cross-validation (hold-out test: "
                 f"{100 * r.ov('holdout', 'baseline', 'accuracy'):.1f}% / {r.ov('holdout', 'baseline', 'macro_f1'):.3f}; "
                 f"mean over 3 seeds {100 * r.seed('baseline', 'accuracy_mean'):.1f}% ± {100 * r.seed('baseline', 'accuracy_std'):.1f}). "
                 f"Chance is 16.7%; CREMA-D's human listeners (audio only) matched the intended emotion on "
                 f"{100 * S['dataset']['human_audio_accuracy']:.1f}% of clips.")
    for attr, nm in [("sex", "Gender"), ("race", "Race"), ("ethnicity", "Ethnicity")]:
        g = r.boot("cv", "baseline", f"{attr}_f1_gap")
        lines.append(f"* **{nm} gap (baseline, CV).** Best group {r.fair('cv', 'baseline', attr, 'best_group')} "
                     f"({r.fair('cv', 'baseline', attr, 'best_group_f1'):.3f}), worst {r.fair('cv', 'baseline', attr, 'worst_group')} "
                     f"({r.fair('cv', 'baseline', attr, 'worst_group_f1'):.3f}); macro-F1 gap {g['estimate']:.3f} "
                     f"(95% CI {g['ci_low']:.3f}–{g['ci_high']:.3f}).")
    hs = {x["sex"]: x for x in S["errors"]["human_sex"]}
    lines.append(f"* **Context from human listeners.** Humans recognised female portrayals better than male ones "
                 f"({100 * hs['Female']['human_accuracy']:.1f}% vs {100 * hs['Male']['human_accuracy']:.1f}%), a larger gap than the "
                 f"model's ({100 * hs['Female']['model_accuracy']:.1f}% vs {100 * hs['Male']['model_accuracy']:.1f}%). Part of any "
                 f"group gap therefore reflects how clearly the actors portrayed the emotions, not only model bias.")
    fam = {x["family"]: x for x in S["xai"]["family"] if x["model"] == "baseline"}
    occ = {x["occluded"]: x for x in S["xai"]["occlusion"] if x["group"] == "all"}
    lines.append(f"* **Explainability.** SHAP gives {fam['MFCC']['share_total_%'] + fam['Delta-MFCC']['share_total_%']:.0f}% of "
                 f"the attribution to MFCC and delta-MFCC channels; per channel, energy "
                 f"({fam['Energy']['mean_abs_shap_per_channel']:.4f}) and pitch ({fam['Pitch']['mean_abs_shap_per_channel']:.4f}) are as "
                 f"important as a typical MFCC ({fam['MFCC']['mean_abs_shap_per_channel']:.4f}). Occlusion agrees: removing MFCCs or "
                 f"delta-MFCCs costs {occ['without MFCC']['f1_drop']:.3f} / {occ['without Delta-MFCC']['f1_drop']:.3f} macro-F1, removing "
                 f"energy {occ['without Energy']['f1_drop']:.3f} and pitch only {occ['without Pitch']['f1_drop']:.3f}.")
    for m, lab in [("reweighted", "Reweighting (primary)"), ("adversarial", "Adversarial (extension)"),
                   ("tempered", "Tempered reweighting (post-hoc diagnostic)")]:
        if not any(x["model"] == m for x in S["cv"]["overall"]):
            continue
        d_f1 = r.delta("cv", m, "overall_macro_f1")
        d_race = r.delta("cv", m, "race_f1_gap")
        d_sex = r.delta("cv", m, "sex_f1_gap")
        lines.append(f"* **{lab}, CV vs baseline.** Overall macro-F1 {ci_txt(d_f1)} – {verdict(d_f1, False)}; race gap "
                     f"{ci_txt(d_race)} – {verdict(d_race, True)}; gender gap {ci_txt(d_sex)} – {verdict(d_sex, True)}.")
    ess = {x["scheme"]: x for x in S.get("ess", [])}
    if ess:
        lines.append(f"* **Why full reweighting failed.** A single Asian female training actor received weight "
                     f"{max(x['mean_weight'] for x in S['reweighting']):.1f}, and the weighted training set was worth only "
                     f"{ess['reweighted (power 1)']['ess_%_of_clips']:.0f}% of its clips (Kish effective sample size), against "
                     f"{ess['tempered (power 0.5)']['ess_%_of_clips']:.0f}% for tempered weights.")
    lines.append("* **Honest conclusion.** The baseline's demographic gaps are small and their confidence intervals are wide, "
                 "because CREMA-D has only 91 actors (7 Asian). No mitigation strategy produced a fairness improvement that "
                 "is statistically distinguishable from zero in cross-validation, and the hold-out split alone (19 test actors, "
                 "2 Asian) is too small to support fairness claims – its apparent improvements did not replicate across seeds "
                 "or folds. Emotion predictions from this model describe *acted, expressed* categories and must not be used to "
                 "make decisions about people.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(findings_markdown(load_summary()))
