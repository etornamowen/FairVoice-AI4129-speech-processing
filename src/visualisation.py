"""All figures. Every function saves one PNG into results/figures and returns its path.

Colour rules: each entity keeps ONE colour everywhere (e.g. the baseline model is
always blue, the mitigated model always orange), colours are assigned in a fixed
order from a colour-blind-checked palette, and magnitudes use a single-hue scale.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLOR = {"baseline": PALETTE[0], "reweighted": PALETTE[1], "adversarial": PALETTE[2], "tempered": PALETTE[3]}
MODEL_LABEL = {"baseline": "Baseline", "reweighted": "Reweighted (mitigated)", "adversarial": "Adversarial (extension)",
               "tempered": "Tempered reweighting (diagnostic)"}
EMO_COLOR = {e: PALETTE[i] for i, e in enumerate(C.EMOTIONS)}
SEX_COLOR = {"Female": PALETTE[6], "Male": PALETTE[2]}
SEQ_CMAP = "Blues"
TEXT = "#191919"
MUTED = "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
})


def _save(fig, name: str) -> Path:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _bar_labels(ax, bars, fmt="{:.0f}", inside=False):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=TEXT)


def grouped_bars(ax, df: pd.DataFrame, x: str, hue: str, y: str, colors: dict, labels: dict | None = None,
                 lo: str | None = None, hi: str | None = None, fmt="{:.2f}", order=None, hue_order=None):
    xs = order or list(dict.fromkeys(df[x]))
    hs = hue_order or list(dict.fromkeys(df[hue]))
    width = 0.8 / len(hs)
    for j, h in enumerate(hs):
        sub = df[df[hue] == h].set_index(x).reindex(xs)
        pos = np.arange(len(xs)) + (j - (len(hs) - 1) / 2) * width
        yerr = None
        if lo and hi:
            yerr = np.vstack([sub[y] - sub[lo], sub[hi] - sub[y]]).clip(min=0)
        bars = ax.bar(pos, sub[y], width * 0.92, color=colors.get(h, PALETTE[j]), label=(labels or {}).get(h, h),
                      yerr=yerr, error_kw={"elinewidth": 1, "capsize": 2.5, "ecolor": "#444444"})
        if yerr is None:
            _bar_labels(ax, bars, fmt)
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels(xs)


# =========================================================================== EDA
def plot_emotion_distribution(m: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    counts = m["emotion"].value_counts().reindex(C.EMOTIONS)
    bars = ax.bar([C.EMOTION_NAMES[e] for e in C.EMOTIONS], counts.values, color=PALETTE[0], width=0.6)
    _bar_labels(ax, bars)
    ax.set(title="Emotion class distribution in CREMA-D (all 7,442 clips)", xlabel="Intended emotion",
           ylabel="Number of clips")
    return _save(fig, "eda_emotion_distribution.png")


def _speakers_and_clips(m, col, order, title, name, color):
    spk = m.groupby(col)["speaker_id"].nunique().reindex(order)
    clips = m[col].value_counts().reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, s, lab in [(axes[0], spk, "Number of actors (speakers)"), (axes[1], clips, "Number of clips")]:
        bars = ax.bar(order, s.values, color=color, width=0.55)
        _bar_labels(ax, bars)
        ax.set(ylabel=lab, xlabel=col.capitalize())
        ax.set_title(lab.split(" (")[0].replace("Number of ", "").capitalize() + f" per {col} group", fontsize=10.5)
    fig.suptitle(title, fontweight="bold")
    return _save(fig, name)


def plot_gender_distribution(m):
    return _speakers_and_clips(m, "sex", C.SEX_GROUPS, "Gender distribution in CREMA-D", "eda_gender_distribution.png",
                               PALETTE[0])


def plot_race_distribution(m):
    order = C.RACE_GROUPS + ["Unknown"]
    return _speakers_and_clips(m, "race", order, "Race distribution in CREMA-D ('Race' column)",
                               "eda_race_distribution.png", PALETTE[0])


def plot_ethnicity_distribution(m):
    return _speakers_and_clips(m, "ethnicity", C.ETHNICITY_GROUPS, "Ethnicity distribution in CREMA-D ('Ethnicity' column)",
                               "eda_ethnicity_distribution.png", PALETTE[0])


def plot_emotion_by(m: pd.DataFrame, col: str, order: list, name: str, title: str) -> Path:
    t = (m.groupby([col, "emotion"]).size().rename("n").reset_index())
    t["emotion_name"] = t["emotion"].map(C.EMOTION_NAMES)
    fig, ax = plt.subplots(figsize=(9, 3.9))
    colors = {g: PALETTE[i] for i, g in enumerate(order)}
    grouped_bars(ax, t, "emotion_name", col, "n", colors, order=[C.EMOTION_NAMES[e] for e in C.EMOTIONS],
                 hue_order=order, fmt="{:.0f}")
    ax.set(title=title, xlabel="Intended emotion", ylabel="Number of clips")
    ax.legend(title=col.capitalize(), ncol=len(order), loc="upper center", bbox_to_anchor=(0.5, -0.17))
    return _save(fig, name)


def plot_prosody_eda(m: pd.DataFrame) -> Path:
    """Mean F0 and mean energy per emotion, split by sex (utterance-level statistics)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, col, lab in [(axes[0], "mean_f0_hz", "Mean F0 of the clip (Hz)"),
                         (axes[1], "mean_energy_db", "Mean log energy (dB)")]:
        data, pos, cols = [], [], []
        for k, e in enumerate(C.EMOTIONS):
            for j, s in enumerate(C.SEX_GROUPS):
                data.append(m.loc[(m.emotion == e) & (m.sex == s), col].dropna().values)
                pos.append(k + (j - 0.5) * 0.36)
                cols.append(SEX_COLOR[s])
        bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops={"color": "white", "linewidth": 1.5})
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
            patch.set_edgecolor(c)
        ax.set_xticks(range(len(C.EMOTIONS)))
        ax.set_xticklabels([C.EMOTION_NAMES[e] for e in C.EMOTIONS])
        ax.set(ylabel=lab, xlabel="Intended emotion")
    axes[0].set_title("Pitch (F0) by emotion and sex")
    axes[1].set_title("Energy by emotion and sex")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SEX_COLOR[s]) for s in C.SEX_GROUPS]
    fig.legend(handles, C.SEX_GROUPS, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.02), title="Sex")
    return _save(fig, "eda_pitch_energy_by_emotion_sex.png")


def plot_duration(m: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(m["duration_s"], bins=40, color=PALETTE[0], edgecolor="white", label="Original clip")
    ax.hist(m["trimmed_duration_s"], bins=40, color=PALETTE[1], edgecolor="white", alpha=0.75, label="After silence trimming")
    ax.axvline(C.FEATURES["max_frames"] / 100, color=TEXT, ls="--", lw=1)
    ax.annotate(f"model input length = {C.FEATURES['max_frames'] / 100:.1f} s", (C.FEATURES["max_frames"] / 100, ax.get_ylim()[1] * 0.9),
                xytext=(5, 0), textcoords="offset points", fontsize=8.5)
    ax.set(title="Clip durations before and after silence trimming", xlabel="Duration (seconds)", ylabel="Number of clips")
    ax.legend()
    return _save(fig, "eda_durations.png")


def plot_feature_example(raw_feat: np.ndarray, n_frames: int, title: str) -> Path:
    """MFCC image, pitch contour and energy contour for one clip (unnormalised values)."""
    t = np.arange(n_frames) / 100
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    im = axes[0].imshow(raw_feat[:C.N_MFCC, :n_frames], aspect="auto", origin="lower", cmap=SEQ_CMAP,
                        extent=[0, n_frames / 100, 0, C.N_MFCC])
    fig.colorbar(im, ax=axes[0], pad=0.01, label="MFCC value")
    axes[0].set(ylabel="MFCC index", title="40 MFCCs (spectral envelope)")
    axes[0].grid(False)
    f0 = 2 ** raw_feat[2 * C.N_MFCC, :n_frames]
    axes[1].plot(t, f0, color=PALETTE[6], lw=2)
    axes[1].set(ylabel="F0 (Hz)", title="Pitch contour (pYIN; gaps = unvoiced frames)")
    axes[2].plot(t, raw_feat[2 * C.N_MFCC + 2, :n_frames], color=PALETTE[1], lw=2)
    axes[2].set(ylabel="Energy (dB)", xlabel="Time (s)", title="Log RMS energy")
    fig.suptitle(title, fontweight="bold")
    return _save(fig, "features_example_clip.png")


# =========================================================================== training
def plot_training_curves(hist: pd.DataFrame, method: str) -> list[Path]:
    paths = []
    best = int(hist.loc[hist["best"], "epoch"].iloc[0])
    specs = [("train_acc", "Training accuracy", "Accuracy"), ("val_acc", "Validation accuracy", "Accuracy"),
             ("train_loss", "Training loss", "Cross-entropy loss"), ("val_loss", "Validation loss", "Cross-entropy loss")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for ax, (col, title, ylab) in zip(axes.ravel(), specs):
        ax.plot(hist["epoch"], hist[col], color=MODEL_COLOR[method], lw=2, marker="o", ms=3)
        ax.axvline(best, color=MUTED, ls="--", lw=1)
        ax.set(title=title, ylabel=ylab, xlabel="Epoch")
    axes[0, 1].annotate(f"best epoch = {best}", (best, axes[0, 1].get_ylim()[0]), xytext=(4, 6),
                        textcoords="offset points", fontsize=8.5, color=MUTED)
    fig.suptitle(f"Training history - {MODEL_LABEL[method]} (dashed line = checkpoint kept)", fontweight="bold")
    paths.append(_save(fig, f"training_curves_{method}.png"))
    for col, title, ylab in specs:   # separate files, as required by the brief
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(hist["epoch"], hist[col], color=MODEL_COLOR[method], lw=2, marker="o", ms=3, label=MODEL_LABEL[method])
        ax.axvline(best, color=MUTED, ls="--", lw=1, label=f"best epoch ({best})")
        ax.set(title=f"{title} - {MODEL_LABEL[method]}", xlabel="Epoch", ylabel=ylab)
        ax.legend()
        paths.append(_save(fig, f"{col}_{method}.png"))
    return paths


def plot_train_vs_val(histories: dict[str, pd.DataFrame]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for method, h in histories.items():
        for ax, col in [(axes[0], "acc"), (axes[1], "loss")]:
            ax.plot(h["epoch"], h[f"train_{col}"], color=MODEL_COLOR[method], lw=1.6, ls="--")
            ax.plot(h["epoch"], h[f"val_{col}"], color=MODEL_COLOR[method], lw=2, label=MODEL_LABEL[method])
    axes[0].set(title="Accuracy (solid = validation, dashed = training)", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set(title="Loss (solid = validation, dashed = training)", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    return _save(fig, "training_curves_all_models.png")


# =========================================================================== evaluation
def plot_confusion(cm_counts: np.ndarray, title: str, name: str) -> Path:
    cm_norm = cm_counts / cm_counts.sum(axis=1, keepdims=True)
    names = [C.EMOTION_NAMES[e] for e in C.EMOTIONS]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm_norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm_counts[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else TEXT)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.grid(False)
    ax.set(xlabel="Predicted emotion", ylabel="True (intended) emotion", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proportion of the true class (row-normalised)")
    return _save(fig, name)


def plot_group_metric(gm: pd.DataFrame, attr: str, metric: str, ci: pd.DataFrame | None, title: str, name: str,
                      models=("baseline",)) -> Path:
    """Bar per group (x) and model (colour) with speaker-bootstrap 95% CIs when available."""
    d = gm[(gm.attribute == attr) & (gm.model.isin(models))].copy()
    if ci is not None:
        key = "f1" if metric == "macro_f1" else None
        if key:
            c = ci[ci.statistic.str.startswith(f"{attr}=") & ci.statistic.str.endswith("_f1")].copy()
            c["group"] = c["statistic"].str.slice(len(attr) + 1, -3)
            d = d.merge(c[["model", "group", "ci_low", "ci_high"]], on=["model", "group"], how="left")
    fig, ax = plt.subplots(figsize=(1.9 * d["group"].nunique() + 3.2, 3.8))
    has_ci = "ci_low" in d
    grouped_bars(ax, d, "group", "model", metric, MODEL_COLOR, MODEL_LABEL, lo="ci_low" if has_ci else None,
                 hi="ci_high" if has_ci else None, hue_order=list(models))
    labels = [f"{g}\n(n = {int(r.n_test_clips)} clips, {int(r.n_test_speakers)} spk)"
              for g, r in d[d.model == models[0]].set_index("group").iterrows()]
    ax.set_xticklabels(labels, fontsize=8.5)
    ylab = {"accuracy": "Accuracy", "macro_f1": "Macro F1-score"}[metric]
    ax.set(title=title, ylabel=ylab, xlabel="", ylim=(0, 1))
    if len(models) > 1 or has_ci:
        ax.legend(loc="upper right", fontsize=8.5,
                  title="error bars: 95% speaker-bootstrap CI" if has_ci else None, title_fontsize=7.5)
    return _save(fig, name)


def plot_group_class_recall(gm: pd.DataFrame, attr: str, name: str, title: str) -> Path:
    d = gm[gm.attribute == attr].set_index("group")[[f"recall_{e}" for e in C.EMOTIONS]]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(d) + 1.8))
    im = ax.imshow(d.values, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f"{d.values[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if d.values[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(C.EMOTIONS)))
    ax.set_xticklabels([C.EMOTION_NAMES[e] for e in C.EMOTIONS])
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.index)
    ax.grid(False)
    ax.set(title=title, xlabel="Emotion", ylabel="Group")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Recall (true-positive rate)")
    return _save(fig, name)


def plot_fairness_comparison(fs: pd.DataFrame, title: str, name: str, models) -> Path:
    """Macro-F1 gap, accuracy gap and worst-group F1 per attribute for each model."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    attr_names = {"sex": "Gender", "race": "Race", "ethnicity": "Ethnicity"}
    d = fs.copy()
    d["attr"] = d["attribute"].map(attr_names)
    for ax, col, lab in [(axes[0], "macro_f1_gap", "Macro-F1 gap (lower = fairer)"),
                         (axes[1], "accuracy_gap", "Accuracy gap (lower = fairer)"),
                         (axes[2], "worst_group_f1", "Worst-group macro-F1 (higher = better)")]:
        grouped_bars(ax, d, "attr", "model", col, MODEL_COLOR, MODEL_LABEL, hue_order=list(models),
                     order=list(attr_names.values()), fmt="{:.2f}" if col == "worst_group_f1" else "{:.3f}")
        ax.set(title=lab, xlabel="Demographic attribute", ylabel=lab.split(" (")[0])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.suptitle(title, fontweight="bold")
    return _save(fig, name)


def plot_overall_before_after(ov: pd.DataFrame, title: str, name: str, models) -> Path:
    d = ov.melt(id_vars="model", value_vars=["accuracy", "macro_f1", "macro_precision", "macro_recall"],
                var_name="metric", value_name="value")
    d["metric"] = d["metric"].map({"accuracy": "Accuracy", "macro_f1": "Macro F1", "macro_precision": "Macro precision",
                                   "macro_recall": "Macro recall"})
    fig, ax = plt.subplots(figsize=(9, 3.8))
    grouped_bars(ax, d, "metric", "model", "value", MODEL_COLOR, MODEL_LABEL, hue_order=list(models), fmt="{:.3f}")
    ax.set(title=title, ylabel="Score", xlabel="", ylim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(models))
    return _save(fig, name)


def plot_worst_group(fs: pd.DataFrame, title: str, name: str, models) -> Path:
    d = fs.copy()
    d["label"] = d["attribute"].map({"sex": "Gender", "race": "Race", "ethnicity": "Ethnicity"})
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grouped_bars(ax, d, "label", "model", "worst_group_f1", MODEL_COLOR, MODEL_LABEL, hue_order=list(models),
                 order=["Gender", "Race", "Ethnicity"], fmt="{:.3f}")
    for k, attr in enumerate(["sex", "race", "ethnicity"]):
        names = d[d.attribute == attr].set_index("model").reindex(models)["worst_group"]
        ax.annotate("worst: " + " / ".join(dict.fromkeys(names.dropna())), (k, 0.03), ha="center", fontsize=7.5,
                    color="white")
    ax.set(title=title, ylabel="Macro F1 of the worst group", xlabel="Demographic attribute", ylim=(0, 1))
    ax.legend(loc="upper right", fontsize=8.5)
    return _save(fig, name)


def plot_delta_ci(boot: pd.DataFrame, stats: list[str], labels: dict, title: str, name: str) -> Path:
    """Forest plot: paired difference (mitigated - baseline) with 95% bootstrap CI."""
    d = boot[boot.model.str.startswith("delta:") & boot.statistic.isin(stats)].copy()
    d["model_name"] = d["model"].str.extract(r"delta:(\w+)-")[0]
    models = list(dict.fromkeys(d["model_name"]))
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(stats) * len(models) + 1.6))
    y = 0
    ticks, tlabels = [], []
    for s in stats:
        for m in models:
            r = d[(d.statistic == s) & (d.model_name == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(r.estimate, y, xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt="o",
                        color=MODEL_COLOR[m], ms=6, capsize=3, lw=1.6)
            y += 1
        ticks.append(y - (len(models) + 1) / 2)
        tlabels.append(labels.get(s, s))
        y += 0.6
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tlabels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set(title=title, xlabel="Change versus baseline (model minus baseline), 95% speaker-bootstrap CI")
    handles = [plt.Line2D([], [], color=MODEL_COLOR[m], marker="o", ls="", label=MODEL_LABEL[m]) for m in models]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5)
    return _save(fig, name)


# =========================================================================== XAI
def plot_family_importance(fam: pd.DataFrame, title: str, name: str) -> Path:
    """fam: columns model, family, share_total_%, mean_abs_shap_per_channel."""
    models = list(dict.fromkeys(fam["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    grouped_bars(axes[0], fam, "family", "model", "share_total_%", MODEL_COLOR, MODEL_LABEL, hue_order=models,
                 order=list(C.FAMILIES), fmt="{:.1f}")
    axes[0].set(title="Share of total |SHAP| per feature family", ylabel="% of total attribution", xlabel="Feature family")
    grouped_bars(axes[1], fam, "family", "model", "mean_abs_shap_per_channel", MODEL_COLOR, MODEL_LABEL,
                 hue_order=models, order=list(C.FAMILIES), fmt="{:.4f}")
    axes[1].set(title="Average |SHAP| of ONE channel in each family", ylabel="Mean |SHAP| per channel",
                xlabel="Feature family")
    axes[0].legend(fontsize=8.5)
    fig.suptitle(title, fontweight="bold")
    return _save(fig, name)


def plot_top_channels(ch: pd.DataFrame, title: str, name: str, top: int = 20) -> Path:
    d = ch.sort_values("mean_abs_shap", ascending=False).head(top)[::-1]
    fam_color = {"MFCC": PALETTE[0], "Delta-MFCC": PALETTE[2], "Pitch": PALETTE[6], "Energy": PALETTE[1]}
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.barh(d["channel"], d["mean_abs_shap"], color=[fam_color[f] for f in d["family"]], height=0.65)
    ax.set(title=title, xlabel="Mean |SHAP| (predicted class, averaged over clips and frames)", ylabel="Feature channel")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in fam_color.values()]
    ax.legend(handles, fam_color.keys(), loc="lower right", title="Family")
    return _save(fig, name)


def plot_family_by_emotion(tab: pd.DataFrame, title: str, name: str) -> Path:
    """tab: rows emotion, columns families (share of total |SHAP| in %)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    im = ax.imshow(tab.values, cmap=SEQ_CMAP, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if v > tab.values.max() * 0.6 else TEXT)
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels(tab.columns)
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels(tab.index)
    ax.grid(False)
    ax.set(title=title, xlabel="Feature family", ylabel="Predicted emotion")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="% of total |SHAP|")
    return _save(fig, name)


def plot_time_profile(tp: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.3))
    for m, d in tp.groupby("model", sort=False):
        ax.plot(d["position_%"], d["abs_shap"] / d["abs_shap"].mean(), color=MODEL_COLOR[m], lw=2, marker="o", ms=3,
                label=MODEL_LABEL[m])
    ax.axhline(1, color=MUTED, lw=0.8, ls="--")
    ax.set(title="Where in the utterance does the evidence come from?", xlabel="Position in the speech (% of trimmed length)",
           ylabel="Relative |SHAP| (1 = clip average)")
    ax.legend()
    return _save(fig, name)


def plot_shap_examples(examples: list[dict], name: str) -> Path:
    """examples: dicts with keys title, shap (channels x frames), n_frames, f0 (Hz), energy (dB)."""
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(4.4 * n, 6.2), gridspec_kw={"height_ratios": [2.4, 1]}, squeeze=False)
    for k, ex in enumerate(examples):
        nf = ex["n_frames"]
        s = ex["shap"][:, :nf]
        lim = np.percentile(np.abs(s), 99.5) or 1e-6
        ax = axes[0, k]
        im = ax.imshow(s, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower",
                       extent=[0, nf / 100, 0, C.N_CHANNELS], interpolation="nearest")
        for y0 in [C.N_MFCC, 2 * C.N_MFCC, 2 * C.N_MFCC + 2]:
            ax.axhline(y0, color=TEXT, lw=0.6)
        ax.set_yticks([C.N_MFCC / 2, 1.5 * C.N_MFCC, 2 * C.N_MFCC + 2])
        ax.set_yticklabels(["MFCC", "dMFCC", "Pitch+\nEnergy"], fontsize=8)
        ax.grid(False)
        ax.set_title(ex["title"], fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="SHAP (red = supports prediction)")
        ax2 = axes[1, k]
        t = np.arange(nf) / 100
        f0 = ex["f0"][:nf]
        if np.isfinite(f0).any():
            ax2.plot(t, f0, color=PALETTE[6], lw=1.8, label="F0 (Hz)")
        else:
            ax2.set_yticks([])
            ax2.text(0.02, 0.85, "pYIN found no voiced frame", transform=ax2.transAxes, fontsize=8, color=PALETTE[6])
        ax2.set_ylabel("F0 (Hz)", color=PALETTE[6])
        ax3 = ax2.twinx()
        ax3.plot(t, ex["energy"][:nf], color=PALETTE[1], lw=1.2, label="Energy (dB)")
        ax3.set_ylabel("Energy (dB)", color=PALETTE[1])
        ax3.grid(False)
        ax2.set_xlabel("Time (s)")
    fig.suptitle("SHAP explanations of individual test predictions (top: attribution map, bottom: pitch and energy contours)",
                 fontweight="bold")
    return _save(fig, name)


def plot_pitch_dependence(dep: pd.DataFrame, name: str) -> Path:
    emos = [e for e in ["ANG", "HAP", "NEU", "SAD"] if (dep["pred"] == e).sum() >= 5]
    fig, axes = plt.subplots(1, len(emos), figsize=(3.4 * len(emos), 3.5), sharex=True, squeeze=False)
    for ax, e in zip(axes[0], emos):
        for s in C.SEX_GROUPS:
            d = dep[(dep.sex == s) & (dep.pred == e)]
            ax.scatter(d["mean_logF0_z"], d["pitch_shap"], s=16, alpha=0.75, color=SEX_COLOR[s], label=s,
                       edgecolors="white", linewidths=0.4)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(title=f"Predicted '{C.EMOTION_NAMES[e]}'", xlabel="Mean log-F0 of clip (z-score)",
               ylabel="Pitch SHAP for the prediction")
    axes[0, 0].legend(title="Sex")
    fig.suptitle("SHAP dependence: does the speaker's pitch level support the predicted emotion? (baseline)",
                 fontweight="bold")
    return _save(fig, name)


def plot_occlusion(occ: pd.DataFrame, name: str) -> Path:
    d = occ[occ.occluded != "none (full model)"].copy()
    d["family"] = d["occluded"].str.replace("without ", "", regex=False)
    colors = {"all": PALETTE[0], "Female": SEX_COLOR["Female"], "Male": SEX_COLOR["Male"]}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grouped_bars(ax, d, "family", "group", "f1_drop", colors, {"all": "All test clips"}, order=list(C.FAMILIES),
                 hue_order=["all", "Female", "Male"], fmt="{:.3f}")
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.set(title="Occlusion check: drop in macro-F1 when one feature family is removed (baseline)",
           xlabel="Feature family removed", ylabel="Macro-F1 drop")
    ax.legend()
    return _save(fig, name)


# =========================================================================== errors
def plot_confusion_pairs(cp: pd.DataFrame, name: str) -> Path:
    d = cp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(d["true"] + " -> " + d["pred"], d["%_of_true_class"], color=PALETTE[0], height=0.6)
    for y, (v, n) in enumerate(zip(d["%_of_true_class"], d["n_errors"])):
        ax.annotate(f"{v:.1f}% ({n})", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(title="Most frequent confusions (baseline, test set)", xlabel="% of the true class misclassified this way",
           ylabel="True -> predicted")
    return _save(fig, name)


def plot_speaker_accuracy(sa: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    groups = [g for g in (C.RACE_GROUPS + ["Unknown"]) if g in set(sa.race)]
    rng = np.random.default_rng(0)
    for k, g in enumerate(groups):
        for s in C.SEX_GROUPS:
            d = sa[(sa.race == g) & (sa.sex == s)]
            x = k + (0.18 if s == "Male" else -0.18) + rng.uniform(-0.06, 0.06, len(d))
            ax.scatter(x, d["accuracy"], s=40, color=SEX_COLOR[s], edgecolors="white", linewidths=0.6,
                       label=s if k == 0 else None)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set(title="Per-speaker accuracy of the baseline (each dot = one test actor)", ylabel="Accuracy on that actor's clips",
           xlabel="Race group", ylim=(0, 1))
    ax.legend(title="Sex")
    return _save(fig, name)


def plot_human_vs_model(hm: pd.DataFrame, attr: str, name: str, title: str) -> Path:
    d = hm.melt(id_vars=attr, value_vars=["human_accuracy", "model_accuracy"], var_name="who", value_name="acc")
    d["who"] = d["who"].map({"human_accuracy": "Human listeners (audio only)", "model_accuracy": "Baseline CNN"})
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    grouped_bars(ax, d, attr, "who", "acc", {"Human listeners (audio only)": PALETTE[3], "Baseline CNN": PALETTE[0]},
                 fmt="{:.2f}")
    ax.set(title=title, ylabel="Accuracy vs intended emotion", xlabel="", ylim=(0, 1))
    ax.legend(loc="upper right", fontsize=8.5)
    return _save(fig, name)


def plot_intensity(er: pd.DataFrame, name: str) -> Path:
    order = ["LO", "MD", "HI", "XX"]
    d = er.set_index("intensity").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bars = ax.bar([f"{C.INTENSITY_NAMES[i]}\n(n={int(n)})" for i, n in zip(d.intensity, d.n_clips)],
                  1 - d["error_rate"], color=PALETTE[0], width=0.55)
    _bar_labels(ax, bars, "{:.2f}")
    ax.set(title="Baseline accuracy by emotional intensity (test set)", ylabel="Accuracy", xlabel="Intensity level",
           ylim=(0, 1))
    return _save(fig, name)
