"""Training loop: weighted cross-entropy, AdamW, LR scheduling, early stopping, checkpointing.

The SAME loop trains every model; only the per-sample weights (reweighting) or the
adversarial heads (extension) change. That keeps the before/after comparison fair.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from . import config as C
from .model import EmotionCNN, count_parameters


def get_device() -> torch.device:
    import os
    want = os.environ.get("FAIRVOICE_DEVICE", C.TRAIN["device"])
    if want == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Light SpecAugment-style masking (one time block + one channel block per clip)."""
    x = x.clone()
    B, Ch, T = x.shape
    tw = torch.randint(0, C.TRAIN["time_mask_frames"] + 1, (B,), generator=gen)
    t0 = torch.randint(0, T, (B,), generator=gen)
    cw = torch.randint(0, C.TRAIN["channel_mask"] + 1, (B,), generator=gen)
    c0 = torch.randint(0, Ch, (B,), generator=gen)
    for i in range(B):
        x[i, :, t0[i]:t0[i] + tw[i]] = 0.0
        x[i, c0[i]:c0[i] + cw[i], :] = 0.0
    return x


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size])).to(dev)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def train_model(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, *, seed: int,
                weights: np.ndarray | None = None, adv_sex: np.ndarray | None = None,
                adv_race: np.ndarray | None = None, adv_lambda: float = 0.0,
                verbose: bool = True) -> tuple[EmotionCNN, pd.DataFrame]:
    """Train one CNN and return (best model by validation macro-F1, per-epoch history)."""
    set_seed(seed)
    torch.set_num_threads(8)
    adversarial = adv_sex is not None
    dev = get_device()
    model = EmotionCNN(n_adv_sex=len(C.SEX_GROUPS) if adversarial else 0,
                       n_adv_race=len(C.RACE_GROUPS) if adversarial else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.TRAIN["learning_rate"], weight_decay=C.TRAIN["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=C.TRAIN["lr_factor"],
                                                       patience=C.TRAIN["lr_patience"])
    ce = nn.CrossEntropyLoss(reduction="none")
    ce_adv = nn.CrossEntropyLoss(ignore_index=-1)
    w_all = torch.ones(len(y_tr)) if weights is None else torch.from_numpy(weights.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    Xv = torch.from_numpy(X_va).to(dev)
    yv = torch.from_numpy(y_va).to(dev)
    sex_t = torch.from_numpy(adv_sex) if adversarial else None
    race_t = torch.from_numpy(adv_race) if adversarial else None

    best_f1, best_state, wait, rows = -1.0, None, 0, []
    for epoch in range(1, C.TRAIN["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        # Ganin et al. schedule: adversarial strength ramps up from 0 to adv_lambda
        p = epoch / C.TRAIN["max_epochs"]
        model.grl_lambda = adv_lambda * (2 / (1 + np.exp(-10 * p)) - 1)
        perm = torch.randperm(len(y_tr), generator=gen)
        tot_loss = tot_w = correct = 0.0
        for i in range(0, len(perm), C.TRAIN["batch_size"]):
            b = perm[i:i + C.TRAIN["batch_size"]]
            xb = augment(torch.from_numpy(X_tr[b.numpy()]), gen).to(dev)
            yb = torch.from_numpy(y_tr[b.numpy()]).to(dev)
            wb = w_all[b].to(dev)
            if adversarial:
                logits, s_logits, r_logits = model.forward_with_adversary(xb)
                loss = (ce(logits, yb) * wb).sum() / wb.sum()
                loss = loss + ce_adv(s_logits, sex_t[b].to(dev)) + ce_adv(r_logits, race_t[b].to(dev))
            else:
                logits = model(xb)
                loss = (ce(logits, yb) * wb).sum() / wb.sum()   # weighted mean cross-entropy
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float((ce(logits.detach(), yb)).sum())
            tot_w += len(b)
            correct += float((logits.argmax(1) == yb).sum())

        # ---- validation (unweighted: we measure real performance)
        model.eval()
        with torch.no_grad():
            v_logits = torch.cat([model(Xv[j:j + 256]) for j in range(0, len(Xv), 256)])
            v_loss = float(nn.functional.cross_entropy(v_logits, yv))
            v_pred = v_logits.argmax(1).cpu().numpy()
        v_acc = float((v_pred == y_va).mean())
        v_f1 = float(f1_score(y_va, v_pred, average="macro"))
        sched.step(v_f1)
        rows.append({"epoch": epoch, "train_loss": tot_loss / tot_w, "train_acc": correct / tot_w,
                     "val_loss": v_loss, "val_acc": v_acc, "val_macro_f1": v_f1,
                     "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        if verbose:
            print(f"    epoch {epoch:2d}  train loss {rows[-1]['train_loss']:.3f} acc {rows[-1]['train_acc']:.3f} | "
                  f"val loss {v_loss:.3f} acc {v_acc:.3f} F1 {v_f1:.3f}")
        if v_f1 > best_f1 + 1e-4:
            best_f1, wait = v_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C.TRAIN["early_stopping_patience"]:
                if verbose:
                    print(f"    early stopping at epoch {epoch} (best val macro-F1 {best_f1:.3f})")
                break
    model = model.cpu()
    model.load_state_dict(best_state)
    model.eval()
    hist = pd.DataFrame(rows)
    hist["best"] = hist["val_macro_f1"] == hist["val_macro_f1"].max()
    return model, hist


# --------------------------------------------------------------------------- saving / loading
def save_model(model: EmotionCNN, out_dir: Path, *, method: str, seed: int, norm_mean: np.ndarray,
               norm_std: np.ndarray, history: pd.DataFrame, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {"n_channels": C.N_CHANNELS, "n_classes": len(C.EMOTIONS),
              "n_adv_sex": len(C.SEX_GROUPS) if model.adv_sex is not None else 0,
              "n_adv_race": len(C.RACE_GROUPS) if model.adv_race is not None else 0}
    torch.save({"state_dict": model.state_dict(), "model_kwargs": kwargs,
                "norm_mean": norm_mean, "norm_std": norm_std, "emotions": C.EMOTIONS,
                "channel_names": C.CHANNEL_NAMES, "method": method, "seed": seed}, out_dir / "model.pt")
    history.to_csv(out_dir / "training_history.csv", index=False)
    cfg = {"method": method, "description": C.METHODS[method], "seed": seed,
           "architecture": "EmotionCNN (4 x Conv1d blocks + mean/max pooling + MLP)",
           "trainable_parameters": count_parameters(model), "model_kwargs": kwargs,
           "training": C.TRAIN, "mitigation": C.MITIGATION, "features": C.FEATURES,
           "emotions": C.EMOTIONS, "best_epoch": int(history.loc[history["best"], "epoch"].iloc[0]),
           "epochs_run": int(len(history))} | (extra or {})
    (out_dir / "model_config.json").write_text(json.dumps(cfg, indent=2, default=str))


def load_model(model_dir: Path) -> tuple[EmotionCNN, dict]:
    ckpt = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=False)
    model = EmotionCNN(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
