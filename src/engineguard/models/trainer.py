"""Training, prediction and latency measurement for the sequence models.

Training runs a fixed number of epochs with a cosine learning-rate schedule and
no early stopping, so the final models never look at test engines. Each epoch
draws ``windows_per_epoch`` windows at random from the training pool.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from engineguard.sequences import SequenceSet


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fit(
    model: nn.Module,
    data: SequenceSet,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    windows_per_epoch: int,
    y_scale: float,
    seed: int,
    device: torch.device,
    log=print,
) -> list[float]:
    """Train in place; returns the mean training loss of each epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()
    per_epoch = min(windows_per_epoch, len(data))
    steps = epochs * int(np.ceil(per_epoch / batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.1)
    history = []
    for epoch in range(epochs):
        idx = rng.choice(len(data), size=per_epoch, replace=False)
        losses = []
        for start in range(0, per_epoch, batch_size):
            xb, yb = data.batch(idx[start:start + batch_size])
            xb = torch.from_numpy(xb).to(device)
            yb = torch.from_numpy(yb / y_scale).to(device)
            loss = nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        if log and (epoch == 0 or (epoch + 1) % max(1, epochs // 5) == 0):
            rmse = np.sqrt(history[-1]) * y_scale
            log(f"    epoch {epoch + 1}/{epochs}  train RMSE ~ {rmse:.2f}")
    return history


@torch.no_grad()
def predict(model: nn.Module, data: SequenceSet, *, batch_size: int, y_scale: float,
            device: torch.device) -> np.ndarray:
    model.to(device).eval()
    out = []
    for start in range(0, len(data), batch_size):
        xb, _ = data.batch(np.arange(start, min(start + batch_size, len(data))))
        out.append(model(torch.from_numpy(xb).to(device)).float().cpu().numpy())
    return np.concatenate(out) * y_scale if out else np.empty(0)


@torch.no_grad()
def cpu_latency_ms(model: nn.Module, n_ch: int, length: int, runs: int = 50) -> float:
    """Median wall time of one single-window prediction on CPU, one thread."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = model.to("cpu").eval()
        x = torch.randn(1, length, n_ch)
        for _ in range(5):
            model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(times))
    finally:
        torch.set_num_threads(threads)
