from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _ensure_finite_tensor(name: str, x: torch.Tensor) -> None:
    if not torch.isfinite(x).all():
        raise RuntimeError(f"Non-finite tensor encountered: {name}")


def masked_latent_loss_per_example(
    t_hat: torch.Tensor,
    t_target: torch.Tensor,
    cos_lambda: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    huber = F.smooth_l1_loss(t_hat, t_target, reduction="none").mean(dim=-1)
    cosine = 1.0 - F.cosine_similarity(t_hat, t_target, dim=-1, eps=eps)
    loss = huber + float(cos_lambda) * cosine
    return loss, huber, cosine


@torch.no_grad()
def evaluate_full(model, loader, loss_cos_lambda: float, device: torch.device) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    total_huber = 0.0
    total_cosine = 0.0
    n_total = 0

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        _ensure_finite_tensor("eval/x", x)

        out = model.predict_all_masked_tasks(x)
        _ensure_finite_tensor("eval/t_hat_all", out["t_hat_all"])
        _ensure_finite_tensor("eval/t_target_all", out["t_target_all"])

        loss_task, huber_task, cosine_task = masked_latent_loss_per_example(
            out["t_hat_all"], out["t_target_all"], cos_lambda=float(loss_cos_lambda)
        )

        _ensure_finite_tensor("eval/loss_task", loss_task)
        _ensure_finite_tensor("eval/huber_task", huber_task)
        _ensure_finite_tensor("eval/cosine_task", cosine_task)

        total_loss += loss_task.mean(dim=1).sum().item()
        total_huber += huber_task.mean(dim=1).sum().item()
        total_cosine += cosine_task.mean(dim=1).sum().item()
        n_total += x.shape[0]

    if n_total == 0:
        return {"loss": float("nan"), "huber": float("nan"), "cosine": float("nan")}

    return {
        "loss": float(total_loss / n_total),
        "huber": float(total_huber / n_total),
        "cosine": float(total_cosine / n_total),
    }


def train_selection(
    model,
    optimizer,
    train_loader,
    val_loader,
    epochs: int,
    grad_clip: float,
    patience: int,
    loss_cos_lambda: float,
    device: torch.device,
    verbose: bool = True,
) -> Tuple[float, int, Dict[str, List[float]]]:

    best_score = float("inf")
    best_epoch = 0
    best_state = None
    bad = 0

    history = {
        "train_full_loss": [],
        "train_full_huber": [],
        "train_full_cosine": [],
        "val_full_loss": [],
        "val_full_huber": [],
        "val_full_cosine": [],
        "lr": [],
    }

    for epoch in range(1, int(epochs) + 1):

        model.train()

        train_loss_epoch = []
        train_huber_epoch = []
        train_cos_epoch = []

        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            _ensure_finite_tensor("train/x", x)

            optimizer.zero_grad(set_to_none=True)

            out = model.forward_all_masked_tasks(x)
            _ensure_finite_tensor("train/t_hat_all", out["t_hat_all"])
            _ensure_finite_tensor("train/t_target_all", out["t_target_all"])

            loss_task, huber_task, cosine_task = masked_latent_loss_per_example(
                out["t_hat_all"], out["t_target_all"], cos_lambda=float(loss_cos_lambda)
            )
            _ensure_finite_tensor("train/loss_task", loss_task)
            _ensure_finite_tensor("train/huber_task", huber_task)
            _ensure_finite_tensor("train/cosine_task", cosine_task)

            loss = loss_task.mean()
            _ensure_finite_tensor("train/loss", loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))

            optimizer.step()

            train_loss_epoch.append(float(loss.item()))
            train_huber_epoch.append(float(huber_task.mean().item()))
            train_cos_epoch.append(float(cosine_task.mean().item()))

        val_stats = evaluate_full(
            model=model,
            loader=val_loader,
            loss_cos_lambda=float(loss_cos_lambda),
            device=device,
        )

        history["train_full_loss"].append(float(np.mean(train_loss_epoch)))
        history["train_full_huber"].append(float(np.mean(train_huber_epoch)))
        history["train_full_cosine"].append(float(np.mean(train_cos_epoch)))

        history["val_full_loss"].append(float(val_stats["loss"]))
        history["val_full_huber"].append(float(val_stats["huber"]))
        history["val_full_cosine"].append(float(val_stats["cosine"]))

        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if verbose:
            print(
                f"Epoch {epoch:03d} | "
                f"train_full {history['train_full_loss'][-1]:.5f} | "
                f"val_full {history['val_full_loss'][-1]:.5f} | "
                f"lr {history['lr'][-1]:.2e}"
            )

        current_score = float(val_stats["loss"])

        if current_score < best_score - 1e-6:
            best_score = current_score
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(patience):
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(best val_full {best_score:.5f} @ epoch {best_epoch})"
                    )
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return float(best_score), int(best_epoch), history


def refit_model(
    model,
    optimizer,
    trainval_loader,
    refit_epochs: int,
    grad_clip: float,
    loss_cos_lambda: float,
    device: torch.device,
    verbose: bool = True,
):

    history = {
        "train_full_loss": [],
        "train_full_huber": [],
        "train_full_cosine": [],
        "lr": [],
    }

    for epoch in range(1, int(refit_epochs) + 1):

        model.train()

        train_loss_epoch = []
        train_huber_epoch = []
        train_cos_epoch = []

        for batch in trainval_loader:

            x = batch["x"].to(device, non_blocking=True)
            _ensure_finite_tensor("refit/x", x)

            optimizer.zero_grad(set_to_none=True)

            out = model.forward_all_masked_tasks(x)
            _ensure_finite_tensor("refit/t_hat_all", out["t_hat_all"])
            _ensure_finite_tensor("refit/t_target_all", out["t_target_all"])

            loss_task, huber_task, cosine_task = masked_latent_loss_per_example(
                out["t_hat_all"], out["t_target_all"], cos_lambda=float(loss_cos_lambda)
            )
            _ensure_finite_tensor("refit/loss_task", loss_task)
            _ensure_finite_tensor("refit/huber_task", huber_task)
            _ensure_finite_tensor("refit/cosine_task", cosine_task)

            loss = loss_task.mean()
            _ensure_finite_tensor("refit/loss", loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))

            optimizer.step()

            train_loss_epoch.append(float(loss.item()))
            train_huber_epoch.append(float(huber_task.mean().item()))
            train_cos_epoch.append(float(cosine_task.mean().item()))

        history["train_full_loss"].append(float(np.mean(train_loss_epoch)))
        history["train_full_huber"].append(float(np.mean(train_huber_epoch)))
        history["train_full_cosine"].append(float(np.mean(train_cos_epoch)))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if verbose:
            print(
                f"[REFIT] Epoch {epoch:03d}/{int(refit_epochs)} | "
                f"train_full {history['train_full_loss'][-1]:.5f} | "
                f"lr {history['lr'][-1]:.2e}"
            )

    return history
