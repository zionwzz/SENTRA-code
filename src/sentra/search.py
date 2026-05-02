from __future__ import annotations

import copy
from pathlib import Path

import torch

try:
    import optuna
except Exception:
    optuna = None

from .dataset import make_loaders
from .model import FixedTeacherMaskedGlobalChannelLatentModel
from .train import train_selection
from .utils import json_dump, seed_everything


def _suggest_optimization(trial, trial_cfg):
    trial_cfg.training.lr = float(trial.suggest_float("lr", 1e-6, 1e-5, log=True))
    trial_cfg.training.weight_decay = float(trial.suggest_float("weight_decay", 1e-6, 3e-3, log=True))
    trial_cfg.training.loss_cos_lambda = float(trial.suggest_float("loss_cos_lambda", 0.1, 2.0))
    trial_cfg.training.batch_train = int(trial.suggest_categorical("batch_train", [16, 32, 64, 128]))


def _suggest_student_attention(trial, trial_cfg):
    emb_dim = int(trial_cfg.model.emb_dim)
    valid_heads = [h for h in [1, 2, 4, 8] if emb_dim % h == 0]
    trial_cfg.model.graph_heads = int(trial.suggest_categorical("graph_heads", valid_heads))


def run_optuna_search(
    cfg,
    prepared,
    train_meta,
    val_meta,
    trainval_meta,
    test_meta,
    device,
):

    if optuna is None:
        raise RuntimeError("Optuna requested but not installed")

    study = optuna.create_study(direction="minimize")

    def objective(trial):
        trial_cfg = copy.deepcopy(cfg)
        trial_seed = int(cfg.seed) + int(trial.number)
        seed_everything(trial_seed)
        trial.set_user_attr("trial_seed", trial_seed)

        _suggest_optimization(trial, trial_cfg)
        _suggest_student_attention(trial, trial_cfg)

        train_loader, val_loader, _, trainval_loader = make_loaders(
            train_meta=train_meta,
            val_meta=val_meta,
            test_meta=test_meta,
            trainval_meta=trainval_meta,
            prepared=prepared,
            training_cfg=trial_cfg.training,
            device=device,
            loader_seed=trial_seed,
        )
        del trainval_loader

        model = FixedTeacherMaskedGlobalChannelLatentModel(
            channel_names=prepared.channel_names,
            group_names=prepared.group_names,
            group_to_ch=prepared.group_to_ch,
            teacher_checkpoint=trial_cfg.teacher_checkpoint,
            model_cfg=trial_cfg.model,
        ).to(device)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(trial_cfg.training.lr),
            weight_decay=float(trial_cfg.training.weight_decay),
        )

        best_val_loss, _, _ = train_selection(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=int(trial_cfg.training.epochs),
            grad_clip=float(trial_cfg.training.grad_clip),
            patience=int(trial_cfg.training.patience),
            loss_cos_lambda=float(trial_cfg.training.loss_cos_lambda),
            device=device,
            verbose=False,
        )

        return float(best_val_loss)

    study.optimize(objective, n_trials=int(cfg.optuna.n_trials))

    best_params = study.best_trial.params
    best_trial_seed = int(study.best_trial.user_attrs.get("trial_seed", int(cfg.seed) + int(study.best_trial.number)))

    if "lr" in best_params:
        cfg.training.lr = float(best_params["lr"])
    if "weight_decay" in best_params:
        cfg.training.weight_decay = float(best_params["weight_decay"])
    if "loss_cos_lambda" in best_params:
        cfg.training.loss_cos_lambda = float(best_params["loss_cos_lambda"])
    if "batch_train" in best_params:
        cfg.training.batch_train = int(best_params["batch_train"])
    if "graph_heads" in best_params:
        cfg.model.graph_heads = int(best_params["graph_heads"])

    payload = {
        "best_value": float(study.best_value),
        "best_params": best_params,
        "best_trial_number": int(study.best_trial.number),
        "best_trial_seed": best_trial_seed,
        "n_trials": int(len(study.trials)),
        "fixed_teacher_coupled_model_params": {
            "stem_dim": int(cfg.model.stem_dim),
            "emb_dim": int(cfg.model.emb_dim),
            "tcn_hidden": int(cfg.model.tcn_hidden),
            "tcn_levels": int(cfg.model.tcn_levels),
            "target_dim": int(cfg.model.target_dim),
            "id_bias_scale": float(cfg.model.id_bias_scale),
            "freeze_teacher_projector": bool(cfg.model.freeze_teacher_projector),
        },
    }

    best_cfg_path = str(Path(cfg.output_dir) / "optuna_best_config.json")
    json_dump(payload, best_cfg_path)

    return cfg, payload, best_cfg_path
