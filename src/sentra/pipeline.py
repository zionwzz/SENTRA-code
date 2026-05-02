from dataclasses import dataclass
from pathlib import Path

import torch

from .dataset import concat_meta, make_loaders, stack_meta_from_subjects
from .graphs import extract_attention_graph_outputs, save_attention_graph_npz
from .model import FixedTeacherMaskedGlobalChannelLatentModel, export_trained_model_artifact
from .preprocess import prepare_subjects
from .search import run_optuna_search
from .splits import resolve_subject_splits
from .teacher import create_global_teacher_artifact, export_teacher_artifact
from .train import evaluate_full, refit_model, train_selection
from .utils import choose_device, ensure_dir, json_dump, seed_everything, stabilize_torch_runtime
from .visuals import save_loss_curve


@dataclass
class PipelineOutputs:
    output_dir: str
    loss_curve_path: str
    selection_checkpoint_path: str
    refit_checkpoint_path: str
    trained_model_artifact_path: str
    attention_npz_path: str
    summary_json_path: str
    optuna_best_cfg_path: str | None


def _resolve_teacher_artifact(cfg):
    teacher_source = getattr(cfg, "teacher_checkpoint", None)
    teacher_subdir = getattr(getattr(cfg, "teacher", None), "artifact_subdir", "teachers") or "teachers"

    if teacher_source is not None and str(teacher_source).strip() not in {"", "null", "None"}:
        teacher_dir = Path(cfg.output_dir) / str(teacher_subdir)
        teacher_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = teacher_dir / "resolved_teacher_artifact.pt"
        export_teacher_artifact(str(teacher_source), str(resolved_path))
        return str(resolved_path)

    return create_global_teacher_artifact(cfg, cfg.output_dir)


def run_pipeline(subjects, cfg):
    ensure_dir(cfg.output_dir)

    seed_everything(int(cfg.seed))

    device = choose_device(cfg.training.device)
    stabilize_torch_runtime(device)

    split_info = resolve_subject_splits(
        subject_ids=[s.subject_id for s in subjects],
        train_subject_ids=cfg.split.train_subject_ids,
        val_subject_ids=cfg.split.val_subject_ids,
        test_subject_ids=cfg.split.test_subject_ids,
        seed=int(cfg.data.split_seed),
        train_frac=float(cfg.data.train_frac),
        val_frac=float(cfg.data.val_frac),
        test_frac=float(cfg.data.test_frac),
    )

    prepared = prepare_subjects(
        subjects=subjects,
        sensor_structure=cfg.sensor_structure,
        data_cfg=cfg.data,
        train_subject_ids=split_info["train_subject_ids"],
        val_subject_ids=split_info["val_subject_ids"],
        test_subject_ids=split_info["test_subject_ids"],
        output_dir=cfg.output_dir,
        verbose=True,
    )

    teacher_artifact_path = _resolve_teacher_artifact(cfg)
    cfg.teacher_checkpoint = str(teacher_artifact_path)

    train_meta = stack_meta_from_subjects(prepared, prepared.train_subject_ids)
    val_meta = stack_meta_from_subjects(prepared, prepared.val_subject_ids)
    test_meta = stack_meta_from_subjects(prepared, prepared.test_subject_ids)
    trainval_meta = concat_meta(train_meta, val_meta)

    optuna_best_cfg_path = None
    optuna_payload = None
    winning_trial_seed = int(cfg.seed)

    if bool(cfg.optuna.enabled):
        cfg, optuna_payload, optuna_best_cfg_path = run_optuna_search(
            cfg=cfg,
            prepared=prepared,
            train_meta=train_meta,
            val_meta=val_meta,
            trainval_meta=trainval_meta,
            test_meta=test_meta,
            device=device,
        )
        winning_trial_seed = int(optuna_payload.get("best_trial_seed", int(cfg.seed)))

    seed_everything(winning_trial_seed)

    train_loader, val_loader, test_loader, trainval_loader = make_loaders(
        train_meta=train_meta,
        val_meta=val_meta,
        test_meta=test_meta,
        trainval_meta=trainval_meta,
        prepared=prepared,
        training_cfg=cfg.training,
        device=device,
        loader_seed=winning_trial_seed,
    )

    model_sel = FixedTeacherMaskedGlobalChannelLatentModel(
        channel_names=prepared.channel_names,
        group_names=prepared.group_names,
        group_to_ch=prepared.group_to_ch,
        teacher_checkpoint=teacher_artifact_path,
        model_cfg=cfg.model,
    ).to(device)

    optim_sel = torch.optim.AdamW(
        [p for p in model_sel.parameters() if p.requires_grad],
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )

    best_val_loss, best_epoch, history_sel = train_selection(
        model=model_sel,
        optimizer=optim_sel,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=int(cfg.training.epochs),
        grad_clip=float(cfg.training.grad_clip),
        patience=int(cfg.training.patience),
        loss_cos_lambda=float(cfg.training.loss_cos_lambda),
        device=device,
        verbose=True,
    )

    loss_curve_path = str(Path(cfg.output_dir) / "selection_loss_curve.png")
    save_loss_curve(history_sel, loss_curve_path)

    selection_checkpoint_path = str(Path(cfg.output_dir) / "selection_checkpoint.pt")
    torch.save(model_sel.state_dict(), selection_checkpoint_path)

    refit_epochs = int(best_epoch if best_epoch > 0 else cfg.training.epochs)

    del optim_sel
    del model_sel

    if device.type == "cuda":
        torch.cuda.empty_cache()

    seed_everything(winning_trial_seed)

    model_refit = FixedTeacherMaskedGlobalChannelLatentModel(
        channel_names=prepared.channel_names,
        group_names=prepared.group_names,
        group_to_ch=prepared.group_to_ch,
        teacher_checkpoint=teacher_artifact_path,
        model_cfg=cfg.model,
    ).to(device)

    optim_refit = torch.optim.AdamW(
        [p for p in model_refit.parameters() if p.requires_grad],
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )

    history_refit = refit_model(
        model=model_refit,
        optimizer=optim_refit,
        trainval_loader=trainval_loader,
        refit_epochs=refit_epochs,
        grad_clip=float(cfg.training.grad_clip),
        loss_cos_lambda=float(cfg.training.loss_cos_lambda),
        device=device,
        verbose=True,
    )

    test_stats = evaluate_full(
        model=model_refit,
        loader=test_loader,
        loss_cos_lambda=float(cfg.training.loss_cos_lambda),
        device=device,
    )

    refit_checkpoint_path = str(Path(cfg.output_dir) / "refit_checkpoint.pt")
    torch.save(model_refit.state_dict(), refit_checkpoint_path)

    trained_model_artifact_path = str(Path(cfg.output_dir) / "trained_model_artifact.pt")
    export_trained_model_artifact(
        model=model_refit,
        output_path=trained_model_artifact_path,
        model_cfg=cfg.model,
        channel_names=prepared.channel_names,
        group_names=prepared.group_names,
        group_to_ch=prepared.group_to_ch,
        teacher_checkpoint=teacher_artifact_path,
        metadata={
            "experiment_name": cfg.experiment_name,
            "teacher_artifact_path": str(teacher_artifact_path),
            "sensor_structure": {str(k): list(v) for k, v in cfg.sensor_structure.items()},
            "label_names": list(prepared.label_names),
            "data_cfg": {
                "target_hz": float(cfg.data.target_hz),
                "window_sec": float(cfg.data.window_sec),
                "stride_sec": float(cfg.data.stride_sec),
            },
            "split_subject_ids": {
                "train": list(map(int, prepared.train_subject_ids)),
                "val": list(map(int, prepared.val_subject_ids)),
                "test": list(map(int, prepared.test_subject_ids)),
            },
            "winning_trial_seed": int(winning_trial_seed),
            "best_val_full_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "test_full_loss": float(test_stats["loss"]),
        },
    )

    extracted = extract_attention_graph_outputs(
        model=model_refit,
        meta_eval=test_meta,
        prepared=prepared,
        batch_size=int(cfg.training.batch_eval),
        num_workers=int(cfg.training.num_workers),
        device=device,
    )

    attention_npz_path = str(Path(cfg.output_dir) / "test_attention_graph.npz")
    save_attention_graph_npz(
        output_path=attention_npz_path,
        extracted=extracted,
        prepared=prepared,
        split_name="test",
        experiment_name=cfg.experiment_name or "sentra_experiment",
        target_hz=float(cfg.data.target_hz),
        window_sec=float(cfg.data.window_sec),
        stride_sec=float(cfg.data.stride_sec),
    )

    summary = {
        "experiment_name": cfg.experiment_name,
        "device": str(device),
        "teacher_artifact_path": str(teacher_artifact_path),
        "prepared_cache_dir": str(prepared.split_cache_dir),
        "prepared_train_subject_ids": list(map(int, prepared.train_subject_ids)),
        "prepared_val_subject_ids": list(map(int, prepared.val_subject_ids)),
        "prepared_test_subject_ids": list(map(int, prepared.test_subject_ids)),
        "best_val_full_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "refit_epochs": int(refit_epochs),
        "test_full_loss": float(test_stats["loss"]),
        "test_full_huber": float(test_stats["huber"]),
        "test_full_cosine": float(test_stats["cosine"]),
        "loss_curve_path": loss_curve_path,
        "selection_checkpoint_path": selection_checkpoint_path,
        "refit_checkpoint_path": refit_checkpoint_path,
        "trained_model_artifact_path": trained_model_artifact_path,
        "attention_npz_path": attention_npz_path,
        "optuna_best_cfg_path": optuna_best_cfg_path,
        "winning_trial_seed": int(winning_trial_seed),
        "optuna_payload": optuna_payload,
    }

    summary_json_path = str(Path(cfg.output_dir) / "run_summary.json")
    json_dump(summary, summary_json_path)

    return PipelineOutputs(
        output_dir=str(cfg.output_dir),
        loss_curve_path=loss_curve_path,
        selection_checkpoint_path=selection_checkpoint_path,
        refit_checkpoint_path=refit_checkpoint_path,
        trained_model_artifact_path=trained_model_artifact_path,
        attention_npz_path=attention_npz_path,
        summary_json_path=summary_json_path,
        optuna_best_cfg_path=optuna_best_cfg_path,
    )
