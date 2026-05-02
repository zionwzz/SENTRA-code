# src/sentra/io_utils.py

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from .config import (
    AnimationConfig,
    DataConfig,
    LabelDifferenceConfig,
    ModelConfig,
    OptunaConfig,
    PipelineConfig,
    SplitConfig,
    TeacherConfig,
    TrainingConfig,
)
from .records import ChannelRecord, LabelRecord, SessionRecord, SubjectRecord


def load_yaml(path: str | Path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(data, path: str | Path):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _extract_subject_id(name: str, regex: str | None = None) -> int:
    if regex:
        m = re.search(regex, name)
        if m:
            if m.groups():
                return int(m.group(1))
            return int(m.group(0))
    m = re.search(r"\d+", name)
    if m:
        return int(m.group(0))
    raise ValueError(f"Could not extract subject id from folder name: {name}")


def _extract_session_id(name: str, regex: str | None = None) -> str:
    if regex:
        m = re.search(regex, name)
        if m:
            if m.groups():
                return str(m.group(1))
            return str(m.group(0))
    return str(name)


def _channel_file_name(ch: dict) -> str:
    return str(ch.get("file", f"{ch['name']}.npy"))


def _label_file_name(lb: dict) -> str:
    return str(lb.get("file", f"{lb['name']}.npy"))


def _resolve_path(path_str: str | Path, *, base_dir: Path | None = None) -> str:
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return str(p.expanduser().resolve())


def _sensor_structure_from_channels(channels: List[dict]) -> Dict[str, List[str]]:
    sensor_structure: Dict[str, List[str]] = {}
    for ch in channels:
        sensor = str(ch["sensor"])
        name = str(ch["name"])
        sensor_structure.setdefault(sensor, []).append(name)
    return sensor_structure


def _validate_required_files_exist(base_dir: Path, channels: List[dict], labels: List[dict]):
    for ch in channels:
        path = base_dir / _channel_file_name(ch)
        if not path.exists():
            raise FileNotFoundError(f"Missing channel file: {path}")

    for lb in labels:
        path = base_dir / _label_file_name(lb)
        if not path.exists():
            raise FileNotFoundError(f"Missing label file: {path}")


def _dir_has_required_files(base_dir: Path, channels: List[dict], labels: List[dict]) -> bool:
    for ch in channels:
        if not (base_dir / _channel_file_name(ch)).exists():
            return False
    for lb in labels:
        if not (base_dir / _label_file_name(lb)).exists():
            return False
    return True


def _make_channel_record_from_path_spec(ch: dict, *, path_str: str) -> ChannelRecord:
    return ChannelRecord(
        name=str(ch["name"]),
        sensor=str(ch["sensor"]),
        hz=float(ch["hz"]),
        path=str(path_str),
    )


def _make_label_record_from_path_spec(lb: dict, *, path_str: str) -> LabelRecord:
    return LabelRecord(
        name=str(lb["name"]),
        hz=float(lb["hz"]),
        aggregation=str(lb.get("aggregation", "last")),
        path=str(path_str),
    )


def _make_subject_from_compact_spec(subdir: Path, sid: int, cfg: dict) -> SubjectRecord:
    channels = []
    for ch in cfg.get("shared_channels", []):
        path = subdir / _channel_file_name(ch)
        if not path.exists():
            raise FileNotFoundError(f"Missing channel file: {path}")
        channels.append(
            ChannelRecord(
                name=str(ch["name"]),
                sensor=str(ch["sensor"]),
                hz=float(ch["hz"]),
                path=str(path),
            )
        )

    labels = []
    for lb in cfg.get("shared_labels", []):
        path = subdir / _label_file_name(lb)
        if path.exists():
            labels.append(
                LabelRecord(
                    name=str(lb["name"]),
                    hz=float(lb["hz"]),
                    aggregation=str(lb.get("aggregation", "last")),
                    path=str(path),
                )
            )

    return SubjectRecord(
        subject_id=int(sid),
        channels=channels,
        labels=labels,
        sessions=[],
    )


def _make_subject_from_compact_multisession_spec(subdir: Path, sid: int, cfg: dict) -> SubjectRecord:
    session_glob = str(cfg.get("session_glob", "*"))
    session_regex = cfg.get("session_id_regex")
    shared_channels = list(cfg.get("shared_channels", []))
    shared_labels = list(cfg.get("shared_labels", []))

    session_dirs = [p for p in sorted(subdir.glob(session_glob)) if p.is_dir()]
    sessions: List[SessionRecord] = []

    for sessdir in session_dirs:
        if not _dir_has_required_files(sessdir, shared_channels, shared_labels):
            continue

        session_id = _extract_session_id(sessdir.name, session_regex)

        channels = [
            ChannelRecord(
                name=str(ch["name"]),
                sensor=str(ch["sensor"]),
                hz=float(ch["hz"]),
                path=str(sessdir / _channel_file_name(ch)),
            )
            for ch in shared_channels
        ]

        labels = [
            LabelRecord(
                name=str(lb["name"]),
                hz=float(lb["hz"]),
                aggregation=str(lb.get("aggregation", "last")),
                path=str(sessdir / _label_file_name(lb)),
            )
            for lb in shared_labels
        ]

        sessions.append(
            SessionRecord(
                session_id=str(session_id),
                channels=channels,
                labels=labels,
            )
        )

    if not sessions:
        raise RuntimeError(f"No valid session folders found under {subdir}")

    return SubjectRecord(
        subject_id=int(sid),
        channels=[],
        labels=[],
        sessions=sessions,
    )


def _make_session_from_explicit_spec(spec: dict, *, base_dir: Path | None = None) -> SessionRecord:
    session_id = str(spec.get("session_id", spec.get("id", "session")))

    channels = [
        ChannelRecord(
            name=str(ch["name"]),
            sensor=str(ch["sensor"]),
            hz=float(ch["hz"]),
            path=_resolve_path(ch["path"], base_dir=base_dir),
        )
        for ch in spec.get("channels", [])
    ]

    labels = [
        LabelRecord(
            name=str(lb["name"]),
            hz=float(lb["hz"]),
            aggregation=str(lb.get("aggregation", "last")),
            path=_resolve_path(lb["path"], base_dir=base_dir),
        )
        for lb in spec.get("labels", [])
    ]

    return SessionRecord(
        session_id=session_id,
        channels=channels,
        labels=labels,
    )


def _make_subject_from_explicit_spec(spec: dict, *, base_dir: Path | None = None) -> SubjectRecord:
    sid = spec.get("subject_id", spec.get("id"))
    if sid is None:
        raise ValueError("Explicit subject spec must contain 'subject_id' or 'id'.")

    sessions_cfg = spec.get("sessions", [])
    if sessions_cfg:
        sessions = [_make_session_from_explicit_spec(sess, base_dir=base_dir) for sess in sessions_cfg]
        return SubjectRecord(
            subject_id=int(sid),
            channels=[],
            labels=[],
            sessions=sessions,
        )

    channels = [
        ChannelRecord(
            name=str(ch["name"]),
            sensor=str(ch["sensor"]),
            hz=float(ch["hz"]),
            path=_resolve_path(ch["path"], base_dir=base_dir),
        )
        for ch in spec.get("channels", [])
    ]

    labels = [
        LabelRecord(
            name=str(lb["name"]),
            hz=float(lb["hz"]),
            aggregation=str(lb.get("aggregation", "last")),
            path=_resolve_path(lb["path"], base_dir=base_dir),
        )
        for lb in spec.get("labels", [])
    ]

    return SubjectRecord(
        subject_id=int(sid),
        channels=channels,
        labels=labels,
        sessions=[],
    )


def _parse_pipeline_config(cfg: dict) -> PipelineConfig:
    teacher_cfg = cfg.get("teacher", {}) or {}
    training_cfg = cfg.get("training", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    data_cfg = cfg.get("data", {}) or {}
    split_cfg = cfg.get("split", {}) or {}
    optuna_cfg = cfg.get("optuna", {}) or {}
    label_difference_cfg = cfg.get("label_difference")
    animation_cfg = cfg.get("animation")

    return PipelineConfig(
        seed=int(cfg.get("seed", 42)),
        output_dir=str(cfg.get("output_dir", "./sentra_run")),
        experiment_name=cfg.get("experiment_name"),
        teacher_checkpoint=cfg.get("teacher_checkpoint"),
        sensor_structure={k: list(v) for k, v in (cfg.get("sensor_structure", {}) or {}).items()},
        heatmap_label_name=cfg.get("heatmap_label_name"),
        teacher=TeacherConfig(
            artifact_subdir=str(teacher_cfg.get("artifact_subdir", "teachers")),
            artifact_name=str(teacher_cfg.get("artifact_name", "global_teacher_artifact.pt")),
        ),
        training=TrainingConfig(
            device=str(training_cfg.get("device", "auto")),
            batch_train=int(training_cfg.get("batch_train", training_cfg.get("batch_size", 32))),
            batch_eval=int(training_cfg.get("batch_eval", training_cfg.get("batch_size", 64))),
            num_workers=int(training_cfg.get("num_workers", 0)),
            lr=float(training_cfg.get("lr", 1e-3)),
            weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
            epochs=int(training_cfg.get("epochs", 20)),
            patience=int(training_cfg.get("patience", training_cfg.get("early_stopping_patience", 5))),
            grad_clip=float(training_cfg.get("grad_clip", 1.0)),
            loss_cos_lambda=float(training_cfg.get("loss_cos_lambda", 1.0)),
        ),
        model=ModelConfig(
            stem_dim=int(model_cfg.get("stem_dim", 32)),
            emb_dim=int(model_cfg.get("emb_dim", 128)),
            tcn_hidden=int(model_cfg.get("tcn_hidden", 64)),
            tcn_levels=int(model_cfg.get("tcn_levels", 4)),
            target_dim=int(model_cfg.get("target_dim", 64)),
            graph_heads=int(model_cfg.get("graph_heads", model_cfg.get("attn_heads", 1))),
            dropout=float(model_cfg.get("dropout", 0.1)),
            freeze_teacher_projector=bool(model_cfg.get("freeze_teacher_projector", True)),
            id_bias_scale=float(model_cfg.get("id_bias_scale", 0.10)),
        ),
        data=DataConfig(
            window_sec=float(data_cfg.get("window_sec", cfg.get("windowing", {}).get("window_sec", 30))),
            stride_sec=float(data_cfg.get("stride_sec", cfg.get("windowing", {}).get("stride_sec", 30))),
            target_hz=float(data_cfg.get("target_hz", 1.0)),
            train_frac=float(data_cfg.get("train_frac", 0.7)),
            val_frac=float(data_cfg.get("val_frac", 0.15)),
            test_frac=float(data_cfg.get("test_frac", 0.15)),
            split_seed=int(data_cfg.get("split_seed", 42)),
            cache_dir=data_cfg.get("cache_dir"),
            cache_policy=str(data_cfg.get("cache_policy", "update")),
            lowpass_ma_k=int(data_cfg.get("lowpass_ma_k", 1)),
            sessionwise_norm=bool(data_cfg.get("sessionwise_norm", False)),
            session_norm_eps=float(data_cfg.get("session_norm_eps", 1e-6)),
            subject_norm_eps=float(data_cfg.get("subject_norm_eps", 1e-6)),
            final_norm_eps=float(data_cfg.get("final_norm_eps", 1e-6)),
            repair_nonfinite=bool(data_cfg.get("repair_nonfinite", True)),
            max_nonfinite_fraction=float(data_cfg.get("max_nonfinite_fraction", 0.01)),
            max_nonfinite_run_sec=float(data_cfg.get("max_nonfinite_run_sec", 5.0)),
        ),
        split=SplitConfig(
            train_subject_ids=split_cfg.get("train_subject_ids"),
            val_subject_ids=split_cfg.get("val_subject_ids"),
            test_subject_ids=split_cfg.get("test_subject_ids"),
        ),
        optuna=OptunaConfig(
            enabled=bool(optuna_cfg.get("enabled", False)),
            n_trials=int(optuna_cfg.get("n_trials", 10)),
        ),
        label_difference=(
            None
            if label_difference_cfg is None
            else LabelDifferenceConfig(
                label_name=str(label_difference_cfg["label_name"]),
                value_a=float(label_difference_cfg["value_a"]),
                value_b=float(label_difference_cfg["value_b"]),
            )
        ),
        animation=(
            None
            if animation_cfg is None
            else AnimationConfig(
                subject_id=int(animation_cfg["subject_id"]),
                channel_names=list(animation_cfg["channel_names"]),
                top_k=int(animation_cfg.get("top_k", 5)),
                every=int(animation_cfg.get("every", 1)),
                output_name=animation_cfg.get("output_name"),
            )
        ),
    )


def load_run_spec(config_path: str | Path) -> Tuple[PipelineConfig, List[SubjectRecord]]:
    cfg_raw = load_yaml(config_path)
    cfg = _parse_pipeline_config(cfg_raw)
    config_dir = Path(config_path).expanduser().resolve().parent

    # Explicit subjects format
    if "subjects" in cfg_raw:
        subjects = [
            _make_subject_from_explicit_spec(spec, base_dir=config_dir)
            for spec in cfg_raw["subjects"]
        ]
        return cfg, subjects

    # Compact shared dataset format (single-run or multi-session)
    data_dir = Path(cfg_raw["data_dir"]).expanduser().resolve()
    subject_glob = str(cfg_raw.get("subject_glob", "*"))
    subject_regex = cfg_raw.get("subject_id_regex")
    dataset_mode = str(cfg_raw.get("dataset_mode", "single")).lower()

    subjects = []
    for subdir in sorted(data_dir.glob(subject_glob)):
        if not subdir.is_dir():
            continue

        sid = _extract_subject_id(subdir.name, subject_regex)

        if dataset_mode == "multi":
            subjects.append(_make_subject_from_compact_multisession_spec(subdir, sid, cfg_raw))
        elif dataset_mode == "single":
            subjects.append(_make_subject_from_compact_spec(subdir, sid, cfg_raw))
        elif dataset_mode == "auto":
            session_glob = str(cfg_raw.get("session_glob", "*"))
            session_dirs = [p for p in sorted(subdir.glob(session_glob)) if p.is_dir()]
            has_valid_session_dirs = any(
                _dir_has_required_files(p, cfg_raw.get("shared_channels", []), cfg_raw.get("shared_labels", []))
                for p in session_dirs
            )

            if has_valid_session_dirs:
                subjects.append(_make_subject_from_compact_multisession_spec(subdir, sid, cfg_raw))
            else:
                subjects.append(_make_subject_from_compact_spec(subdir, sid, cfg_raw))
        else:
            raise ValueError(f"Unsupported dataset_mode: {dataset_mode}")

    if not subjects:
        raise RuntimeError(f"No subject folders found under {data_dir}")

    return cfg, subjects


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    return _parse_pipeline_config(load_yaml(path))


def load_subject_records_from_yaml(path: str | Path) -> List[SubjectRecord]:
    _, subjects = load_run_spec(path)
    return subjects


def load_subject_records(path: str | Path) -> List[SubjectRecord]:
    return load_subject_records_from_yaml(path)


def build_compact_config(
    data_dir,
    output_yaml,
    output_dir,
    channels,
    labels,
):
    data_dir = Path(data_dir).expanduser().resolve()
    output_yaml = Path(output_yaml).expanduser()

    subject_dirs = [p for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if not subject_dirs:
        raise RuntimeError("No subject folders found in dataset directory")

    for subdir in subject_dirs:
        _validate_required_files_exist(subdir, channels, labels)

    sensor_structure = _sensor_structure_from_channels(channels)

    cfg = {
        "seed": 42,
        "output_dir": str(output_dir),
        "experiment_name": "demo_run",
        "teacher_checkpoint": None,
        "teacher": {
            "artifact_subdir": "teachers",
            "artifact_name": "global_teacher_artifact.pt",
        },
        "sensor_structure": sensor_structure,
        "data_dir": str(data_dir),
        "dataset_mode": "single",
        "subject_glob": "*",
        "subject_id_regex": None,
        "shared_channels": [
            {
                "name": str(ch["name"]),
                "sensor": str(ch["sensor"]),
                "hz": float(ch["hz"]),
                "file": _channel_file_name(ch),
            }
            for ch in channels
        ],
        "shared_labels": [
            {
                "name": str(lb["name"]),
                "hz": float(lb["hz"]),
                "aggregation": str(lb.get("aggregation", "last")),
                "file": _label_file_name(lb),
            }
            for lb in labels
        ],
        "training": {
            "device": "auto",
            "batch_train": 32,
            "batch_eval": 64,
            "num_workers": 0,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 20,
            "patience": 5,
            "grad_clip": 1.0,
            "loss_cos_lambda": 1.0,
        },
        "model": {
            "stem_dim": 32,
            "emb_dim": 128,
            "tcn_hidden": 64,
            "tcn_levels": 4,
            "target_dim": 64,
            "graph_heads": 1,
            "dropout": 0.1,
            "freeze_teacher_projector": True,
            "id_bias_scale": 0.10,
        },
        "data": {
            "window_sec": 30.0,
            "stride_sec": 30.0,
            "target_hz": 1.0,
            "train_frac": 0.7,
            "val_frac": 0.15,
            "test_frac": 0.15,
            "split_seed": 42,
            "cache_dir": None,
            "cache_policy": "update",
            "lowpass_ma_k": 1,
            "sessionwise_norm": False,
            "session_norm_eps": 1e-6,
            "subject_norm_eps": 1e-6,
            "final_norm_eps": 1e-6,
            "repair_nonfinite": True,
            "max_nonfinite_fraction": 0.01,
            "max_nonfinite_run_sec": 5.0,
        },
        "split": {
            "train_subject_ids": None,
            "val_subject_ids": None,
            "test_subject_ids": None,
        },
        "optuna": {
            "enabled": False,
            "n_trials": 10,
        },
        "heatmap_label_name": labels[0]["name"] if labels else None,
    }

    save_yaml(cfg, output_yaml)


def build_dataset_config(
    data_dir,
    output_yaml,
    output_dir,
    channels,
    labels,
    dataset_mode: str = "auto",
    subject_glob: str = "*",
    session_glob: str = "*",
    subject_id_regex: str | None = None,
    session_id_regex: str | None = None,
):
    """
    Build an explicit YAML config that supports both:
      - single-run datasets: one continuous recording per subject
      - multi-run/session datasets: multiple runs/sessions per subject

    dataset_mode:
      - "single": every subject folder directly contains channel/label files
      - "multi": every subject folder contains session subfolders
      - "auto": if valid session subfolders are found, use sessions; otherwise use single-run
    """
    dataset_mode = str(dataset_mode).lower()
    if dataset_mode not in {"single", "multi", "auto"}:
        raise ValueError("dataset_mode must be one of: 'single', 'multi', 'auto'")

    data_dir = Path(data_dir).expanduser().resolve()
    output_yaml = Path(output_yaml).expanduser()

    subject_dirs = [p for p in sorted(data_dir.glob(subject_glob)) if p.is_dir()]
    if not subject_dirs:
        raise RuntimeError(f"No subject folders found under {data_dir}")

    sensor_structure = _sensor_structure_from_channels(channels)
    subjects_cfg = []

    for subdir in subject_dirs:
        sid = _extract_subject_id(subdir.name, subject_id_regex)

        session_dirs = [p for p in sorted(subdir.glob(session_glob)) if p.is_dir()]
        valid_session_dirs = [p for p in session_dirs if _dir_has_required_files(p, channels, labels)]

        use_sessions = False
        if dataset_mode == "multi":
            use_sessions = True
        elif dataset_mode == "single":
            use_sessions = False
        elif dataset_mode == "auto":
            use_sessions = len(valid_session_dirs) > 0

        if use_sessions:
            if not valid_session_dirs:
                raise RuntimeError(
                    f"Subject folder {subdir} was expected to contain valid session subfolders, but none were found."
                )

            sessions_cfg = []
            for sessdir in valid_session_dirs:
                session_id = _extract_session_id(sessdir.name, session_id_regex)

                session_channels = [
                    {
                        "name": str(ch["name"]),
                        "sensor": str(ch["sensor"]),
                        "hz": float(ch["hz"]),
                        "path": str((sessdir / _channel_file_name(ch)).resolve()),
                    }
                    for ch in channels
                ]

                session_labels = [
                    {
                        "name": str(lb["name"]),
                        "hz": float(lb["hz"]),
                        "aggregation": str(lb.get("aggregation", "last")),
                        "path": str((sessdir / _label_file_name(lb)).resolve()),
                    }
                    for lb in labels
                ]

                sessions_cfg.append(
                    {
                        "session_id": str(session_id),
                        "channels": session_channels,
                        "labels": session_labels,
                    }
                )

            subjects_cfg.append(
                {
                    "subject_id": int(sid),
                    "sessions": sessions_cfg,
                }
            )
        else:
            _validate_required_files_exist(subdir, channels, labels)

            subject_channels = [
                {
                    "name": str(ch["name"]),
                    "sensor": str(ch["sensor"]),
                    "hz": float(ch["hz"]),
                    "path": str((subdir / _channel_file_name(ch)).resolve()),
                }
                for ch in channels
            ]

            subject_labels = [
                {
                    "name": str(lb["name"]),
                    "hz": float(lb["hz"]),
                    "aggregation": str(lb.get("aggregation", "last")),
                    "path": str((subdir / _label_file_name(lb)).resolve()),
                }
                for lb in labels
            ]

            subjects_cfg.append(
                {
                    "subject_id": int(sid),
                    "channels": subject_channels,
                    "labels": subject_labels,
                }
            )

    cfg = {
        "seed": 42,
        "output_dir": str(output_dir),
        "experiment_name": "demo_run",
        "teacher_checkpoint": None,
        "teacher": {
            "artifact_subdir": "teachers",
            "artifact_name": "global_teacher_artifact.pt",
        },
        "sensor_structure": sensor_structure,
        "data_dir": str(data_dir),
        "dataset_mode": dataset_mode,
        "subject_glob": str(subject_glob),
        "session_glob": str(session_glob),
        "subject_id_regex": subject_id_regex,
        "session_id_regex": session_id_regex,
        "subjects": subjects_cfg,
        "training": {
            "device": "auto",
            "batch_train": 32,
            "batch_eval": 64,
            "num_workers": 0,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 20,
            "patience": 5,
            "grad_clip": 1.0,
            "loss_cos_lambda": 1.0,
        },
        "model": {
            "stem_dim": 32,
            "emb_dim": 128,
            "tcn_hidden": 64,
            "tcn_levels": 4,
            "target_dim": 64,
            "graph_heads": 1,
            "dropout": 0.1,
            "freeze_teacher_projector": True,
            "id_bias_scale": 0.10,
        },
        "data": {
            "window_sec": 30.0,
            "stride_sec": 30.0,
            "target_hz": 1.0,
            "train_frac": 0.7,
            "val_frac": 0.15,
            "test_frac": 0.15,
            "split_seed": 42,
            "cache_dir": None,
            "cache_policy": "update",
            "lowpass_ma_k": 1,
            "sessionwise_norm": False,
            "session_norm_eps": 1e-6,
            "subject_norm_eps": 1e-6,
            "final_norm_eps": 1e-6,
            "repair_nonfinite": True,
            "max_nonfinite_fraction": 0.01,
            "max_nonfinite_run_sec": 5.0,
        },
        "split": {
            "train_subject_ids": None,
            "val_subject_ids": None,
            "test_subject_ids": None,
        },
        "optuna": {
            "enabled": False,
            "n_trials": 10,
        },
        "heatmap_label_name": labels[0]["name"] if labels else None,
    }

    save_yaml(cfg, output_yaml)
