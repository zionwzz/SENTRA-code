from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TeacherConfig:
    artifact_subdir: str = "teachers"
    artifact_name: str = "global_teacher_artifact.pt"


@dataclass
class TrainingConfig:
    device: str = "auto"
    batch_train: int = 32
    batch_eval: int = 64
    num_workers: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 20
    patience: int = 5
    grad_clip: float = 1.0
    loss_cos_lambda: float = 1.0


@dataclass
class ModelConfig:
    stem_dim: int = 32
    emb_dim: int = 128
    tcn_hidden: int = 64
    tcn_levels: int = 4
    target_dim: int = 64
    graph_heads: int = 1
    dropout: float = 0.1
    freeze_teacher_projector: bool = True
    id_bias_scale: float = 0.10


@dataclass
class DataConfig:
    window_sec: float = 30.0
    stride_sec: float = 30.0
    target_hz: float = 1.0
    train_frac: float = 0.7
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_seed: int = 42
    cache_dir: Optional[str] = None
    cache_policy: str = "update"
    lowpass_ma_k: int = 1
    sessionwise_norm: bool = False
    session_norm_eps: float = 1e-6
    subject_norm_eps: float = 1e-6
    final_norm_eps: float = 1e-6
    repair_nonfinite: bool = True
    max_nonfinite_fraction: float = 0.01
    max_nonfinite_run_sec: float = 5.0


@dataclass
class SplitConfig:
    train_subject_ids: Optional[List[int]] = None
    val_subject_ids: Optional[List[int]] = None
    test_subject_ids: Optional[List[int]] = None


@dataclass
class OptunaConfig:
    enabled: bool = False
    n_trials: int = 10


@dataclass
class LabelDifferenceConfig:
    label_name: str
    value_a: float
    value_b: float


@dataclass
class AnimationConfig:
    subject_id: int
    channel_names: List[str]
    top_k: int = 5
    every: int = 1
    output_name: Optional[str] = None


@dataclass
class PipelineConfig:
    seed: int
    output_dir: str
    experiment_name: Optional[str]

    teacher_checkpoint: Optional[str]

    sensor_structure: dict

    teacher: TeacherConfig
    training: TrainingConfig
    model: ModelConfig
    data: DataConfig
    split: SplitConfig
    optuna: OptunaConfig

    heatmap_label_name: Optional[str] = None

    label_difference: Optional[LabelDifferenceConfig] = None
    animation: Optional[AnimationConfig] = None

    def resolved_experiment_name(self) -> str:
        if self.experiment_name:
            return self.experiment_name
        return "sentra_experiment"
