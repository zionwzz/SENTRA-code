from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch

from .preprocess import build_group_to_ch, flatten_sensor_structure
from .utils import seed_everything


TEACHER_ARTIFACT_TYPE = "sentra_reference_teacher_projector_artifact_v2"


@dataclass
class TeacherArtifact:
    teacher_projector_state_dict: Dict[str, Any]
    channel_names: list[str]
    group_names: list[str]
    group_to_ch: list[list[int]]
    cfg: Dict[str, Any]
    source_checkpoint: str | None = None
    artifact_type: str | None = None


def _extract_teacher_projector_state_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}

    if isinstance(payload.get("teacher_projector_state_dict"), dict):
        return dict(payload["teacher_projector_state_dict"])

    teacher_state_dict = payload.get("teacher_state_dict")
    if isinstance(teacher_state_dict, dict):
        if teacher_state_dict and all(str(k).startswith("heads.") for k in teacher_state_dict.keys()):
            return dict(teacher_state_dict)
        extracted = {
            str(k)[len("teacher_projector.") :]: v
            for k, v in teacher_state_dict.items()
            if str(k).startswith("teacher_projector.")
        }
        if extracted:
            return extracted

    if isinstance(payload.get("model_state_dict"), dict):
        state_dict = payload["model_state_dict"]
    elif isinstance(payload.get("state_dict"), dict):
        state_dict = payload["state_dict"]
    else:
        state_dict = payload if isinstance(payload, dict) else {}

    if isinstance(state_dict, dict):
        if state_dict and all(str(k).startswith("heads.") for k in state_dict.keys()):
            return dict(state_dict)
        extracted = {
            str(k)[len("teacher_projector.") :]: v
            for k, v in state_dict.items()
            if str(k).startswith("teacher_projector.")
        }
        if extracted:
            return extracted

    return {}


def load_teacher_artifact(path: str) -> TeacherArtifact:
    payload = torch.load(path, map_location="cpu")

    return TeacherArtifact(
        teacher_projector_state_dict=_extract_teacher_projector_state_dict(payload),
        channel_names=list(payload.get("channel_names", [])) if isinstance(payload, dict) else [],
        group_names=list(payload.get("group_names", [])) if isinstance(payload, dict) else [],
        group_to_ch=[list(map(int, xs)) for xs in payload.get("group_to_ch", [])] if isinstance(payload, dict) else [],
        cfg=dict(payload.get("cfg", {})) if isinstance(payload, dict) else {},
        source_checkpoint=payload.get("source_checkpoint") if isinstance(payload, dict) else None,
        artifact_type=payload.get("artifact_type") if isinstance(payload, dict) else None,
    )


def export_teacher_artifact(input_checkpoint: str, output_path: str) -> str:

    input_checkpoint = str(input_checkpoint)
    output_path = str(output_path)

    payload = torch.load(input_checkpoint, map_location="cpu")

    if isinstance(payload, dict) and payload.get("artifact_type") == TEACHER_ARTIFACT_TYPE:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output_path)
        return output_path

    teacher_projector_state_dict = _extract_teacher_projector_state_dict(payload)
    if not teacher_projector_state_dict:
        raise ValueError(
            "Could not find a compatible teacher_projector state_dict in the provided checkpoint. "
            "Legacy full-teacher artifacts from the simplified repo are not compatible with the "
            "reference model's frozen teacher projector."
        )

    artifact = {
        "artifact_type": TEACHER_ARTIFACT_TYPE,
        "cfg": dict(payload.get("cfg", {})) if isinstance(payload, dict) else {},
        "teacher_projector_state_dict": teacher_projector_state_dict,
        "channel_names": list(payload.get("channel_names", [])) if isinstance(payload, dict) else [],
        "group_names": list(payload.get("group_names", [])) if isinstance(payload, dict) else [],
        "group_to_ch": payload.get("group_to_ch", []) if isinstance(payload, dict) else [],
        "source_checkpoint": input_checkpoint,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output_path)
    return output_path


def _artifact_matches(
    artifact: TeacherArtifact,
    channel_names: list[str],
    group_names: list[str],
    group_to_ch: list[list[int]],
    emb_dim: int,
    target_dim: int,
) -> bool:
    if artifact.artifact_type != TEACHER_ARTIFACT_TYPE:
        return False
    if not artifact.teacher_projector_state_dict:
        return False
    if artifact.channel_names and list(artifact.channel_names) != list(channel_names):
        return False
    if artifact.group_names and list(artifact.group_names) != list(group_names):
        return False
    if artifact.group_to_ch and [list(map(int, xs)) for xs in artifact.group_to_ch] != [list(map(int, xs)) for xs in group_to_ch]:
        return False

    cfg = artifact.cfg or {}
    if int(cfg.get("emb_dim", emb_dim)) != int(emb_dim):
        return False
    if int(cfg.get("target_dim", target_dim)) != int(target_dim):
        return False

    return True


def create_global_teacher_artifact(cfg, output_dir: str) -> str:

    from .model import TeacherProjector

    output_dir = Path(output_dir)
    teacher_cfg = getattr(cfg, "teacher", None)
    artifact_subdir = getattr(teacher_cfg, "artifact_subdir", "teachers") or "teachers"
    artifact_name = getattr(teacher_cfg, "artifact_name", None) or "global_teacher_artifact.pt"

    teacher_dir = output_dir / str(artifact_subdir)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = teacher_dir / artifact_name

    group_names, channel_names = flatten_sensor_structure(cfg.sensor_structure)
    group_to_ch = build_group_to_ch(channel_names, group_names, cfg.sensor_structure)

    emb_dim = int(cfg.model.emb_dim)
    target_dim = int(getattr(cfg.model, "target_dim", 64))
    freeze_teacher_projector = bool(getattr(cfg.model, "freeze_teacher_projector", True))

    if artifact_path.exists():
        try:
            artifact = load_teacher_artifact(str(artifact_path))
            if _artifact_matches(
                artifact=artifact,
                channel_names=channel_names,
                group_names=group_names,
                group_to_ch=group_to_ch,
                emb_dim=emb_dim,
                target_dim=target_dim,
            ):
                return str(artifact_path)
        except Exception:
            pass

    seed_everything(int(getattr(cfg, "seed", 42)))

    projector = TeacherProjector(
        group_names=group_names,
        in_dim=2 * emb_dim,
        out_dim=target_dim,
        freeze=freeze_teacher_projector,
    )

    artifact = {
        "artifact_type": TEACHER_ARTIFACT_TYPE,
        "cfg": {
            "seed": int(getattr(cfg, "seed", 42)),
            "emb_dim": emb_dim,
            "target_dim": target_dim,
            "freeze_teacher_projector": freeze_teacher_projector,
        },
        "teacher_projector_state_dict": {k: v.detach().cpu() for k, v in projector.state_dict().items()},
        "channel_names": list(channel_names),
        "group_names": list(group_names),
        "group_to_ch": [list(map(int, xs)) for xs in group_to_ch],
        "source_checkpoint": None,
    }

    torch.save(artifact, artifact_path)
    return str(artifact_path)
