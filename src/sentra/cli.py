# src/sentra/cli.py

from __future__ import annotations

import argparse
from pathlib import Path

from .io_utils import build_compact_config, build_dataset_config, load_run_spec
from .pipeline import run_pipeline


def _parse_channel_specs(items):
    channels = []
    for item in items:
        parts = item.split(":")
        if len(parts) not in {3, 4}:
            raise ValueError(f"Invalid --channel spec: {item}")
        sensor, name, hz = parts[:3]
        file_name = parts[3] if len(parts) == 4 else f"{name}.npy"
        channels.append(
            {
                "sensor": sensor,
                "name": name,
                "hz": float(hz),
                "file": file_name,
            }
        )
    return channels


def _parse_label_specs(items):
    labels = []
    for item in (items or []):
        parts = item.split(":")
        if len(parts) not in {3, 4}:
            raise ValueError(f"Invalid --label spec: {item}")
        name, hz, aggregation = parts[:3]
        file_name = parts[3] if len(parts) == 4 else f"{name}.npy"
        labels.append(
            {
                "name": name,
                "hz": float(hz),
                "aggregation": aggregation,
                "file": file_name,
            }
        )
    return labels


def cmd_run(args):
    cfg, subjects = load_run_spec(args.config)
    outputs = run_pipeline(subjects, cfg)

    print("Run finished.")
    print("Output dir:", outputs.output_dir)
    print("Summary:", outputs.summary_json_path)
    print("Attention graph:", outputs.attention_npz_path)


def cmd_build_config(args):
    channels = _parse_channel_specs(args.channel)
    labels = _parse_label_specs(args.label)

    build_dataset_config(
        data_dir=Path(args.data_dir),
        output_yaml=Path(args.output),
        output_dir=args.output_dir,
        channels=channels,
        labels=labels,
        dataset_mode=args.dataset_mode,
        subject_glob=args.subject_glob,
        session_glob=args.session_glob,
        subject_id_regex=args.subject_id_regex,
        session_id_regex=args.session_id_regex,
    )
    print("Config written to:", args.output)
    print("dataset_mode:", args.dataset_mode)


def cmd_build_compact_config(args):
    channels = _parse_channel_specs(args.channel)
    labels = _parse_label_specs(args.label)

    build_compact_config(
        data_dir=Path(args.data_dir),
        output_yaml=Path(args.output),
        output_dir=args.output_dir,
        channels=channels,
        labels=labels,
    )
    print("Compact config written to:", args.output)


def main():
    parser = argparse.ArgumentParser(prog="sentra")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run SENTRA pipeline")
    run_parser.add_argument("--config", required=True, help="Path to YAML config")
    run_parser.set_defaults(func=cmd_run)

    build_parser = subparsers.add_parser(
        "build-config",
        help="Build dataset YAML config for single-run, multi-run, or mixed subject folders",
    )
    build_parser.add_argument(
        "--data-dir",
        required=True,
        help="Dataset root with one folder per subject",
    )
    build_parser.add_argument("--output", required=True, help="Output YAML path")
    build_parser.add_argument(
        "--output-dir",
        required=True,
        help="Run output directory to embed into YAML",
    )
    build_parser.add_argument(
        "--dataset-mode",
        default="auto",
        choices=["single", "multi", "auto"],
        help="How to interpret subject folders",
    )
    build_parser.add_argument(
        "--subject-glob",
        default="*",
        help="Glob for subject folders under --data-dir",
    )
    build_parser.add_argument(
        "--session-glob",
        default="*",
        help="Glob for session/run folders under each subject folder",
    )
    build_parser.add_argument(
        "--subject-id-regex",
        default=None,
        help="Regex used to extract subject id from subject folder name",
    )
    build_parser.add_argument(
        "--session-id-regex",
        default=None,
        help="Regex used to extract session id from session folder name",
    )
    build_parser.add_argument(
        "--channel",
        action="append",
        required=True,
        help="Channel spec: SENSOR:CHANNEL_NAME:HZ[:FILE]",
    )
    build_parser.add_argument(
        "--label",
        action="append",
        help="Label spec: LABEL_NAME:HZ:AGGREGATION[:FILE]",
    )
    build_parser.set_defaults(func=cmd_build_config)

    compact_parser = subparsers.add_parser(
        "build-compact-config",
        help="Build legacy compact YAML config for single-run datasets only",
    )
    compact_parser.add_argument(
        "--data-dir",
        required=True,
        help="Dataset root with one folder per subject",
    )
    compact_parser.add_argument("--output", required=True, help="Output YAML path")
    compact_parser.add_argument(
        "--output-dir",
        required=True,
        help="Run output directory to embed into YAML",
    )
    compact_parser.add_argument(
        "--channel",
        action="append",
        required=True,
        help="Channel spec: SENSOR:CHANNEL_NAME:HZ[:FILE]",
    )
    compact_parser.add_argument(
        "--label",
        action="append",
        help="Label spec: LABEL_NAME:HZ:AGGREGATION[:FILE]",
    )
    compact_parser.set_defaults(func=cmd_build_compact_config)

    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
