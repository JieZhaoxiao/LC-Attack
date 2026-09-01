from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import ImageNetAttackDataset
from evaluate import evaluate_model, validate_data
from models import SOURCE_MODELS, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transferattack-root", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--source-model", choices=SOURCE_MODELS, default="resnet50")
    parser.add_argument("--adv-dir")
    parser.add_argument("--defenses", default="all", help="all or a comma-separated subset of at,hgd,nrp")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--output")
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def prediction_asr(path: Path, dataset: ImageNetAttackDataset) -> float:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if rows and rows[0][0].lower() == "filename":
        rows = rows[1:]
    predictions = {Path(row[0]).name: int(row[1]) for row in rows}
    if len(predictions) != len(dataset):
        raise ValueError(f"expected {len(dataset)} predictions in {path}, found {len(predictions)}")
    errors = sum(predictions[name] != label + 1 for name, label in dataset.records)
    return 100.0 * errors / len(dataset)


def main():
    args = parse_args()
    requested = ("at", "hgd", "nrp") if args.defenses == "all" else tuple(args.defenses.split(","))
    unknown = set(requested) - {"at", "hgd", "nrp"}
    if unknown:
        raise ValueError(f"unknown defenses: {sorted(unknown)}")

    transferattack_root = Path(args.transferattack_root).resolve()
    defense_root = transferattack_root / "defense"
    checkpoint_dir = Path(args.checkpoint_dir or defense_root / "models").resolve()
    adversarial_dir = Path(args.adv_dir or f"data/adversarial/{args.source_model}").resolve()
    output_dir = Path(args.output_dir or f"outputs/defenses/{args.source_model}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_data(args.data_root, str(adversarial_dir))
    dataset = ImageNetAttackDataset(args.data_root, adversarial_dir)

    metrics = {}
    seconds = {}
    if "at" in requested:
        prediction_file = output_dir / "at_predictions.csv"
        started = time.perf_counter()
        run(
            [
                args.python,
                "main_fast.py",
                str(adversarial_dir),
                "--config",
                "configs/configs_fast_4px_evaluate.yml",
                "--output_prefix",
                str(prediction_file),
                "--resume",
                str(checkpoint_dir / "imagenet_model_weights_4px.pth.tar"),
                "--evaluate",
                "--restarts",
                "10",
                "--GPU_ID",
                args.gpu_id,
            ],
            defense_root / "at",
        )
        seconds["AT"] = time.perf_counter() - started
        metrics["AT"] = prediction_asr(prediction_file, dataset)

    if "hgd" in requested:
        prediction_file = output_dir / "hgd_predictions.csv"
        started = time.perf_counter()
        run(
            [
                args.python,
                "defense.py",
                "--input_dir",
                str(adversarial_dir),
                "--output_file",
                str(prediction_file),
                "--checkpoint_dir_path",
                str(checkpoint_dir),
                "--GPU_ID",
                args.gpu_id,
            ],
            defense_root / "hgd",
        )
        seconds["HGD"] = time.perf_counter() - started
        metrics["HGD"] = prediction_asr(prediction_file, dataset)

    if "nrp" in requested:
        purified_dir = output_dir / "nrp_purified"
        started = time.perf_counter()
        run(
            [
                args.python,
                "nrp/purify.py",
                "--dir",
                str(adversarial_dir),
                "--output",
                str(purified_dir),
                "--purifier",
                "NRP",
                "--model_pth",
                str(checkpoint_dir / "NRP.pth"),
                "--dynamic",
                "--GPU_ID",
                args.gpu_id,
            ],
            defense_root,
        )
        loader = DataLoader(
            ImageNetAttackDataset(args.data_root, purified_dir),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=args.device.startswith("cuda"),
        )
        model = load_model("resnet101", args.device)
        metrics["NRP"] = evaluate_model(model, loader, args.device)
        seconds["NRP"] = time.perf_counter() - started

    for name, value in metrics.items():
        print(f"{name}: {value:.1f}%")
    defense_average = sum(metrics.values()) / len(metrics) if metrics else None
    if defense_average is not None:
        print(f"Defense Avg.: {defense_average:.1f}%")
    result = {
        "source_model": args.source_model,
        "defenses": list(requested),
        "asr_percent": metrics,
        "defense_average_percent": defense_average,
        "evaluation_seconds": seconds,
    }
    output_path = Path(args.output or output_dir / "defense_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
