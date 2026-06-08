import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

try:
    from .train import (
        BASE_DIR,
        build_cifar10_dataloaders,
        build_imagefolder_dataloaders,
        build_model,
        device,
        train,
    )
except ImportError:
    from train import (
        BASE_DIR,
        build_cifar10_dataloaders,
        build_imagefolder_dataloaders,
        build_model,
        device,
        train,
    )


DEFAULT_MODELS = ["simplecnn", "resnet18", "resnet50", "vit"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN, ResNet, and ViT models.")
    parser.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--dataset", choices=["cifar10", "imagefolder"], default="cifar10")
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--train-dir", type=Path, default=BASE_DIR / "data" / "train")
    parser.add_argument("--test-dir", type=Path, default=BASE_DIR / "data" / "test")
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "results")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vit-img-size", type=int, default=None)
    parser.add_argument("--vit-patch-size", type=int, default=None)
    parser.add_argument("--vit-embed-dim", type=int, default=192)
    parser.add_argument("--vit-depth", type=int, default=6)
    parser.add_argument("--vit-num-heads", type=int, default=3)
    parser.add_argument("--vit-mlp-ratio", type=float, default=4.0)
    return parser.parse_args()


def build_dataloaders(args):
    if args.dataset == "cifar10":
        args.num_classes = 10
        return build_cifar10_dataloaders(
            args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            download=args.download,
        )

    return build_imagefolder_dataloaders(
        args.train_dir,
        args.test_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def write_results(results, results_dir, run_id):
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{run_id}_best_accuracies.csv"
    json_path = results_dir / f"{run_id}_best_accuracies.json"
    latest_csv_path = results_dir / "latest_best_accuracies.csv"
    latest_json_path = results_dir / "latest_best_accuracies.json"

    for path in (csv_path, latest_csv_path):
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["model", "best_accuracy", "checkpoint_path"],
            )
            writer.writeheader()
            writer.writerows(results)

    for path in (json_path, latest_json_path):
        with path.open("w") as file:
            json.dump(results, file, indent=2)

    return csv_path, json_path


def main():
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.results_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    trainloader, testloader = build_dataloaders(args)
    criterion = nn.CrossEntropyLoss()
    results = []

    for model_name in args.models:
        print(f"\n===== Training {model_name} =====")
        model = build_model(
            model_name,
            args.num_classes,
            args.dataset,
            vit_img_size=args.vit_img_size,
            vit_patch_size=args.vit_patch_size,
            vit_embed_dim=args.vit_embed_dim,
            vit_depth=args.vit_depth,
            vit_num_heads=args.vit_num_heads,
            vit_mlp_ratio=args.vit_mlp_ratio,
        ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        checkpoint_path = checkpoint_dir / f"{model_name}_best_model.pth"
        best_acc = train(
            model,
            trainloader,
            testloader,
            optimizer,
            criterion,
            device,
            args.epochs,
            checkpoint_path,
        )
        results.append(
            {
                "model": model_name,
                "best_accuracy": round(best_acc, 4),
                "checkpoint_path": str(checkpoint_path),
            }
        )
        write_results(results, args.results_dir, run_id)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    csv_path, json_path = write_results(results, args.results_dir, run_id)
    print(f"\nSaved best accuracy table to {csv_path}")
    print(f"Saved best accuracy json to {json_path}")


if __name__ == "__main__":
    main()
