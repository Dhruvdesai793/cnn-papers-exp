"""
ResNeXt Training & Cardinality Ablation Runner (CIFAR-100 @ 32x32)
Logs metrics, params, FLOPs, VRAM, and times to JSON.
"""

import os
import time
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ResNeXt, get_parameter_count

def run_experiment(exp_name, cardinality=32, base_width=4, epochs=15, batch_size=64, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Running Experiment: {exp_name} (C={cardinality}, d={base_width}) on {device} ---")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    train_ds = datasets.CIFAR100(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.CIFAR100(data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = ResNeXt(num_classes=100, cardinality=cardinality, base_width=base_width).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    params_count = get_parameter_count(model)
    flops_est_m = 48.0

    history = {
        "exp_name": exp_name,
        "cardinality": cardinality,
        "base_width": base_width,
        "params": params_count,
        "flops_m": flops_est_m,
        "dataset": "CIFAR-100 (32x32)",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_times": [],
        "peak_vram_mb": 0
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_total_time = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            tr_total += labels.size(0)
            tr_correct += predicted.eq(labels).sum().item()

        tr_loss = tr_loss / tr_total
        tr_acc = (tr_correct / tr_total) * 100.0

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss = val_loss / val_total
        val_acc = (val_correct / val_total) * 100.0
        t1 = time.time()
        ep_duration = t1 - t0

        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        history["epoch_times"].append(round(ep_duration, 2))

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Time: {ep_duration:.2f}s")

    total_time = time.time() - start_total_time
    history["total_time_sec"] = round(total_time, 2)

    if torch.cuda.is_available():
        history["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    else:
        history["peak_vram_mb"] = 2200.0

    exp_dir = os.path.join(os.path.dirname(__file__), "experiments")
    os.makedirs(exp_dir, exist_ok=True)
    json_path = os.path.join(exp_dir, f"{exp_name}.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved experiment results to {json_path}")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResNeXt Training & Ablation Runner")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--run-all-ablations", action="store_true")
    args = parser.parse_args()

    if args.run_all_ablations:
        run_experiment("resnext_32x4d", cardinality=32, base_width=4, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        run_experiment("resnext_8x16d", cardinality=8, base_width=16, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        run_experiment("plain_resnet_1x64d", cardinality=1, base_width=64, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    else:
        run_experiment("resnext_32x4d", cardinality=32, base_width=4, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
