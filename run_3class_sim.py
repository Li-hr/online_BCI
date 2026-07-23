"""Three-class MI EEG simulation: train EEGNet classifier and report decoding metrics."""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from bci.data import EEGLabeledDataset, generate_eeg
from bci.models import EEGClassifier, EEGEncoder

CLASS_NAMES = ("left_hand", "right_hand", "feet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-class MI EEG simulation experiment")
    p.add_argument("--n-trials", type=int, default=1200)
    p.add_argument("--channels", type=int, default=8)
    p.add_argument("--fs", type=int, default=256)
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, preds = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()
        ys.append(y.numpy())
        preds.append(pred)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    return y_true, y_pred


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / max(n, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    n_classes = 3

    print("=" * 60)
    print("三分类 MI EEG 模拟解码实验")
    print("=" * 60)
    print(
        f"trials={args.n_trials}  channels={args.channels}  "
        f"fs={args.fs}  duration={args.duration}s  device={device}"
    )
    print(f"类别: {list(enumerate(CLASS_NAMES))}")

    X, y = generate_eeg(
        n_trials=args.n_trials,
        channels=args.channels,
        fs=args.fs,
        duration=args.duration,
        n_classes=n_classes,
        seed=args.seed,
    )
    print(f"数据形状: X={X.shape}, y={y.shape}")
    print(f"类别分布: {dict(sorted(Counter(y.tolist()).items()))}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=args.seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=args.seed, stratify=y_temp
    )
    print(
        f"划分: train={len(y_train)}  val={len(y_val)}  test={len(y_test)}  "
        f"(chance={100.0 / n_classes:.1f}%)"
    )

    train_loader = DataLoader(
        EEGLabeledDataset(X_train, y_train, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        EEGLabeledDataset(X_val, y_val, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        EEGLabeledDataset(X_test, y_test, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
    )

    encoder = EEGEncoder(channels=args.channels, embed_dim=64)
    model = EEGClassifier(encoder, n_classes=n_classes, freeze_encoder=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    print("\n开始训练...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        y_val_true, y_val_pred = evaluate(model, val_loader, device)
        val_acc = accuracy_score(y_val_true, y_val_pred)
        val_f1 = f1_score(y_val_true, y_val_pred, average="macro")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs}  "
                f"loss={train_loss:.4f}  val_acc={val_acc:.3f}  val_macro_f1={val_f1:.3f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    y_true, y_pred = evaluate(model, test_loader, device)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    print("\n" + "=" * 60)
    print("测试集结果 (best val checkpoint)")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f}  ({100 * acc:.1f}%)")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print(f"Best Val : {best_val_acc:.4f}")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(f"            {'  '.join(f'{n:>10s}' for n in CLASS_NAMES)}")
    for i, name in enumerate(CLASS_NAMES):
        row = "  ".join(f"{v:10d}" for v in cm[i])
        print(f"{name:>10s}  {row}")
    print("\nClassification report:")
    print(
        classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0
        )
    )


if __name__ == "__main__":
    main()
