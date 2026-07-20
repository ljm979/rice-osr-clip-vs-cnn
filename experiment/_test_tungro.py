# -*- coding: utf-8 -*-
"""Quick test: train Tungro LOCO only, capture full traceback."""
import sys, traceback, pathlib, time

_err_log = pathlib.Path(__file__).parent / "_tungro_error.log"
_log = pathlib.Path(__file__).parent / "_tungro_output.log"

class _FlushFile:
    def __init__(self, f):
        self._f = f
    def write(self, s):
        self._f.write(s)
        self._f.flush()
    def flush(self):
        self._f.flush()
    def __getattr__(self, name):
        return getattr(self._f, name)

sys.stdout = _FlushFile(open(_log, "w", encoding="utf-8"))
sys.stderr = sys.stdout

def log_error(msg):
    with open(_err_log, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

try:
    log_error("Starting Tungro test")

    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import transforms, datasets, models

    from config import *
    from osr_metrics import compute_osr_metrics

    log_error("Imports done")

    device = "cpu"
    BATCH = 8
    EPOCHS = 1  # Just 1 epoch for testing
    LR = 1e-5
    NUM_WORKERS = 0

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ORGANIZED_DIR = DATA_DIR / "organized"

    print("=== TUNGRO TEST ===")
    log_error("Starting data loading")

    all_classes = sorted([d.name for d in (ORGANIZED_DIR / "train").iterdir() if d.is_dir()])
    print(f"Classes: {all_classes}")

    unknown_class = "Tungro"
    unknown_idx = all_classes.index(unknown_class)
    known_classes = [i for i in range(len(all_classes)) if i != unknown_idx]
    print(f"Unknown: {unknown_class} (idx={unknown_idx}), Known: {known_classes}")

    log_error(f"Loading ImageFolder for train...")
    train_ds = datasets.ImageFolder(ORGANIZED_DIR / "train", transform=transform)
    log_error(f"Train dataset: {len(train_ds)} samples, classes: {train_ds.classes}")

    log_error(f"Loading ImageFolder for test...")
    test_ds = datasets.ImageFolder(ORGANIZED_DIR / "test", transform=transform)
    log_error(f"Test dataset: {len(test_ds)} samples, classes: {test_ds.classes}")

    # Remap
    label_map = {orig: i for i, orig in enumerate(known_classes)}
    train_samples_before = len(train_ds.samples)
    train_ds.samples = [(p, label_map[s]) for p, s in train_ds.samples if s in known_classes]
    train_ds.targets = [label_map[s] for s in train_ds.targets if s in known_classes]
    log_error(f"Train after filter: {len(train_ds.samples)} samples (was {train_samples_before})")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS)
    log_error("DataLoaders created")

    # Build model
    log_error("Building model...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(known_classes))
    model = model.to(device)
    log_error("Model built")

    # Train 1 epoch
    log_error("Starting training...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        if batch_idx % 10 == 0:
            log_error(f"  Batch {batch_idx}/{len(train_loader)}, loss={loss.item():.4f}")

    log_error("Training epoch done!")
    print("TUNGRO TEST: 1 epoch completed successfully!")

except Exception as e:
    log_error(f"EXCEPTION: {e}")
    log_error(traceback.format_exc())
    print(f"ERROR: {e}")
    print(traceback.format_exc())
