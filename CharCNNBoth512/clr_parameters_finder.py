# -*- coding: utf-8 -*-
"""
Cyclical LR Finder / Exponential LR range test para CharCNN de URLs crudas.

- Lee config.json (opcional) para sincronizar:
  * alphabet_profile -> args.alphabet
  * preprocessing_steps -> args.steps  (p.ej., ["normalize_url"])
  * max_length, truncate_strategy, head_keep, encoding, sep, etc.

- Hace un sweep exponencial del LR de start_lr a end_lr durante 'epochs' y
  guarda la curva pérdida vs LR en ./plots/losses_vs_lr.png

Heurística típica (luego de mirar la curva):
  max_lr ≈  (LR en el mínimo de la pérdida) / 10
  min_lr ≈  max_lr / 10
"""
import os
import math
import json
import argparse
from datetime import datetime

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt

from src.data_loader import MyDataset, load_data
from src.model import CharacterLevelCNN
from src import utils


def apply_config_defaults(parser: argparse.ArgumentParser, cfg: dict) -> None:
    """Mapea config.json -> defaults del parser (sin forzar si el usuario pasa flags)."""
    # Perfil de alfabeto
    prof = cfg.get("data", {}).get("alphabet_profile", "en.lower")
    if prof == "en.lower":
        alph = cfg["alphabet"]["en"]["lower"]["alphabet"]
    elif prof == "en.both":
        alph = cfg["alphabet"]["en"]["both"]["alphabet"]
    else:
        # "urls" u otro
        alph = cfg["alphabet"]["urls"]["alphabet"]

    data = cfg.get("data", {})
    parser.set_defaults(
        alphabet=alph,
        extra_characters="",
        steps=data.get("preprocessing_steps", ["normalize_url"]),
        max_length=data.get("max_length", 512),
        truncate_strategy=data.get("truncate_strategy", "head+tail"),
        head_keep=data.get("head_keep", 128),
        # columnas y lectura csv
        text_column=data.get("text_column", "URL"),
        label_column=data.get("label_column", "label"),
        encoding=data.get("encoding", "utf-8"),
        sep=data.get("sep", ","),
        chunksize=data.get("chunksize", 50000),
        # clases (binario por defecto)
        number_of_classes=data.get("num_of_classes", 2),
    )


def run(args):
    # ---------------- Device ----------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Data ----------------
    training_params = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.workers,
    }

    texts, labels, number_of_classes, sample_weights = load_data(args)

    # Split (solo usamos train para el sweep)
    X_train, _, y_train, _, _, _ = train_test_split(
        texts,
        labels,
        sample_weights,
        test_size=args.validation_split,
        random_state=42,
        stratify=labels,
    )

    training_set = MyDataset(X_train, y_train, args)
    training_generator = DataLoader(training_set, **training_params)

    # ---------------- Model ----------------
    model = CharacterLevelCNN(args, number_of_classes)
    model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()

    # Optimizador (LR inicial = start_lr, scheduler lo irá subiendo)
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.start_lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.start_lr)

    # ---------------- LR Range Test (exponencial) ----------------
    start_lr = float(args.start_lr)
    end_lr = float(args.end_lr)
    lr_find_epochs = int(args.epochs)
    smoothing = float(args.smoothing)

    # Aumenta exponencialmente desde start_lr a end_lr en 'lr_find_epochs' * iters
    total_iters = max(1, lr_find_epochs * len(training_generator))

    def lr_lambda(iter_idx):
        # iter_idx: 0..total_iters-1
        return math.exp(iter_idx * math.log(end_lr / start_lr) / max(1, total_iters - 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    losses = []
    learning_rates = []

    os.makedirs("./plots", exist_ok=True)

    iter_idx = 0
    for epoch in range(lr_find_epochs):
        print(f"[epoch {epoch + 1} / {lr_find_epochs}]")
        progress_bar = tqdm(enumerate(training_generator), total=len(training_generator))
        for _, batch in progress_bar:
            features, targets = batch
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()
            scheduler.step()

            # Log LR y pérdida (suavizada)
            lr = optimizer.param_groups[0]["lr"]
            learning_rates.append(lr)
            if iter_idx == 0:
                losses.append(loss.item())
            else:
                losses.append(smoothing * loss.item() + (1.0 - smoothing) * losses[-1])

            iter_idx += 1

    # ---------------- Plot ----------------
    plt.figure()
    plt.semilogx(learning_rates, losses)
    plt.xlabel("Learning rate (log scale)")
    plt.ylabel("Loss (smoothed)")
    plt.title("LR range test")
    out_path = "./plots/losses_vs_lr.png"
    plt.savefig(out_path)
    print(f"Saved plot to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("CharCNN LR Finder (URLs crudas)")

    # --- Datos / lectura ---
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--data_path", type=str, default="./data/train.csv")
    parser.add_argument("--validation_split", type=float, default=0.2)
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--text_column", type=str, default="URL")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--encoding", type=str, default="utf-8")
    parser.add_argument("--sep", type=str, default=",")

    # --- Preprocesado ---
    parser.add_argument("--steps", nargs="+", default=["normalize_url"])
    parser.add_argument("--truncate_strategy", type=str, default="head+tail", choices=["head", "tail", "head+tail"])
    parser.add_argument("--head_keep", type=int, default=128)

    # --- Vocab / longitud ---
    parser.add_argument("--alphabet", type=str,
                        default="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}")
    parser.add_argument("--extra_characters", type=str, default="")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--number_of_classes", type=int, default=2)

    # --- Entrenamiento corto (solo para el sweep) ---
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--optimizer", type=str, choices=["adam", "sgd"], default="sgd")
    parser.add_argument("--workers", type=int, default=1)

    # --- LR range test ---
    parser.add_argument("--start_lr", type=float, default=1e-5)
    parser.add_argument("--end_lr", type=float, default=1e-1)
    parser.add_argument("--smoothing", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=1)

    # Carga config.json y aplica defaults (sin pisar flags explícitos)
    args_cli, _ = parser.parse_known_args()
    try:
        with open(args_cli.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        apply_config_defaults(parser, cfg)
    except Exception:
        # Si no hay config.json o falla, seguimos con defaults/flags
        pass

    args = parser.parse_args()
    run(args)
