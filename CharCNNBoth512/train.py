# -*- coding: utf-8 -*-
import os
import shutil
import json
import argparse
from datetime import datetime
from collections import Counter

from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tensorboardX import SummaryWriter

from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import train_test_split

from src.data_loader import MyDataset, load_data
from src import utils
from src.model import CharacterLevelCNN
from src.focal_loss import FocalLoss


# -------------------------------
# Entrenamiento por una época
# -------------------------------
def train(
    model,
    training_generator,
    optimizer,
    criterion,
    epoch,
    writer,
    log_file,
    scheduler,
    class_names,
    args,
    print_every=25,
):
    model.train()
    losses = utils.AverageMeter()
    accuracies = utils.AverageMeter()
    num_iter_per_epoch = len(training_generator)

    progress_bar = tqdm(enumerate(training_generator), total=num_iter_per_epoch)

    y_true = []
    y_pred = []

    for it, batch in progress_bar:
        features, labels = batch
        if torch.cuda.is_available():
            features = features.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

        optimizer.zero_grad()
        predictions = model(features)               # logits [B, C]

        # Métricas (en CPU)
        y_true += labels.detach().cpu().numpy().tolist()
        y_pred += torch.max(predictions, 1)[1].detach().cpu().numpy().tolist()

        loss = criterion(predictions, labels)
        loss.backward()

        if args.scheduler == "clr":
            scheduler.step()

        optimizer.step()

        training_metrics = utils.get_evaluation(
            labels.detach().cpu().numpy(),
            predictions.detach().cpu().numpy(),
            list_metrics=["accuracy", "f1"],
        )
        losses.update(loss.item(), features.size(0))
        accuracies.update(training_metrics["accuracy"], features.size(0))

        writer.add_scalar("Train/Loss", loss.item(), epoch * num_iter_per_epoch + it)
        writer.add_scalar("Train/Accuracy", training_metrics["accuracy"], epoch * num_iter_per_epoch + it)
        writer.add_scalar("Train/f1", training_metrics["f1"], epoch * num_iter_per_epoch + it)

        if (it % print_every == 0) and (it > 0):
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[Training - Epoch: {epoch+1}], LR: {lr:.6f} , "
                f"Iteration: {it}/{num_iter_per_epoch} , Loss: {losses.avg:.4f}, "
                f"Accuracy: {accuracies.avg:.4f}"
            )

    # Métricas por epoch
    f1_train = f1_score(y_true, y_pred, average="weighted")
    precision_train = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall_train = recall_score(y_true, y_pred, average="weighted", zero_division=0)

    writer.add_scalar("Train/loss/epoch", losses.avg, epoch)
    writer.add_scalar("Train/acc/epoch", accuracies.avg, epoch)
    writer.add_scalar("Train/f1/epoch", f1_train, epoch)
    writer.add_scalar("Train/precision/epoch", precision_train, epoch)
    writer.add_scalar("Train/recall/epoch", recall_train, epoch)

    report = classification_report(y_true, y_pred)
    print(report)

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"Training on Epoch {epoch}\n")
        f.write(f"Average loss: {losses.avg:.6f}\n")
        f.write(f"Average accuracy: {accuracies.avg:.6f}\n")
        f.write(f"F1 score: {f1_train:.6f}\n")
        f.write(f"Precision: {precision_train:.6f}\n")
        f.write(f"Recall: {recall_train:.6f}\n\n")
        f.write(report)
        f.write("\n" + "*" * 25 + "\n")

    return losses.avg, accuracies.avg, f1_train


# -------------------------------
# Evaluación/validación
# -------------------------------
def evaluate(
    model, validation_generator, criterion, epoch, writer, log_file, print_every=25
):
    model.eval()
    losses = utils.AverageMeter()
    accuracies = utils.AverageMeter()
    num_iter_per_epoch = len(validation_generator)

    y_true = []
    y_pred = []

    for it, batch in tqdm(enumerate(validation_generator), total=num_iter_per_epoch):
        features, labels = batch
        if torch.cuda.is_available():
            features = features.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
        with torch.no_grad():
            predictions = model(features)
            loss = criterion(predictions, labels)

        y_true += labels.detach().cpu().numpy().tolist()
        y_pred += torch.max(predictions, 1)[1].detach().cpu().numpy().tolist()

        validation_metrics = utils.get_evaluation(
            labels.detach().cpu().numpy(),
            predictions.detach().cpu().numpy(),
            list_metrics=["accuracy", "f1"],
        )
        losses.update(loss.item(), features.size(0))
        accuracies.update(validation_metrics["accuracy"], features.size(0))

        writer.add_scalar("Test/Loss", loss.item(), epoch * num_iter_per_epoch + it)
        writer.add_scalar("Test/Accuracy", validation_metrics["accuracy"], epoch * num_iter_per_epoch + it)
        writer.add_scalar("Test/f1", validation_metrics["f1"], epoch * num_iter_per_epoch + it)

        if (it % print_every == 0) and (it > 0):
            print(
                f"[Validation - Epoch: {epoch+1}] , "
                f"Iteration: {it}/{num_iter_per_epoch} , "
                f"Loss: {losses.avg:.4f} , Accuracy: {accuracies.avg:.4f}"
            )

    # Métricas por epoch
    f1_test = f1_score(y_true, y_pred, average="weighted")
    precision_test = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall_test = recall_score(y_true, y_pred, average="weighted", zero_division=0)

    writer.add_scalar("Test/loss/epoch", losses.avg, epoch)
    writer.add_scalar("Test/acc/epoch", accuracies.avg, epoch)
    writer.add_scalar("Test/f1/epoch", f1_test, epoch)
    writer.add_scalar("Test/precision/epoch", precision_test, epoch)
    writer.add_scalar("Test/recall/epoch", recall_test, epoch)

    report = classification_report(y_true, y_pred)
    print(report)

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"Validation on Epoch {epoch}\n")
        f.write(f"Average loss: {losses.avg:.6f}\n")
        f.write(f"Average accuracy: {accuracies.avg:.6f}\n")
        f.write(f"F1 score: {f1_test:.6f}\n")
        f.write(f"Precision: {precision_test:.6f}\n")
        f.write(f"Recall: {recall_test:.6f}\n\n")
        f.write(report)
        f.write("\n" + "=" * 50 + "\n")

    return losses.avg, accuracies.avg, f1_test


# -------------------------------
# Main runner
# -------------------------------
def run(args):

    # Borrar logs previos si se pide
    if args.flush_history == 1 and os.path.isdir(args.log_path):
        for f in os.listdir(args.log_path):
            p = os.path.join(args.log_path, f)
            if os.path.isdir(p):
                shutil.rmtree(p)

    now = datetime.now()
    logdir = os.path.join(args.log_path, now.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(args.output, exist_ok=True)  # asegurar carpeta de modelos
    log_file = os.path.join(logdir, "log.txt")
    writer = SummaryWriter(logdir)

    # Data params
    training_params = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.workers,
        "drop_last": True,
    }
    validation_params = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "drop_last": True,
    }

    # Carga datos (preprocesa URLs una vez en load_data)
    texts, labels, number_of_classes, sample_weights = load_data(args)

    # Clases (nombres como strings para reports)
    class_names = [str(c) for c in sorted(set(labels))]

    # Split
    (
        train_texts,
        val_texts,
        train_labels,
        val_labels,
        train_sample_weights,
        _,
    ) = train_test_split(
        texts,
        labels,
        sample_weights,
        test_size=args.validation_split,
        random_state=42,
        stratify=labels,
    )

    training_set = MyDataset(train_texts, train_labels, args)
    validation_set = MyDataset(val_texts, val_labels, args)

    # Sampler opcional (balance por pesos de muestra)
    if bool(args.use_sampler):
        train_sample_weights = torch.from_numpy(train_sample_weights)
        sampler = WeightedRandomSampler(train_sample_weights.double(), len(train_sample_weights))
        training_params["sampler"] = sampler
        training_params["shuffle"] = False

    training_generator = DataLoader(training_set, **training_params)
    validation_generator = DataLoader(validation_set, **validation_params)

    # Modelo
    model = CharacterLevelCNN(args, number_of_classes)
    if torch.cuda.is_available():
        model.cuda()

    # Criterio
    if not bool(args.focal_loss):
        if bool(args.class_weights):
            # pesos por clase inversos a su frecuencia
            class_counts = dict(Counter(train_labels))
            m = max(class_counts.values())
            class_weights = [m / class_counts[k] for k in sorted(class_counts.keys())]
            weights = torch.tensor(class_weights, dtype=torch.float32)
            if torch.cuda.is_available():
                weights = weights.cuda()
            criterion = nn.CrossEntropyLoss(weight=weights)
            print(f"Using CrossEntropyLoss with weights: {weights.detach().cpu().numpy().tolist()}")
        else:
            criterion = nn.CrossEntropyLoss()
    else:
        # FocalLoss binaria: alpha float → interpreta [alpha, 1-alpha]
        if args.alpha is None:
            criterion = FocalLoss(gamma=args.gamma, alpha=None, reduction="mean")
        else:
            criterion = FocalLoss(gamma=args.gamma, alpha=float(args.alpha), reduction="mean")

    # Optimizador
    if args.optimizer == "sgd":
        if args.scheduler == "clr":
            optimizer = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9, weight_decay=1e-5)
        else:
            optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9)
    else:  # adam
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    # Scheduler
    if args.scheduler == "clr":
        stepsize = int(args.stepsize * len(training_generator))
        lr_lambda = utils.cyclical_lr(stepsize, args.min_lr, args.max_lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        scheduler = None

    # Loop de entrenamiento
    best_f1 = 0.0
    best_epoch = 0

    for epoch in range(args.epochs):
        train_loss, train_acc, train_f1 = train(
            model,
            training_generator,
            optimizer,
            criterion,
            epoch,
            writer,
            log_file,
            scheduler,
            class_names,
            args,
            args.log_every,
        )

        val_loss, val_acc, val_f1 = evaluate(
            model,
            validation_generator,
            criterion,
            epoch,
            writer,
            log_file,
            args.log_every,
        )

        print(
            f"[Epoch: {epoch+1} / {args.epochs}]  "
            f"train_loss: {train_loss:.4f}  train_acc: {train_acc:.4f}  "
            f"val_loss: {val_loss:.4f}  val_acc: {val_acc:.4f}"
        )
        print("=" * 50)

        # Scheduler "step" (enfriamiento sencillo)
        if args.scheduler == "step":
            if args.optimizer == "sgd" and ((epoch + 1) % 3 == 0) and epoch > 0:
                current_lr = optimizer.param_groups[0]["lr"] / 2.0
                print(f"Decreasing learning rate to {current_lr}")
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

        # Checkpoint (mejor F1)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            if args.checkpoint == 1:
                ckpt_path = os.path.join(
                    args.output,
                    "model_{}_epoch_{}_maxlen_{}_lr_{}_loss_{}_acc_{}_f1_{}.pth".format(
                        args.model_name,
                        epoch,
                        args.max_length,
                        optimizer.param_groups[0]["lr"],
                        round(val_loss, 4),
                        round(val_acc, 4),
                        round(val_f1, 4),
                    ),
                )
                torch.save(model.state_dict(), ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")

        # Early stopping (opcional)
        if bool(args.early_stopping) and (epoch - best_epoch > args.patience > 0):
            print(
                f"Stop training at epoch {epoch}. Best F1 {best_f1:.4f} at epoch {best_epoch}."
            )
            break


# -------------------------------
# Entry point + parser
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser("Character Based CNN for URL classification")

    # --- Config (JSON) ---
    parser.add_argument("--config", type=str, default="config.json")

    # --- Datos / lectura ---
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
    parser.add_argument(
        "--alphabet",
        type=str,
        default="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}",
    )
    parser.add_argument("--extra_characters", type=str, default="")
    parser.add_argument("--max_length", type=int, default=512)

    # --- Entrenamiento ---
    parser.add_argument("--dropout_input", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--optimizer", type=str, choices=["adam", "sgd"], default="sgd")
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--class_weights", type=int, default=0, choices=[0, 1])
    parser.add_argument("--focal_loss", type=int, default=0, choices=[0, 1])
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--use_sampler", type=int, default=0, choices=[0, 1])

    # --- Scheduler ---
    parser.add_argument("--scheduler", type=str, default="step", choices=["clr", "step"])
    parser.add_argument("--min_lr", type=float, default=1.7e-3)
    parser.add_argument("--max_lr", type=float, default=1e-2)
    parser.add_argument("--stepsize", type=float, default=4)

    # --- Early stopping / logging / paths ---
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--early_stopping", type=int, default=0, choices=[0, 1])
    parser.add_argument("--checkpoint", type=int, choices=[0, 1], default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--log_path", type=str, default="./logs/")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--log_f1", type=int, default=1, choices=[0, 1])
    parser.add_argument("--flush_history", type=int, default=1, choices=[0, 1])
    parser.add_argument("--output", type=str, default="./models/")
    parser.add_argument("--model_name", type=str, default="charcnn_urls")

    # ---- Cargar config.json y setear defaults (sin pisar flags) ----
    args_cli, _ = parser.parse_known_args()
    try:
        with open(args_cli.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        # Mapear perfil de alfabeto
        prof = cfg.get("data", {}).get("alphabet_profile", "en.lower")
        if prof == "en.lower":
            alph = cfg["alphabet"]["en"]["lower"]["alphabet"]
        elif prof == "en.both":
            alph = cfg["alphabet"]["en"]["both"]["alphabet"]
        else:
            alph = cfg["alphabet"]["urls"]["alphabet"]

        data = cfg.get("data", {})
        parser.set_defaults(
            alphabet=alph,
            extra_characters="",
            steps=data.get("preprocessing_steps", ["normalize_url"]),
            max_length=data.get("max_length", 512),
            truncate_strategy=data.get("truncate_strategy", "head+tail"),
            head_keep=data.get("head_keep", 128),
            text_column=data.get("text_column", "URL"),
            label_column=data.get("label_column", "label"),
            encoding=data.get("encoding", "utf-8"),
            sep=data.get("sep", ","),
            chunksize=data.get("chunksize", 50000),
        )
    except Exception:
        # Si no hay config.json, seguimos con defaults/flags
        pass

    # Parseo final (flags > config > defaults)
    args = parser.parse_args()
    run(args)


