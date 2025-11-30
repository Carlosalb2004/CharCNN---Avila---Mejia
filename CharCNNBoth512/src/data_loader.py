# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
from collections import Counter
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from . import utils


def get_sample_weights(labels: List[int]) -> np.ndarray:
    """
    Pesos por muestra inversamente proporcionales a la frecuencia de su clase.
    Útil si activas muestreo ponderado en el DataLoader.
    """
    counter = Counter(labels)
    inv = {k: 1.0 / v for k, v in counter.items()}
    return np.asarray([inv[int(l)] for l in labels], dtype=np.float32)


def _slice_text_for_url(text: str, max_length: int,
                        strategy: str = "head+tail",
                        head_keep: int = 128) -> List[str]:
    """
    Recorta preservando señales útiles de URLs.
    - head      : primeros max_length chars
    - tail      : últimos  max_length chars
    - head+tail : primeros head_keep + últimos (max_length - head_keep)
    """
    seq = list(text or "")
    L = len(seq)
    if L <= max_length:
        return seq
    if strategy == "head":
        return seq[:max_length]
    if strategy == "tail":
        return seq[-max_length:]
    # head+tail por defecto
    head = min(head_keep, max_length)
    tail = max_length - head
    return seq[:head] + seq[-tail:]


def load_data(args):
    """
    Carga el CSV por chunks, aplica steps de preprocesado UNA SOLA VEZ y devuelve:
    texts (ya procesado), labels, number_of_classes, sample_weights
    """
    chunks = pd.read_csv(
        args.data_path,
        usecols=[args.text_column, args.label_column],
        chunksize=getattr(args, "chunksize", 50000),
        encoding=getattr(args, "encoding", "utf-8"),
        nrows=getattr(args, "max_rows", None),
        sep=getattr(args, "sep", ","),
    )

    texts: List[str] = []
    labels: List[int] = []

    for df_chunk in tqdm(chunks):
        aux_df = df_chunk.copy()

        # Filtra nulos / cadenas vacías
        aux_df = aux_df[~aux_df[args.text_column].isnull()]
        aux_df = aux_df[aux_df[args.text_column].map(lambda x: isinstance(x, str) and len(x) > 0)]

        # Preprocesado consistente (p. ej., normalize_url) — se hace SOLO aquí
        aux_df["processed_text"] = aux_df[args.text_column].map(
            lambda t: utils.process_text(getattr(args, "steps", []), t)
        )

        # Etiquetas a int (0/1)
        s_label = pd.to_numeric(aux_df[args.label_column], errors="coerce").dropna().astype(int)
        aux_df = aux_df.loc[s_label.index]

        texts += aux_df["processed_text"].tolist()
        labels += s_label.tolist()

    # Opcional: reagrupar etiquetas legacy (no aplica a binario 0/1, se deja por compatibilidad)
    if bool(getattr(args, "group_labels", 0)):
        if bool(getattr(args, "ignore_center", 0)):
            label_ignored = getattr(args, "label_ignored", 3)
            clean = [(t, l) for t, l in zip(texts, labels) if l != label_ignored]
            texts = [t for t, _ in clean]
            labels = [0 if l in (1, 2) else 1 for _, l in clean]
        else:
            labels = [{1: 0, 2: 0, 3: 1, 4: 2, 5: 2}.get(int(l), int(l)) for l in labels]

    # Balanceo opcional por downsampling
    if bool(getattr(args, "balance", 0)):
        counter = Counter(labels)
        keys = list(counter.keys())
        count_min = int(np.min(list(counter.values())))
        ratio = float(getattr(args, "ratio", 1.0))
        new_texts, new_labels = [], []
        for k in keys:
            cls_items = [(t, l) for t, l in zip(texts, labels) if l == k]
            keep = int(ratio * count_min)
            new_texts.extend([t for t, _ in cls_items][:keep])
            new_labels.extend([l for _, l in cls_items][:keep])
        texts, labels = new_texts, new_labels

    number_of_classes = len(set(labels))
    print(f"data loaded successfully with {len(texts)} rows and {number_of_classes} labels")
    print("Distribution of the classes", Counter(labels))

    sample_weights = get_sample_weights(labels)
    return texts, labels, number_of_classes, sample_weights


class MyDataset(Dataset):
    """
    Dataset para CharCNN puro con URLs crudas:
      - Entrada: one-hot [max_length, num_chars]
      - Label  : 0 (phishing) / 1 (legítima)
    """
    def __init__(self, texts: List[str], labels: List[int], args):
        assert len(texts) == len(labels), "texts y labels deben tener la misma longitud"

        self.texts = texts                # <-- ya vienen PREPROCESADAS desde load_data
        self.labels = [int(y) for y in labels]
        self.length = len(self.texts)

        # Vocabulario + canales (usar longitud real del vocab)
        self.vocabulary = (getattr(args, "alphabet", "") or "") + (getattr(args, "extra_characters", "") or "")
        self.number_of_characters = len(self.vocabulary)
        if self.number_of_characters == 0:
            raise ValueError("El alfabeto no puede estar vacío. Proporcione --alphabet adecuado.")

        self.char_to_idx = {ch: i for i, ch in enumerate(self.vocabulary)}

        # Longitud y truncado
        self.max_length = int(getattr(args, "max_length", 512) or 512)
        self.truncate_strategy = getattr(args, "truncate_strategy", "head+tail") or "head+tail"
        self.head_keep = int(getattr(args, "head_keep", 128) or 128)

        # Matriz identidad para one-hot (para índices válidos)
        self.identity_mat = np.identity(self.number_of_characters, dtype=np.float32)

    def __len__(self):
        return self.length

    def _one_hot_rows(self, seq: List[str]) -> np.ndarray:
        """
        Convierte lista de chars a matriz one-hot:
        - chars fuera del vocab -> vector cero (UNK)
        - no elimina chars (preserva posiciones)
        """
        rows = []
        for ch in seq:
            idx = self.char_to_idx.get(ch, None)
            if idx is None:
                rows.append(np.zeros(self.number_of_characters, dtype=np.float32))  # UNK
            else:
                rows.append(self.identity_mat[idx])
        if len(rows) == 0:
            return np.zeros((0, self.number_of_characters), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        # raw_text YA está preprocesado en load_data (normalize_url, etc.)
        raw_text = self.texts[index]

        # Recorte URL-aware (sin reverse)
        seq = _slice_text_for_url(raw_text, self.max_length, self.truncate_strategy, self.head_keep)

        # One-hot con UNK=0
        data = self._one_hot_rows(seq)

        # Padding si faltó longitud
        L = len(data)
        if L < self.max_length:
            pad = np.zeros((self.max_length - L, self.number_of_characters), dtype=np.float32)
            data = np.concatenate([data, pad], axis=0)

        # Tensores
        x = torch.from_numpy(data)   # [L, C] float32
        y = int(self.labels[index])  # 0/1
        return x, y
