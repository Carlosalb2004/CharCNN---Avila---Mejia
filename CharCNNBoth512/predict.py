# -*- coding: utf-8 -*-
"""
Predicción con CharCNN entrenado para clasificación de URLs crudas.

- Lee config.json (opcional) para sincronizar:
  * alphabet_profile -> args.alphabet
  * preprocessing_steps -> args.steps  (p.ej., ["normalize_url"])
  * max_length, truncate_strategy, head_keep, encoding, etc.
- Usa el mismo preprocesado que train: normalize_url + head+tail + UNK=0.
- Carga el checkpoint (GPU o CPU) y devuelve probabilidades y clase.
"""
import time
import argparse
import json
import torch
import torch.nn.functional as F

from src.model import CharacterLevelCNN
from src import utils

use_cuda = torch.cuda.is_available()
t0 = time.perf_counter()  

def apply_config_defaults(parser: argparse.ArgumentParser, cfg: dict) -> None:
    """Mapea config.json -> defaults del parser (sin pisar flags explícitos)."""
    data = cfg.get("data", {})

    # Perfil de alfabeto
    prof = data.get("alphabet_profile", "en.lower")
    if prof == "en.lower":
        alph = cfg["alphabet"]["en"]["lower"]["alphabet"]
    elif prof == "en.both":
        alph = cfg["alphabet"]["en"]["both"]["alphabet"]
    else:
        alph = cfg["alphabet"]["urls"]["alphabet"]

    parser.set_defaults(
        alphabet=alph,
        extra_characters="",
        steps=data.get("preprocessing_steps", ["normalize_url"]),
        max_length=data.get("max_length", 512),
        truncate_strategy=data.get("truncate_strategy", "head+tail"),
        head_keep=data.get("head_keep", 128),
        number_of_classes=data.get("num_of_classes", 2),
    )


@torch.no_grad()
def predict(args):
    # ----- Modelo -----
    model = CharacterLevelCNN(args, args.number_of_classes)

    # Carga segura en CPU/GPU
    if use_cuda:
        state = torch.load(args.model, map_location="cuda")
        model = model.to("cuda")
    else:
        state = torch.load(args.model, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    # ----- Preprocesado idéntico a train -----
    # utils.preprocess_input espera en args: text, steps, alphabet, extra_characters,
    # max_length, truncate_strategy, head_keep
    processed_input = utils.preprocess_input(args)  # [L, C]
    processed_input = torch.tensor(processed_input).unsqueeze(0)  # [1, L, C]
    if use_cuda:
        processed_input = processed_input.to("cuda")

    # ----- Forward -----
    logits = model(processed_input)             # [1, num_classes]
    probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    pred_prob = float(probs[pred_idx])

    return probs, pred_idx, pred_prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Predict with a pretrained Character-Level CNN for URL classification"
    )

    # --- Config (JSON) ---
    parser.add_argument("--config", type=str, default="config.json")

    # --- Modelo y texto a predecir ---
    parser.add_argument("--model", type=str, required=True, help="ruta del checkpoint .pth")
    parser.add_argument("--text", type=str, required=True, help="URL cruda a clasificar")

    # --- Preprocesado (defaults coherentes; se sobreescriben con config si existe) ---
    parser.add_argument("--steps", nargs="+", default=["normalize_url"])
    parser.add_argument("--truncate_strategy", type=str, default="head+tail",
                        choices=["head", "tail", "head+tail"])
    parser.add_argument("--head_keep", type=int, default=128)

    # --- Vocab / longitud ---
    parser.add_argument(
        "--alphabet",
        type=str,
        default="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}",
    )
    parser.add_argument("--extra_characters", type=str, default="")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--number_of_classes", type=int, default=2)

    # Carga config.json como defaults (sin pisar flags)
    args_cli, _ = parser.parse_known_args()
    try:
        with open(args_cli.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        apply_config_defaults(parser, cfg)
    except Exception:
        # Si no hay config o falla, seguimos con defaults/flags
        pass

    # Parse final (flags > config > defaults)
    args = parser.parse_args()

    probs, pred_idx, pred_prob = predict(args)

    # Salida bonita
    print(f"input : {args.text}")
    print(f"probs : {probs}")           # ej. [p(clase=0), p(clase=1)]
    print(f"class: {pred_idx}  prob: {pred_prob:.4f}")
    print(f"time: {(time.perf_counter()-t0)*1000:.3f} ms")
