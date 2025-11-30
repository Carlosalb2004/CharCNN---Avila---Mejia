# -*- coding: utf-8 -*-
"""
Focal Loss para clasificación (binaria o multi-clase).

Pensado para tu tarea binaria:
  - label 0 = phishing
  - label 1 = legítima

Parámetros:
- gamma (float): foco en ejemplos difíciles. Suele funcionar bien 2.0.
- alpha (None | float | list/tuple | torch.Tensor):
    * None            -> sin pesos por clase
    * float in [0,1]  -> [alpha, 1-alpha] (para binario)
    * list/tuple len=C -> pesos por clase
    * tensor shape (C,) -> pesos por clase
- reduction ('mean' | 'sum' | 'none'): cómo reducir la pérdida
- ignore_index (int | None): etiqueta a ignorar (no contribuye a la pérdida)

Uso típico (binario desbalanceado):
  # Si clase 0 (phishing) es minoritaria, p.ej. alpha=0.75:
  criterion = FocalLoss(gamma=2.0, alpha=0.75, reduction='mean')

Entrena siempre con logits (sin softmax previo).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Sequence


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        reduction: str = "mean",
        ignore_index: Optional[int] = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        self.ignore_index = ignore_index
        self.eps = float(eps)

        # Normaliza alpha a tensor 1D [C] o None
        if alpha is None:
            self.register_buffer("alpha", None, persistent=False)
        else:
            if isinstance(alpha, (float, int)):
                # Para binario, interpreta como [alpha, 1-alpha]
                a0 = float(alpha)
                alpha_tensor = torch.tensor([a0, 1.0 - a0], dtype=torch.float32)
            elif isinstance(alpha, (list, tuple)):
                alpha_tensor = torch.tensor(list(alpha), dtype=torch.float32)
            elif isinstance(alpha, torch.Tensor):
                alpha_tensor = alpha.to(dtype=torch.float32)
            else:
                raise TypeError("alpha debe ser None, float, lista/tupla o torch.Tensor")

            self.register_buffer("alpha", alpha_tensor, persistent=False)

        if self.reduction not in ("none", "mean", "sum"):
            raise ValueError("reduction debe ser 'none', 'mean' o 'sum'.")

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        input : logits de forma [N, C] (o [N, C, ...] que se aplanan)
        target: etiquetas long de forma [N] (valores en [0, C-1])
        """
        # Aplanar si vienen dimensiones extra (N,C,H,W -> N*H*W, C)
        if input.dim() > 2:
            input = input.view(input.size(0), input.size(1), -1)       # N,C,H*W
            input = input.transpose(1, 2).contiguous().view(-1, input.size(1))  # N*H*W,C
        C = input.size(1)

        # Asegura dtype/shape del target
        if target.dim() > 1:
            target = target.view(-1)
        target = target.to(dtype=torch.long, device=input.device)

        # Construye máscara de ignore_index si aplica
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index)
            if valid_mask.sum() == 0:
                # nada válido: devuelve 0 del tipo correcto
                return input.new_zeros([], dtype=input.dtype)
        else:
            valid_mask = torch.ones_like(target, dtype=torch.bool)

        # log_softmax estable
        logpt = F.log_softmax(input, dim=1)  # [N, C]
        # Selecciona log-prob de la clase correcta
        logpt = logpt.gather(1, target.unsqueeze(1)).squeeze(1)  # [N]
        # Probabilidad pt
        pt = logpt.exp().clamp_min(self.eps)  # [N], evita 0 exacto

        # Peso alpha por clase (si se definió)
        if self.alpha is not None:
            if self.alpha.numel() != C:
                raise ValueError(f"alpha tiene longitud {self.alpha.numel()} pero input tiene C={C}.")
            alpha_t = self.alpha.to(device=input.device, dtype=input.dtype).gather(0, target)  # [N]
        else:
            alpha_t = torch.ones_like(pt, dtype=input.dtype)

        # Focal loss por muestra
        # loss_i = - alpha_t * (1 - pt)^gamma * log(pt)
        focal_factor = (1.0 - pt).pow(self.gamma)
        loss = -alpha_t * focal_factor * logpt  # [N]

        # Aplica máscara de válidos
        loss = loss[valid_mask]

        # Reducir
        if self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "mean":
            denom = max(loss.numel(), 1)
            return loss.sum() / denom
        else:
            return loss

