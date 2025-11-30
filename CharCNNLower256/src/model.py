# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.init as init

class CharacterLevelCNN(nn.Module):
    """
    CharCNN para clasificación de URLs crudas.
    Espera tensores [B, L, C] (one-hot por carácter).
    Devuelve logits [B, num_classes].
    """
    def __init__(self, args, number_of_classes: int):
        super().__init__()

        # ------------------------------------------------------------
        # Canales de entrada (in_channels) = tamaño real del alfabeto
        # ------------------------------------------------------------
        self.in_channels = len((getattr(args, "alphabet", "") or "") +
                               (getattr(args, "extra_characters", "") or ""))
        if self.in_channels <= 0:
            raise ValueError(
                "in_channels=0. Asegúrate de pasar --alphabet (y extra_characters si aplica)."
            )

        self.max_length = int(getattr(args, "max_length", 256) or 256)
        self.num_classes = int(number_of_classes)

        # Dropout de entrada (1D)
        p_in = float(getattr(args, "dropout_input", 0.05) or 0.05)
        self.dropout_input = nn.Dropout(p=p_in)

        # ------------------------------------------------------------
        # Pila Convolucional (igual al repo original)
        # ------------------------------------------------------------
        self.conv1 = nn.Sequential(
            nn.Conv1d(self.in_channels, 256, kernel_size=7, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=7, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
        )
        self.conv6 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(3),
        )

        # ------------------------------------------------------------
        # Determinar dimensión tras convs para las FC
        # ------------------------------------------------------------
        self.output_dimension = self._get_conv_output_dim()

        # ------------------------------------------------------------
        # Clasificador completamente conectado
        # ------------------------------------------------------------
        self.fc1 = nn.Sequential(
            nn.Linear(self.output_dimension, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
        )
        self.fc3 = nn.Linear(1024, self.num_classes)

        # Inicialización de pesos
        self._init_weights()

    # -------------------------
    # Utilidades internas
    # -------------------------
    def _get_conv_output_dim(self) -> int:
        """
        Pasa un tensor dummy por las convs para calcular la dimensión
        de entrada a la primera capa fully-connected.
        """
        with torch.no_grad():
            # Dummy: batch pequeño para ahorrar memoria
            x = torch.zeros(2, self.max_length, self.in_channels)  # [B, L, C]
            x = x.transpose(1, 2)  # -> [B, C, L]
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.conv6(x)
            x = x.reshape(x.size(0), -1)
            return x.size(1)

    def _init_weights(self) -> None:
        """
        Inicialización Kaiming/He para convs y lineales (ReLU-friendly).
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    # -------------------------
    # Forward / Embedding
    # -------------------------
    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Aplica dropout de entrada, transpone a [B, C, L] y pasa por convs.
        """
        x = self.dropout_input(x)  # [B, L, C]
        x = x.transpose(1, 2)      # [B, C, L]
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = x.reshape(x.size(0), -1)
        return x

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Devuelve el embedding (salida de fc2) para usos futuros (p. ej. híbrido).
        No altera el forward normal.
        """
        x = self._forward_conv(x)
        x = self.fc1(x)
        x = self.fc2(x)  # -> [B, 1024]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward estándar: logits [B, num_classes]
        """
        x = self._forward_conv(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

