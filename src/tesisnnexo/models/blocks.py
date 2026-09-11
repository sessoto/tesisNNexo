"""
Las piezas intercambiables: los tres mecanismos, y el bloque que usa cada uno.

Este es el único archivo del repositorio donde las tres variantes difieren. Todo
lo demás —extracción, proyecciones, pooling, cabeza, entrenamiento— es común, de
modo que lo que se compare sea el mecanismo y nada más (CONTEXTO.md §5.1, §5.6).

Los tres mecanismos son **operadores secuencia-a-secuencia con campo receptivo
global**: reciben `(B, L, C)` y devuelven `(B, L, C_salida)`, sin cambiar `L`.
Quien los usa se encarga del pooling y de las proyecciones.

    conv        pila de bloques residuales dilatados, dilataciones 1·2·4·8…
    attention   atención multi-cabezal
    recurrence  BiLSTM

Por qué dilatadas en `conv`: la convolución es local, y con kernel 3 el campo
receptivo crece linealmente al apilar (RF = 1 + 2n), de modo que cubrir 500
pasos exigiría 250 capas. Duplicando la dilatación crece exponencialmente
(RF = 2ⁿ⁺¹ − 1) y bastan 8. Dilatar no cuesta parámetros: los tres pesos del
kernel son los mismos, solo cambia de dónde leen (CONTEXTO.md §5.6).
"""
from __future__ import annotations

import math

import torch
from torch import nn


# --------------------------------------------------------------------------
# utilidades de campo receptivo
# --------------------------------------------------------------------------
def campo_receptivo(n_bloques: int, kernel: int = 3) -> int:
    """RF de una pila dilatada con dilataciones 1, 2, 4, … 2^(n-1)."""
    return 1 + (kernel - 1) * (2 ** n_bloques - 1)


def bloques_para_cubrir(largo: int, kernel: int = 3) -> int:
    """Bloques dilatados necesarios para que el RF cubra `largo`.

    Es la regla de CONTEXTO.md §5.9: cada rama lleva los bloques que su vista
    requiere, ni uno más. Sobre 500 da 8; sobre 50 da 5. Poner más sería
    desperdiciar: con L=50, un bloque de dilatación 64 tiene los dos taps
    laterales fuera de los datos en toda posición, de modo que sus pesos reciben
    gradiente cero y quedan congelados en su inicialización.
    """
    n = 1
    while campo_receptivo(n, kernel) < largo:
        n += 1
    return n


# --------------------------------------------------------------------------
# conv
# --------------------------------------------------------------------------
class BloqueDilatadoResidual(nn.Module):
    """Conv1d dilatada + norma + activación + dropout, con atajo residual.

    Residual porque ocho capas apiladas se entrenan mal: el gradiente se atenúa
    al atravesarlas. Con `y = x + F(x)` el bloque aprende la corrección, y si no
    sirve puede aprender `F(x) ≈ 0` y volverse transparente. El atajo es la
    identidad y no tiene parámetros.

    El padding mantiene `L` constante: `padding = dilation · (kernel − 1) / 2`.
    """

    def __init__(self, canales: int, kernel: int = 3, dilatacion: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("el kernel debe ser impar para conservar el largo")
        relleno = dilatacion * (kernel - 1) // 2
        self.conv = nn.Conv1d(canales, canales, kernel,
                              padding=relleno, dilation=dilatacion)
        self.norma = nn.BatchNorm1d(canales)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, C, L)
        return x + self.drop(self.act(self.norma(self.conv(x))))


class MecanismoConv(nn.Module):
    """Pila de bloques residuales dilatados con dilataciones 1, 2, 4, 8, …

    El número de bloques NO es libre: lo fija el campo receptivo necesario para
    cubrir la vista (CONTEXTO.md §5.9). Es la única variante cuya profundidad
    está anclada, porque para la convolución la profundidad *es* el alcance.
    """

    def __init__(self, canales: int, largo: int, kernel: int = 3,
                 dropout: float = 0.0):
        super().__init__()
        self.n_bloques = bloques_para_cubrir(largo, kernel)
        self.rf = campo_receptivo(self.n_bloques, kernel)
        self.bloques = nn.Sequential(*[
            BloqueDilatadoResidual(canales, kernel, 2 ** i, dropout)
            for i in range(self.n_bloques)
        ])
        self.canales_salida = canales

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, L, C)
        return self.bloques(x.transpose(1, 2)).transpose(1, 2)

    def extra_repr(self) -> str:
        return f"bloques={self.n_bloques}, RF={self.rf}"


# --------------------------------------------------------------------------
# attention
# --------------------------------------------------------------------------
class BloqueAtencion(nn.Module):
    """Atención multi-cabezal con atajo residual y normalización.

    Sin red feed-forward: un FFN posicional es un cambio de base que no integra
    contexto, y agregarlo le daría a esta variante capacidad que no es atención.
    Lo que se compara es el mecanismo de integración, no el bloque transformer.
    """

    def __init__(self, canales: int, cabezales: int, dropout: float = 0.0):
        super().__init__()
        if canales % cabezales != 0:
            raise ValueError(
                f"canales={canales} no es divisible por cabezales={cabezales}; "
                "budget.py debe redondear C_mec al múltiplo inferior (§5.12)")
        self.att = nn.MultiheadAttention(canales, cabezales, dropout=dropout,
                                         batch_first=True)
        self.norma = nn.LayerNorm(canales)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, L, C)
        y, _ = self.att(x, x, x, need_weights=False)
        return self.norma(x + self.drop(y))


class MecanismoAtencion(nn.Module):
    """`n_capas` bloques de atención. Una sola ya conecta todas las posiciones,
    así que la profundidad es capacidad, no cobertura: queda como
    hiperparámetro de Optuna (CONTEXTO.md §5.9, §5.12)."""

    def __init__(self, canales: int, n_capas: int = 1, cabezales: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.capas = nn.Sequential(*[
            BloqueAtencion(canales, cabezales, dropout) for _ in range(n_capas)
        ])
        self.canales_salida = canales
        self.rf = None          # total por construcción: toda posición ve todas

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.capas(x)


# --------------------------------------------------------------------------
# recurrence
# --------------------------------------------------------------------------
class MecanismoRecurrencia(nn.Module):
    """BiLSTM de `n_capas`. Devuelve la secuencia completa, no el último estado.

    Devolver la secuencia es lo que mantiene a las tres variantes como
    operadores secuencia-a-secuencia comparables: el pooling posterior es el
    mismo para las tres. Una sola capa ya recorre la secuencia entera en ambos
    sentidos, así que la profundidad es capacidad y queda para Optuna.

    Salida de `2 · hidden` por posición, al concatenar los sentidos.
    """

    def __init__(self, canales: int, n_capas: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(canales, canales, num_layers=n_capas,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if n_capas > 1 else 0.0)
        self.canales_salida = 2 * canales
        self.rf = None          # total: el estado atraviesa toda la secuencia

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, L, C)
        y, _ = self.lstm(x)
        return y                                              # (B, L, 2C)


# --------------------------------------------------------------------------
# fábrica
# --------------------------------------------------------------------------
MECANISMOS = ("conv", "attention", "recurrence")


def construir_mecanismo(tipo: str, canales: int, largo: int, *,
                        n_capas: int = 1, cabezales: int = 4,
                        kernel: int = 3, dropout: float = 0.0) -> nn.Module:
    """Devuelve el mecanismo pedido. Es el único punto donde el tipo importa."""
    if tipo == "conv":
        return MecanismoConv(canales, largo, kernel, dropout)
    if tipo == "attention":
        return MecanismoAtencion(canales, n_capas, cabezales, dropout)
    if tipo == "recurrence":
        return MecanismoRecurrencia(canales, n_capas, dropout)
    raise ValueError(f"mecanismo desconocido: {tipo!r}; esperaba uno de {MECANISMOS}")
