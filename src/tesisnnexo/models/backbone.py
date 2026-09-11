"""
La etapa de extracción compartida: idéntica en las tres variantes.

Dos bloques por rama, cada uno de dos convoluciones de kernel 5 más un maxpool
de 2, con progresión de canales 1 → 32 → 64 (CONTEXTO.md §5.8):

    global  2001 → 1000 → 500 × 64
    local    201 →  100 →  50 × 64

Por qué dos convoluciones por bloque y no una: el criterio es que la extracción
alcance a ver un **tránsito entero** antes de entregarle los rasgos al mecanismo,
para que emita descriptores de forma y no fragmentos. En la vista global ese
criterio no se puede aplicar —el ancho del tránsito varía más de cien veces— pero
en la local sí, y de forma tajante: como la ventana mide 8 duraciones sobre 201
bins, **el tránsito ocupa ~25 bins en todas las estrellas**. Con una convolución
por bloque el campo receptivo es 16 y no llega; con dos es 28 y sí.

Por qué `C_comp = 64` y no los 256 de AstroNet: la capacidad en el punto del
mecanismo es `L × C`. Como el punto de inserción dejó `L = 500` en vez de
comprimir a 62, 500 × 64 = 32.000 duplica los 59 × 256 = 15.104 de AstroNet.
"""
from __future__ import annotations

import torch
from torch import nn


class BloqueExtraccion(nn.Module):
    """Dos convoluciones de kernel `kernel` más un maxpool que parte el largo."""

    def __init__(self, entrada: int, salida: int, kernel: int = 5, pool: int = 2):
        super().__init__()
        relleno = kernel // 2                      # 'same': conserva el largo
        self.cuerpo = nn.Sequential(
            nn.Conv1d(entrada, salida, kernel, padding=relleno),
            nn.BatchNorm1d(salida),
            nn.ReLU(),
            nn.Conv1d(salida, salida, kernel, padding=relleno),
            nn.BatchNorm1d(salida),
            nn.ReLU(),
            nn.MaxPool1d(pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, C, L)
        return self.cuerpo(x)


class Extraccion(nn.Module):
    """La etapa compartida de una rama. Recibe (B, L, 1) y devuelve (B, L', C).

    `L'` es `L` dividido por `pool ** len(canales)`, es decir 2001 → 500 y
    201 → 50 con dos bloques y pool 2. El truncamiento por división entera es
    deliberado y coincide con el punto de inserción declarado.
    """

    def __init__(self, canales: tuple[int, ...] = (32, 64), kernel: int = 5,
                 pool: int = 2):
        super().__init__()
        bloques, entrada = [], 1
        for salida in canales:
            bloques.append(BloqueExtraccion(entrada, salida, kernel, pool))
            entrada = salida
        self.bloques = nn.Sequential(*bloques)
        self.canales_salida = entrada
        self.kernel, self.pool, self.n_bloques = kernel, pool, len(canales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, L, 1)
        return self.bloques(x.transpose(1, 2)).transpose(1, 2)

    def largo_salida(self, largo_entrada: int) -> int:
        largo = largo_entrada
        for _ in range(self.n_bloques):
            largo //= self.pool
        return largo

    def campo_receptivo(self) -> int:
        """RF en bins de entrada, medido analíticamente.

        Cada convolución suma `(kernel−1)·salto` y cada maxpool suma
        `(pool−1)·salto` antes de duplicar el salto. Con dos bloques de dos
        convoluciones k=5 y pool 2 da 28, que es lo que cubre los ~25 bins que
        ocupa el tránsito en la vista local.
        """
        rf, salto = 1, 1
        for _ in range(self.n_bloques):
            for _ in range(2):                     # dos convoluciones por bloque
                rf += (self.kernel - 1) * salto
            rf += (self.pool - 1) * salto
            salto *= self.pool
        return rf

    def extra_repr(self) -> str:
        return f"canales_salida={self.canales_salida}, RF={self.campo_receptivo()}"
