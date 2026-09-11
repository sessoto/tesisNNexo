"""
Medición directa del campo receptivo — el objetivo 4 de la propuesta.

    "Construiré la variante puramente convolucional con profundidad suficiente
     para que su campo receptivo cubra la totalidad de cada vista, y lo
     verificaré mediante medición directa, evitando así una comparación sesgada
     en su contra."

El valor analítico ya se conoce (CONTEXTO.md §5.6, §5.8): la pila dilatada tiene
RF 511 sobre 500 posiciones, y compuesto con la extracción da 2068 bins crudos
sobre 2001. El objetivo pide **medirlo**, no derivarlo. Este módulo lo mide sobre
el modelo real.

QUÉ SE MIDE

Para una posición de salida `j`, el conjunto de bins de entrada de los que
depende: aquellos donde el gradiente de la salida `j` es no nulo. De ese conjunto
salen dos cifras distintas, y hacen falta las dos:

  alcance    cuán lejos llega: max − min + 1
  huecos     cuántas posiciones *dentro* de ese alcance quedan sin conexión

Una pila dilatada puede tener alcance total y aun así huecos: es el *gridding*,
que ocurre si las dilataciones no incluyen el 1. Medir solo el alcance no lo
detectaría (§5.6). Verificado con una prueba negativa: una pila con dilataciones
2·4·8 da 14 huecos —solo alcanza desplazamientos pares— y la pila 1·2·4·8 da 0.

DÓNDE SE MIDE

Sobre las características **antes del pooling** (`Rama.caracteristicas`).
Después del pooling cualquier salida depende trivialmente de toda la vista, y la
medición no diría nada del mecanismo.

El modelo se mide en modo `eval`: con `BatchNorm` en modo entrenamiento las
muestras del lote se acoplan y el gradiente de una salida dependería de las
otras entradas del lote.

SEMILLAS

Se toma la unión sobre varias entradas aleatorias como resguardo contra ReLUs
apagadas, que cortan el gradiente de los caminos que pasan por ellas. Medido: en
la variante conv, **una sola semilla ya alcanza los 2001 bins**. Se había
supuesto que `MaxPool1d(2)` dejaría a cada muestra con ~1/4 de los bins con
gradiente, pero las dos convoluciones previas a cada pool reparten cada bin
sobre ~9 posiciones y alguna siempre gana el máximo. Las 64 semillas por
defecto cuestan 0,6 s y quedan como margen, no como necesidad.

ALCANCE ESTRUCTURAL CONTRA ALCANCE NUMÉRICO

El criterio es "gradiente distinto de cero". En float32 un gradiente menor que
~1,4·10⁻⁴⁵ se representa como cero exacto, y eso tiene una consecuencia medida en
la variante `recurrence`:

  - Con pesos iniciales, el gradiente del BiLSTM decae **×0,65 por paso**: a 25
    pasos del centro vale 1,7·10⁻⁷ del máximo, a 200 pasos 1,6·10⁻³⁸, y a ~230
    pasos se hace cero exacto en float32.
  - Medido: la rama global alcanza **1829 de 2001** bins en float32 y **2001 de
    2001** en float64. La diferencia es numérica, no estructural: el campo
    receptivo del BiLSTM es total por construcción.

Por eso **el objetivo 4 se exige solo a la variante `conv`**, que es de la que
habla. Para `attention` y `recurrence` las mediciones se reportan sin exigir.
La atención cubre la vista en todas las configuraciones medidas.

Uso:
    python -m tesisnnexo.receptive                    # las tres variantes
    python -m tesisnnexo.receptive --variante conv
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .models.build import Clasificador, Rama

SEMILLAS = 64


@dataclass
class CampoReceptivo:
    """Lo medido para una posición de salida."""

    donde: str
    tipo: str
    largo_entrada: int
    posicion: int
    dependencias: np.ndarray        # índices de entrada con gradiente no nulo
    rf_analitico: int | None        # None = total por construcción

    @property
    def alcanzados(self) -> int:
        return len(self.dependencias)

    @property
    def alcance(self) -> int:
        if self.alcanzados == 0:
            return 0
        return int(self.dependencias.max() - self.dependencias.min() + 1)

    @property
    def huecos(self) -> int:
        """Posiciones dentro del alcance que no quedaron conectadas: gridding."""
        return self.alcance - self.alcanzados

    @property
    def cubre_vista(self) -> bool:
        return self.alcanzados == self.largo_entrada

    def __str__(self) -> str:
        rf = "total" if self.rf_analitico is None else str(self.rf_analitico)
        veredicto = "CUBRE LA VISTA" if self.cubre_vista else "no cubre"
        return (f"{self.donde:<8} pos={self.posicion:<4} "
                f"alcanza {self.alcanzados:>5} de {self.largo_entrada:<5} "
                f"alcance={self.alcance:<5} huecos={self.huecos:<4} "
                f"RF analítico={rf:<6} {veredicto}")


# --------------------------------------------------------------------------
def _dependencias(f: Callable[[torch.Tensor], torch.Tensor], largo: int,
                  canales: int, posicion: int, semillas: int = SEMILLAS,
                  lote: int = 16, semilla: int = 0) -> np.ndarray:
    """Unión, sobre `semillas` entradas aleatorias, de los bins con gradiente.

    `f` recibe (B, largo, canales) y devuelve (B, C, L'). Se procesa en lotes
    para acotar la memoria; como el modelo está en modo eval, el gradiente de
    la muestra b solo depende de la entrada b, así que sumar sobre el lote no
    mezcla muestras. La entrada se crea con el dtype por defecto, de modo que
    medir en float64 es cuestión de `torch.set_default_dtype`.
    """
    gen = torch.Generator().manual_seed(semilla)
    alcanzado = torch.zeros(largo, dtype=torch.bool)
    for inicio in range(0, semillas, lote):
        b = min(lote, semillas - inicio)
        x = torch.randn(b, largo, canales, generator=gen).requires_grad_(True)
        f(x)[:, :, posicion].sum().backward()
        alcanzado |= (x.grad.abs().sum(dim=2) > 0).any(dim=0)
    return np.flatnonzero(alcanzado.numpy())


def rf_analitico_rama(rama: Rama) -> int | None:
    """Composición de la extracción con el mecanismo, en bins crudos.

    `RF = RF_ext + (RF_mec − 1) · salto`, donde el salto de la extracción es
    `pool ** n_bloques` = 4. Para la variante conv sobre la vista global da
    28 + 510 · 4 = 2068. Las otras dos tienen RF total por construcción.
    """
    rf_mec = getattr(rama.mecanismo, "rf", None)
    if rf_mec is None:
        return None
    ext = rama.extraccion
    return ext.campo_receptivo() + (rf_mec - 1) * ext.pool ** ext.n_bloques


def medir_rama(rama: Rama, posicion: int | None = None, *,
               semillas: int = SEMILLAS, donde: str = "", tipo: str = ""
               ) -> CampoReceptivo:
    """Campo receptivo de una rama completa, de los bins crudos a antes del pooling.

    Por defecto mide la posición central de la salida del mecanismo, que es la
    que el objetivo 4 exige que abarque toda la vista. Las posiciones del borde
    alcanzan menos —su campo receptivo cae en parte sobre el relleno— y eso es
    inherente a cualquier convolución de campo finito.
    """
    rama.eval()
    pos = rama.largo_mec // 2 if posicion is None else posicion
    dep = _dependencias(rama.caracteristicas, rama.largo_entrada, 1, pos, semillas)
    return CampoReceptivo(donde, tipo, rama.largo_entrada, pos, dep,
                          rf_analitico_rama(rama))


def medir_mecanismo(mecanismo: torch.nn.Module, canales: int, largo: int, *,
                    semillas: int = 16, donde: str = "aislado") -> CampoReceptivo:
    """Campo receptivo del mecanismo solo, en sus propias posiciones.

    Se mide sobre una secuencia **más larga** que la vista real, para que el
    borde no recorte el alcance: sobre 500 posiciones un RF de 511 aparecería
    como 500. Sirve para verificar el 511 y el 63 tal cual.
    """
    mecanismo.eval()
    pos = largo // 2
    dep = _dependencias(lambda x: mecanismo(x).transpose(1, 2), largo, canales,
                        pos, semillas)
    return CampoReceptivo(donde, "", largo, pos, dep,
                          getattr(mecanismo, "rf", None))


def verificar_objetivo_4(modelo: Clasificador, semillas: int = SEMILLAS
                         ) -> list[CampoReceptivo]:
    """Mide las dos ramas; en la variante conv, falla si alguna no cubre o tiene huecos.

    Solo se exige a `conv` porque es de la que habla el objetivo 4. Para
    `recurrence`, además, el criterio de gradiente no nulo subestima en float32
    un campo receptivo que es total por construcción (ver el docstring del
    módulo), así que exigirle cobertura mediría un límite de la aritmética y no
    del mecanismo.
    """
    medidos, fallos = [], []
    for donde, rama in (("global", modelo.rama_global), ("local", modelo.rama_local)):
        cr = medir_rama(rama, semillas=semillas, donde=donde, tipo=modelo.tipo)
        medidos.append(cr)
        if modelo.tipo != "conv":
            continue
        if not cr.cubre_vista:
            fallos.append(f"conv/{donde}: alcanza {cr.alcanzados} de "
                          f"{cr.largo_entrada} bins")
        if cr.huecos:
            fallos.append(f"conv/{donde}: {cr.huecos} huecos dentro del alcance")
    if fallos:
        raise AssertionError("objetivo 4 no se cumple:\n  " + "\n  ".join(fallos))
    return medidos


# --------------------------------------------------------------------------
def main() -> None:
    from .budget import despejar

    ap = argparse.ArgumentParser(description="Mide el campo receptivo por gradiente.")
    ap.add_argument("--variante", choices=("conv", "attention", "recurrence"))
    ap.add_argument("--semillas", type=int, default=SEMILLAS)
    args = ap.parse_args()

    variantes = [args.variante] if args.variante else ["conv", "attention", "recurrence"]
    for tipo in variantes:
        op = {} if tipo == "conv" else {"n_capas": 1}
        if tipo == "attention":
            op["cabezales"] = 4
        p = despejar(tipo, **op)
        torch.manual_seed(0)
        modelo = Clasificador(tipo, p.c_mec, **op)
        print(f"\n=== {tipo}   C_mec = {p.c_mec} ===")
        for cr in verificar_objetivo_4(modelo, args.semillas):
            print(f"  {cr}")
        if tipo != "conv":
            print("  (se reporta sin exigir: el objetivo 4 es sobre la variante conv)")

        if tipo == "conv":
            print("  mecanismo aislado, en secuencia larga para que el borde no recorte:")
            for donde, rama in (("global", modelo.rama_global),
                                ("local", modelo.rama_local)):
                rf = rama.mecanismo.rf
                cr = medir_mecanismo(rama.mecanismo, p.c_mec, 3 * rf, donde=donde)
                ok = "coincide" if cr.alcance == rf and cr.huecos == 0 else "DIFIERE"
                print(f"    {donde:<7} RF medido {cr.alcance:<4} analítico {rf:<4} "
                      f"huecos {cr.huecos}  -> {ok}")

            print("  perfil por posición, rama global:")
            rama = modelo.rama_global
            for pos in (0, rama.largo_mec // 4, rama.largo_mec // 2,
                        3 * rama.largo_mec // 4, rama.largo_mec - 1):
                cr = medir_rama(rama, pos, semillas=args.semillas, donde="global")
                print(f"    pos {pos:<4} alcanza {cr.alcanzados:>5} de "
                      f"{cr.largo_entrada}  huecos {cr.huecos}")
    print("\nOK: objetivo 4 verificado por medición directa en la variante conv")


if __name__ == "__main__":
    main()
