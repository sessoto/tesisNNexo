"""
Nivelación del presupuesto: despeja el ancho interno de cada mecanismo.

El presupuesto es una **restricción del experimento, no una variable a ajustar**
(CONTEXTO.md §5.3). Optuna propone la forma —learning rate, dropout, número de
capas, cabezales— y este módulo despeja el `C_mec` que hace caer el conteo bajo
el techo. Ninguna configuración fuera de presupuesto llega a evaluarse.

Lo que se iguala es **la parte comparada**: mecanismo más sus dos proyecciones,
sumando las dos ramas. La extracción y la cabeza son idénticas en las tres
variantes, así que se suman por encima y no afectan la comparación (§5.7).

    techo de la parte comparada    700.000, duro y sin piso
    modelo completo resultante     ~800.000

POR QUÉ SE CUENTA INSTANCIANDO Y NO CON UNA FÓRMULA

Al verificar `models/` aparecieron tres discrepancias con los cálculos a mano,
todas hacia abajo, y una de ellas habría pasado inadvertida:

  - El BiLSTM de PyTorch tiene **dos** vectores de sesgo, `bias_ih` y `bias_hh`.
    La fórmula correcta es `2·4·(C·H + H² + 2H)`, no `+H`. Un `BiLSTM(126,126)`
    tiene 256.032 parámetros, no 255.024.
  - Las capas de normalización cuentan: 768 de `BatchNorm1d` en la extracción y
    992 de `LayerNorm` en la atención.
  - Con la fórmula equivocada, `recurrence` con `C_mec = 126` se pasaba del
    presupuesto sin que nada lo detectara.

Instanciar cuesta milisegundos por candidato y elimina una clase entera de error
silencioso — que sería el peor error posible acá, porque **el presupuesto
igualado es el control experimental**.

Uso:
    python -m tesisnnexo.budget                     # las tres variantes
    python -m tesisnnexo.budget --variante conv
    python -m tesisnnexo.budget --techo 700000 --variante attention --capas 2
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from .models.build import Clasificador, desglose

TECHO = 700_000


@dataclass
class Presupuesto:
    """El resultado de despejar: el ancho elegido y el reparto que produce."""

    tipo: str
    c_mec: int
    comparado: int
    extraccion: int
    cabeza: int
    total: int
    techo: int
    opciones: dict = field(default_factory=dict)

    @property
    def sobra(self) -> int:
        """Cuánto falta para el techo. Siempre ≥ 0: el techo es duro."""
        return self.techo - self.comparado

    @property
    def uso(self) -> float:
        return self.comparado / self.techo

    def __str__(self) -> str:
        capas = self.opciones.get("n_capas", "8/5" if self.tipo == "conv" else "?")
        return (f"{self.tipo:<11} capas={str(capas):<4} C_mec={self.c_mec:<4} "
                f"comparado={self.comparado:>9,} ({100*self.uso:5.1f}% del techo, "
                f"sobran {self.sobra:,})  total={self.total:>9,}")


# --------------------------------------------------------------------------
def paso_de(tipo: str, opciones: dict) -> int:
    """Granularidad de `C_mec`.

    En `attention`, `C_mec` debe ser divisible por el número de cabezales
    (§5.12): `nn.MultiheadAttention` lo exige. Se busca sobre múltiplos, que es
    equivalente a redondear al múltiplo inferior pero sin candidatos inválidos.
    """
    return opciones.get("cabezales", 4) if tipo == "attention" else 1


def parte_comparada(tipo: str, c_mec: int, **opciones) -> int:
    """Parámetros del mecanismo más sus proyecciones, las dos ramas.

    Instancia el modelo real y cuenta. Reutiliza `desglose()` de `build.py`
    para que no haya dos definiciones de "parte comparada" que puedan divergir.
    """
    return desglose(Clasificador(tipo, c_mec, **opciones))["comparado"]


def despejar(tipo: str, techo: int = TECHO, **opciones) -> Presupuesto:
    """Mayor `C_mec` cuya parte comparada no supera el techo.

    Búsqueda binaria: la parte comparada crece de forma monótona con `C_mec`
    —es cuadrática con coeficientes positivos en las tres variantes— así que
    bastan unas diez instanciaciones en vez de recorrer linealmente.
    """
    paso = paso_de(tipo, opciones)

    if parte_comparada(tipo, paso, **opciones) > techo:
        raise ValueError(
            f"{tipo}: ni el ancho mínimo (C_mec={paso}) entra en {techo:,}; "
            f"necesita {parte_comparada(tipo, paso, **opciones):,}")

    # cota superior: duplicar hasta pasarse
    lo, hi = 1, 2
    while parte_comparada(tipo, hi * paso, **opciones) <= techo:
        lo, hi = hi, hi * 2

    # binaria sobre el número de pasos
    while lo < hi - 1:
        medio = (lo + hi) // 2
        if parte_comparada(tipo, medio * paso, **opciones) <= techo:
            lo = medio
        else:
            hi = medio

    c_mec = lo * paso
    d = desglose(Clasificador(tipo, c_mec, **opciones))
    return Presupuesto(tipo=tipo, c_mec=c_mec, comparado=d["comparado"],
                       extraccion=d["extraccion"], cabeza=d["cabeza"],
                       total=d["total"], techo=techo, opciones=dict(opciones))


def verificar(p: Presupuesto) -> None:
    """Falla si la configuración supera el techo. El techo es duro (§5.7)."""
    if p.comparado > p.techo:
        raise ValueError(
            f"{p.tipo} con C_mec={p.c_mec} usa {p.comparado:,} parámetros "
            f"comparados y el techo es {p.techo:,}")


def dispersion(presupuestos: list[Presupuesto]) -> float:
    """Diferencia relativa entre la mayor y la menor parte comparada."""
    vals = [p.comparado for p in presupuestos]
    return (max(vals) - min(vals)) / max(vals)


# espacio que Optuna puede recorrer (§5.12). `conv` no tiene grados de libertad
# acá: su profundidad la ancla el campo receptivo y no tiene cabezales.
CAPAS = (1, 2, 3)
CABEZALES = (2, 4, 8)


def espacio_completo() -> list[tuple[str, dict]]:
    """Todas las combinaciones de profundidad y cabezales que Optuna puede elegir."""
    esp: list[tuple[str, dict]] = [("conv", {})]
    esp += [("recurrence", {"n_capas": n}) for n in CAPAS]
    esp += [("attention", {"n_capas": n, "cabezales": h})
            for n in CAPAS for h in CABEZALES]
    return esp


def cota_dispersion(techo: int = TECHO) -> tuple[float, Presupuesto, Presupuesto]:
    """Dispersión en el PEOR caso sobre todo el espacio de búsqueda.

    Es la cifra que hay que declarar en la metodología, y no la de un corte
    arbitrario: `C_mec` lo despeja este módulo a partir de lo que Optuna
    proponga, así que la configuración ganadora de cada variante no se conoce
    hasta terminar la búsqueda. Lo que sí se puede garantizar de antemano es que
    **elija lo que elija Optuna, las tres quedan dentro de esta cota**.

    El peor caso lo produce la atención con muchos cabezales: la divisibilidad
    obliga a redondear `C_mec` al múltiplo inferior, y con 8 cabezales ese
    redondeo desperdicia hasta un 5% del presupuesto. Es un sesgo interno de la
    variante `attention` —le rinde más el presupuesto con 2 cabezales que con
    8— que queda declarado y no corregido: restringir el rango sería restringir
    el espacio que Optuna debe poder recorrer (§5.4).
    """
    ps = [despejar(t, techo, **op) for t, op in espacio_completo()]
    lo = min(ps, key=lambda p: p.comparado)
    hi = max(ps, key=lambda p: p.comparado)
    return (hi.comparado - lo.comparado) / hi.comparado, lo, hi


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Despeja C_mec bajo el techo de parámetros.")
    ap.add_argument("--techo", type=int, default=TECHO)
    ap.add_argument("--variante", choices=("conv", "attention", "recurrence"))
    ap.add_argument("--capas", type=int, default=None)
    ap.add_argument("--cabezales", type=int, default=4)
    args = ap.parse_args()

    if args.variante:
        op = {}
        if args.variante != "conv":
            op["n_capas"] = args.capas or 1
        if args.variante == "attention":
            op["cabezales"] = args.cabezales
        p = despejar(args.variante, args.techo, **op)
        verificar(p)
        print(p)
        print(f"\n  extracción {p.extraccion:>9,}   comparado {p.comparado:>9,}   "
              f"cabeza {p.cabeza:>8,}")
        print(f"  la parte comparada es el {100*p.comparado/p.total:.1f}% del modelo")
        return

    print(f"techo de la parte comparada: {args.techo:,}")
    print("espacio factible — C_mec lo despeja este módulo a partir de lo que "
          "Optuna proponga\n")
    for tipo, op in espacio_completo():
        p = despejar(tipo, args.techo, **op)
        verificar(p)
        h = op.get("cabezales", "-")
        print(f"  {p}   cabezales={h}")

    cota, lo, hi = cota_dispersion(args.techo)
    print(f"\n  mínimo  {lo.comparado:>9,}   {lo.tipo}, capas="
          f"{lo.opciones.get('n_capas', '8/5')}, cabezales={lo.opciones.get('cabezales', '-')}")
    print(f"  máximo  {hi.comparado:>9,}   {hi.tipo}, capas="
          f"{hi.opciones.get('n_capas', '8/5')}, cabezales={hi.opciones.get('cabezales', '-')}")
    print(f"\n  COTA DE DISPERSIÓN sobre todo el espacio: {100*cota:.2f}%")
    print("  Elija lo que elija Optuna, las tres variantes quedan dentro de ese")
    print("  margen. Es la tolerancia a declarar en la metodología.")


if __name__ == "__main__":
    main()
