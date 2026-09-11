"""
Arma el clasificador completo desde la configuración.

Un solo camino de código: las tres variantes se construyen con esta misma
función y difieren únicamente en `mecanismo.tipo`. Si alguna necesitara una
excepción acá, el control experimental se habría roto — la diferencia habría
dejado de estar declarada en el YAML (CONTEXTO.md §7).

    global 2001×1 → [extracción] → 500×64 → [proy] → [mecanismo] → [proy] → pool ┐
                                                                                 ├→ cabeza → logit
    local   201×1 → [extracción] →  50×64 → [proy] → [mecanismo] → [proy] → pool ┘

Las dos ramas **nunca se mezclan**: cada una tiene su extracción, su mecanismo y
sus proyecciones, y se juntan solo en la cabeza (CONTEXTO.md §5.9).

Las proyecciones son convoluciones de kernel 1 que entran y salen del ancho
interno del mecanismo. Hacen falta porque a igual presupuesto cada mecanismo
requiere un ancho distinto —la atención 2,5× el de la convolución— pero la
extracción compartida entrega un solo `C_comp`. Un kernel 1 no tiene campo
receptivo, así que no integra contexto: es un cambio de base, no un mecanismo
(CONTEXTO.md §5.7).
"""
from __future__ import annotations

import torch
from torch import nn

from .backbone import Extraccion
from .blocks import construir_mecanismo


class Rama(nn.Module):
    """Una vista, de la entrada cruda al vector agrupado."""

    def __init__(self, largo: int, tipo: str, c_mec: int, *,
                 canales_ext: tuple[int, ...] = (32, 64), kernel_ext: int = 5,
                 pool: int = 2, kernel_mec: int = 3, n_capas: int = 1,
                 cabezales: int = 4, dropout: float = 0.0):
        super().__init__()
        self.extraccion = Extraccion(canales_ext, kernel_ext, pool)
        c_comp = self.extraccion.canales_salida
        self.largo_entrada = largo
        self.largo_mec = self.extraccion.largo_salida(largo)

        self.proy_entrada = nn.Conv1d(c_comp, c_mec, kernel_size=1)
        self.mecanismo = construir_mecanismo(
            tipo, c_mec, self.largo_mec, n_capas=n_capas,
            cabezales=cabezales, kernel=kernel_mec, dropout=dropout)
        self.proy_salida = nn.Conv1d(self.mecanismo.canales_salida, c_comp,
                                     kernel_size=1)
        self.dims_salida = 2 * c_comp          # promedio y máximo concatenados

    def caracteristicas(self, x: torch.Tensor) -> torch.Tensor:
        """Todo menos el pooling: (B, L, 1) → (B, C_comp, L').

        Existe por separado porque es donde se mide el campo receptivo
        (`receptive.py`). Después del pooling cualquier salida depende
        trivialmente de toda la vista, y la medición no diría nada del mecanismo.
        """
        h = self.extraccion(x)                                # (B, L', C_comp)
        h = self.proy_entrada(h.transpose(1, 2)).transpose(1, 2)
        h = self.mecanismo(h)                                 # (B, L', C_mec')
        return self.proy_salida(h.transpose(1, 2))            # (B, C_comp, L')

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, L, 1)
        h = self.caracteristicas(x)
        # El pooling no destruye la posición: el mecanismo ya la codificó en los
        # canales, porque su campo receptivo abarca la vista entera (§5.10).
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)


class Clasificador(nn.Module):
    """Las dos ramas más la cabeza de fusión."""

    def __init__(self, tipo: str, c_mec: int, *, bins_global: int = 2001,
                 bins_local: int = 201, oculta: int = 128,
                 dropout_cabeza: float = 0.0, dropout_mecanismo: float = 0.0,
                 **kw):
        super().__init__()
        self.tipo = tipo
        self.rama_global = Rama(bins_global, tipo, c_mec,
                                dropout=dropout_mecanismo, **kw)
        self.rama_local = Rama(bins_local, tipo, c_mec,
                               dropout=dropout_mecanismo, **kw)

        entrada = self.rama_global.dims_salida + self.rama_local.dims_salida
        # Una capa oculta, no cero: como las ramas nunca se mezclan, la cabeza es
        # el único lugar donde las dos vistas pueden interactuar, y una cabeza
        # lineal solo suma evidencia (§5.10).
        self.cabeza = nn.Sequential(
            nn.Linear(entrada, oculta),
            nn.ReLU(),
            nn.Dropout(dropout_cabeza),
            nn.Linear(oculta, 1),
        )

    def forward(self, vista_global: torch.Tensor,
                vista_local: torch.Tensor) -> torch.Tensor:
        v = torch.cat([self.rama_global(vista_global),
                       self.rama_local(vista_local)], dim=1)
        return self.cabeza(v).squeeze(1)        # logit; la sigmoide va en la pérdida


# --------------------------------------------------------------------------
# conteo de parámetros, por partes
# --------------------------------------------------------------------------
def _n(modulo: nn.Module) -> int:
    return sum(p.numel() for p in modulo.parameters() if p.requires_grad)


def desglose(modelo: Clasificador) -> dict[str, int]:
    """Reparte los parámetros entre extracción, mecanismo+proyecciones y cabeza.

    `budget.py` iguala **la parte comparada**: mecanismo más proyecciones,
    sumando las dos ramas. La extracción y la cabeza son idénticas en las tres
    variantes y se suman por encima (CONTEXTO.md §5.7).
    """
    extraccion = sum(_n(r.extraccion) for r in (modelo.rama_global, modelo.rama_local))
    comparado = sum(_n(m) for r in (modelo.rama_global, modelo.rama_local)
                    for m in (r.proy_entrada, r.mecanismo, r.proy_salida))
    cabeza = _n(modelo.cabeza)
    return {
        "extraccion": extraccion,
        "comparado": comparado,
        "cabeza": cabeza,
        "total": extraccion + comparado + cabeza,
    }


def argumentos(config: dict) -> tuple[str, dict]:
    """Traduce la configuración a los argumentos de `Clasificador`, sin `c_mec`.

    Es el único lugar donde se hace esa traducción. `train.py` la usa dos veces
    —para despejar `C_mec` con `budget.py` y para construir el modelo— y así el
    presupuesto se resuelve sobre exactamente el modelo que se entrena. Los
    parámetros que un mecanismo no usa no se pasan.
    """
    datos = config.get("datos", {})
    ext = config.get("extraccion", {})
    mec = config["mecanismo"]
    cab = config.get("cabeza", {})
    tipo = mec["tipo"]
    kw = dict(
        bins_global=datos.get("bins_global", 2001),
        bins_local=datos.get("bins_local", 201),
        canales_ext=tuple(ext.get("canales", (32, 64))),
        kernel_ext=ext.get("kernel", 5),
        pool=ext.get("pool", 2),
        dropout_mecanismo=mec.get("dropout", 0.0),
        oculta=cab.get("oculta", 128),
        dropout_cabeza=cab.get("dropout", 0.0),
    )
    if tipo == "conv":
        kw["kernel_mec"] = mec.get("kernel", 3)
    else:
        kw["n_capas"] = mec.get("n_capas", 1)
    if tipo == "attention":
        kw["cabezales"] = mec.get("cabezales", 4)
    return tipo, kw


def construir(config: dict, c_mec: int | None = None) -> Clasificador:
    """Instancia el modelo desde un diccionario de configuración."""
    tipo, kw = argumentos(config)
    return Clasificador(tipo, config["mecanismo"]["c_mec"] if c_mec is None else c_mec,
                        **kw)
