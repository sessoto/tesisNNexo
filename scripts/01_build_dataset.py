"""
Orquestador de la etapa de datos: construye el catálogo y descarga los DVT.

Mantiene el equipo despierto mientras corre (la descarga completa lleva varias
horas) y restaura el comportamiento normal al terminar, incluso si falla.

Uso:
    python scripts/01_build_dataset.py --destino D:/tesisNNexo/dv
    python scripts/01_build_dataset.py --limite 2700        # media tanda
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import pandas as pd  # noqa: E402

from tesisnnexo.data import dv_download, koi_tce  # noqa: E402

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class MantenerDespierto:
    """Impide que Windows suspenda el equipo mientras dura el bloque."""

    def __enter__(self):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            print("suspension inhibida mientras dure el proceso")
        return self

    def __exit__(self, *exc):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            print("suspension restaurada")
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Construye el catalogo y descarga los DVT.")
    ap.add_argument("--catalogo", default="data/raw/catalogo.csv")
    ap.add_argument("--destino", default="D:/tesisNNexo/dv")
    ap.add_argument("--lote", type=int, default=50)
    ap.add_argument("--limite", type=int, default=None,
                    help="descargar solo las primeras N estrellas pendientes")
    ap.add_argument("--rehacer-catalogo", action="store_true")
    args = ap.parse_args()

    # ---- catalogo ----
    if os.path.exists(args.catalogo) and not args.rehacer_catalogo:
        cat = pd.read_csv(args.catalogo)
        print(f"catalogo existente: {args.catalogo}  ({len(cat):,} KOIs)")
    else:
        cat = koi_tce.construir()
        os.makedirs(os.path.dirname(os.path.abspath(args.catalogo)), exist_ok=True)
        cat.to_csv(args.catalogo, index=False)
        print(f"catalogo escrito: {args.catalogo}")

    kepids = koi_tce.estrellas_a_descargar(cat)
    print()

    # ---- descarga ----
    t0 = time.perf_counter()
    with MantenerDespierto():
        dv_download.descargar(kepids, args.destino,
                              lote=args.lote, limite=args.limite)
    print()
    print(f"tiempo total: {(time.perf_counter() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
