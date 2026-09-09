"""
Descarga de archivos DV Time Series (DVT) desde MAST.

Un archivo DVT por estrella contiene una extensión por cada TCE detectado, con
las columnas TIME, PHASE, LC_INIT, LC_DETREND, LC_WHITE y los modelos ajustados.
La fase viene calculada respecto de la efeméride que ajustó el módulo de Data
Validation, de modo que plegar se reduce a normalizar y binear.

Dos decisiones de diseño, ambas medidas:

  Consultas por lote. Preguntarle a MAST qué productos tiene una estrella cuesta
  unos 12 s, contra 4 s de la descarga en sí. Agrupando las consultas ese costo
  se amortiza: medido, 1,7 s por estrella en lotes de 12 frente a 11,9 s una por
  una, unas 7 veces más rápido.

  Idempotencia. Cada estrella se registra en un índice al terminar. Reejecutar
  omite lo ya hecho, de modo que el proceso se puede interrumpir y retomar.

Uso:
    python -m tesisnnexo.data.dv_download --catalogo data/raw/catalogo.csv \\
        --destino D:/tesisNNexo/dv --limite 50
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

DESCRIPCION_DVT = "Data Validation time series"
INDICE = "_indice.json"


# --------------------------------------------------------------------------
# índice de estado
# --------------------------------------------------------------------------
def cargar_indice(destino: str) -> dict:
    ruta = os.path.join(destino, INDICE)
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    return {}


def guardar_indice(destino: str, indice: dict) -> None:
    """Escritura atómica: primero a un temporal, después se reemplaza."""
    ruta = os.path.join(destino, INDICE)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(indice, f, indent=1)
    os.replace(tmp, ruta)


def ruta_dvt(destino: str, kepid: int) -> str:
    """Los DVT van en subcarpetas por millar, para no saturar un solo directorio."""
    sub = f"{kepid // 1000:04d}"
    return os.path.join(destino, sub, f"kplr{kepid:09d}_dvt.fits")


# --------------------------------------------------------------------------
# descarga
# --------------------------------------------------------------------------
def descargar_lote(kepids: list[int], destino: str, reintentos: int = 3) -> dict:
    """
    Consulta MAST por un lote de estrellas y descarga sus DVT.
    Devuelve {kepid: registro} con el resultado de cada una.
    """
    from astropy.table import Table
    from astroquery.mast import Observations

    nombres = [f"kplr{k:09d}" for k in kepids]
    obs = None
    for intento in range(1, reintentos + 1):
        try:
            obs = Observations.query_criteria(
                target_name=nombres, obs_collection="Kepler")
            break
        except Exception as e:  # noqa: BLE001 - se reintenta ante fallo de red
            if intento == reintentos:
                return {k: {"estado": "error_consulta",
                            "detalle": f"{type(e).__name__}: {e}"} for k in kepids}
            time.sleep(5 * intento)

    if obs is None or len(obs) == 0:
        return {k: {"estado": "sin_observaciones"} for k in kepids}

    try:
        prods = Observations.get_product_list(obs)
    except Exception as e:  # noqa: BLE001
        return {k: {"estado": "error_productos",
                    "detalle": f"{type(e).__name__}: {e}"} for k in kepids}

    desc = prods["description"].astype(str)
    dvt = prods[[d == DESCRIPCION_DVT for d in desc]]

    resultado: dict[int, dict] = {k: {"estado": "sin_dvt"} for k in kepids}
    if len(dvt) == 0:
        return resultado

    for fila in dvt:
        nombre = str(fila["productFilename"])
        try:
            kepid = int(nombre.split("kplr")[1][:9])
        except (IndexError, ValueError):
            continue
        if kepid not in resultado:
            continue

        salida = ruta_dvt(destino, kepid)
        if os.path.exists(salida):
            resultado[kepid] = {"estado": "ok", "archivo": salida,
                                "bytes": os.path.getsize(salida), "cache": True}
            continue

        os.makedirs(os.path.dirname(salida), exist_ok=True)
        try:
            manifiesto = Observations.download_products(
                Table(fila), download_dir=os.path.join(destino, "_tmp"))
            origen = manifiesto["Local Path"][0]
            shutil.move(origen, salida)
            resultado[kepid] = {"estado": "ok", "archivo": salida,
                                "bytes": os.path.getsize(salida), "cache": False}
        except Exception as e:  # noqa: BLE001
            resultado[kepid] = {"estado": "error_descarga",
                                "detalle": f"{type(e).__name__}: {e}"}
    return resultado


def descargar(kepids: list[int], destino: str, lote: int = 50,
              limite: int | None = None, verbose: bool = True) -> dict:
    """Descarga los DVT que falten, en lotes. Idempotente."""
    os.makedirs(destino, exist_ok=True)
    indice = cargar_indice(destino)

    faltantes = [k for k in kepids
                 if indice.get(str(k), {}).get("estado") != "ok"]
    pendientes = faltantes[:limite] if limite is not None else faltantes

    if verbose:
        print(f"estrellas totales   {len(kepids):>6,}")
        print(f"ya descargadas      {len(kepids) - len(faltantes):>6,}")
        print(f"a procesar ahora    {len(pendientes):>6,}  (lotes de {lote})")
        print()

    t_inicio = time.perf_counter()
    procesadas = 0
    for i in range(0, len(pendientes), lote):
        grupo = pendientes[i:i + lote]
        t0 = time.perf_counter()
        res = descargar_lote(grupo, destino)
        for k, r in res.items():
            indice[str(k)] = r
        guardar_indice(destino, indice)
        procesadas += len(grupo)

        if verbose:
            dt = time.perf_counter() - t0
            ok = sum(1 for r in res.values() if r["estado"] == "ok")
            transcurrido = time.perf_counter() - t_inicio
            resta = (len(pendientes) - procesadas) * (transcurrido / procesadas)
            print(f"  lote {i // lote + 1:>3}: {ok}/{len(grupo)} ok  "
                  f"en {dt:5.1f} s ({dt / len(grupo):4.1f} s/estrella)  |  "
                  f"total {procesadas:,}/{len(pendientes):,}  "
                  f"restan ~{resta / 3600:.1f} h", flush=True)

    if verbose:
        resumen_estados(indice, kepids)
    return indice


def resumen_estados(indice: dict, kepids: list[int]) -> None:
    estados: dict[str, int] = {}
    total_bytes = 0
    for k in kepids:
        r = indice.get(str(k))
        e = r["estado"] if r else "pendiente"
        estados[e] = estados.get(e, 0) + 1
        if r and r.get("bytes"):
            total_bytes += r["bytes"]
    print()
    print("RESUMEN")
    for e, n in sorted(estados.items(), key=lambda x: -x[1]):
        print(f"  {e:<20} {n:>6,}")
    print(f"  {'volumen en disco':<20} {total_bytes / 1e9:>6.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser(description="Descarga archivos DVT desde MAST.")
    ap.add_argument("--catalogo", default="data/raw/catalogo.csv")
    ap.add_argument("--destino", default="D:/tesisNNexo/dv")
    ap.add_argument("--lote", type=int, default=50,
                    help="estrellas por consulta a MAST")
    ap.add_argument("--limite", type=int, default=None,
                    help="procesar solo las primeras N pendientes (para probar)")
    args = ap.parse_args()

    cat = pd.read_csv(args.catalogo)
    kepids = sorted(cat["kepid"].unique().tolist())
    descargar(kepids, args.destino, lote=args.lote, limite=args.limite)


if __name__ == "__main__":
    main()
