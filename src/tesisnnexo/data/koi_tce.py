"""
Construcción del catálogo: KOIs del NASA Exoplanet Archive vinculados con su
señal correspondiente en los archivos DV Time Series.

Criterios de selección (fijados en la propuesta de tesis):

  Positivos  KOIs con disposición CONFIRMED.
  Negativos  KOIs con disposición FALSE POSITIVE cuya causa sea discriminable
             desde la curva de luz, es decir con bandera koi_fpflag_nt (no
             parece tránsito) o koi_fpflag_ss (eclipse estelar).

             Se excluyen los que solo tienen koi_fpflag_co (desplazamiento del
             centroide) o koi_fpflag_ec (contaminación por efeméride): son
             tránsitos reales de estrellas vecinas, indistinguibles de un
             planeta en el flujo plegado. Discriminarlos exige centroides o
             imágenes diferencia, que este trabajo no utiliza.

El vínculo entre un KOI y su señal es koi_tce_plnt_num, que indica la extensión
TCE_<n> del archivo DVT de esa estrella. Los KOIs sin ese valor no son
cruzables y quedan fuera.

Uso:
    python -m tesisnnexo.data.koi_tce --out data/raw/catalogo.csv
"""
from __future__ import annotations

import argparse
import os
from io import StringIO

import pandas as pd
import requests

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

COLUMNAS = [
    "kepid", "kepoi_name", "kepler_name", "koi_disposition", "koi_score",
    "koi_tce_plnt_num", "koi_tce_delivname",
    "koi_period", "koi_time0bk", "koi_duration", "koi_depth",
    "koi_prad", "koi_model_snr", "koi_steff", "koi_slogg", "koi_srad",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
]

BANDERAS = ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]


def consultar_nea(timeout: int = 300) -> pd.DataFrame:
    """Descarga la tabla cumulative, restringida a las columnas usadas."""
    sql = (
        f"SELECT {', '.join(COLUMNAS)} FROM cumulative "
        "WHERE koi_disposition IN ('CONFIRMED', 'FALSE POSITIVE')"
    )
    r = requests.get(TAP, params={"query": sql, "format": "csv"}, timeout=timeout)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    for c in BANDERAS:
        df[c] = df[c].fillna(0).astype(int)
    return df


def discriminable(df: pd.DataFrame) -> pd.Series:
    """True si la causa del falso positivo es visible en la curva de luz."""
    return (df["koi_fpflag_nt"] > 0) | (df["koi_fpflag_ss"] > 0)


def causa_fp(fila: pd.Series) -> str:
    """Etiqueta legible del motivo del falso positivo, para el análisis de errores."""
    causas = []
    if fila["koi_fpflag_nt"]:
        causas.append("ruido")
    if fila["koi_fpflag_ss"]:
        causas.append("binaria")
    if fila["koi_fpflag_co"]:
        causas.append("centroide")
    if fila["koi_fpflag_ec"]:
        causas.append("efemeride")
    return "+".join(causas) if causas else "sin_bandera"


def construir(verbose: bool = True) -> pd.DataFrame:
    """Devuelve el catálogo final, una fila por KOI seleccionado."""
    nea = consultar_nea()
    if verbose:
        print(f"NEA: {len(nea):,} KOIs (CONFIRMED + FALSE POSITIVE)")

    pos = nea[nea["koi_disposition"] == "CONFIRMED"].copy()
    fp = nea[nea["koi_disposition"] == "FALSE POSITIVE"].copy()
    neg = fp[discriminable(fp)].copy()

    if verbose:
        print(f"  positivos                        {len(pos):>6,}")
        print(f"  negativos discriminables         {len(neg):>6,}")
        print(f"  FP excluidos (centroide/efem.)   {len(fp) - len(neg):>6,}")

    cat = pd.concat([pos, neg], ignore_index=True)
    cat["label"] = (cat["koi_disposition"] == "CONFIRMED").astype(int)
    cat["causa_fp"] = cat.apply(
        lambda f: "" if f["label"] == 1 else causa_fp(f), axis=1
    )

    sin_tce = cat["koi_tce_plnt_num"].isna()
    if verbose and sin_tce.any():
        p = int((sin_tce & (cat["label"] == 1)).sum())
        n = int((sin_tce & (cat["label"] == 0)).sum())
        print(f"  descartados por falta de TCE     {int(sin_tce.sum()):>6,} "
              f"({p} positivos, {n} negativos)")
    cat = cat[~sin_tce].copy()
    cat["koi_tce_plnt_num"] = cat["koi_tce_plnt_num"].astype(int)

    cat["tce_ext"] = "TCE_" + cat["koi_tce_plnt_num"].astype(str)
    cat["dvt_target"] = cat["kepid"].map(lambda k: f"kplr{k:09d}")
    cat = cat.sort_values(["kepid", "koi_tce_plnt_num"]).reset_index(drop=True)

    if verbose:
        npos, nneg = int(cat.label.sum()), int((1 - cat.label).sum())
        print()
        print(f"CATALOGO FINAL: {len(cat):,} KOIs sobre "
              f"{cat['kepid'].nunique():,} estrellas")
        print(f"  positivos {npos:>6,}")
        print(f"  negativos {nneg:>6,}   razon neg:pos = {nneg / npos:.2f}")
        print()
        print("  composicion de los negativos:")
        for causa, n in cat[cat.label == 0]["causa_fp"].value_counts().items():
            print(f"    {causa:<24} {n:>5,}")
    return cat


def estrellas_a_descargar(cat: pd.DataFrame) -> list[int]:
    """KIC IDs únicos que hay que bajar de MAST."""
    return sorted(cat["kepid"].unique().tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description="Construye el catalogo KOI-TCE.")
    ap.add_argument("--out", default="data/raw/catalogo.csv",
                    help="ruta del CSV de salida")
    ap.add_argument("--force", action="store_true",
                    help="reconsultar aunque el archivo ya exista")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        cat = pd.read_csv(args.out)
        print(f"El catalogo ya existe: {args.out} ({len(cat):,} KOIs)")
        print("Use --force para reconstruirlo.")
        return

    cat = construir()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cat.to_csv(args.out, index=False)
    print()
    print(f"Escrito: {args.out}")


if __name__ == "__main__":
    main()
