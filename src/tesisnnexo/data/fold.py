"""
Plegado y bineado de los productos DV a las dos vistas de longitud fija.

El archivo DVT ya trae la fase calculada por el pipeline oficial (columna
`PHASE`), de modo que acá no se calcula ninguna efeméride. Lo que falta —y es lo
que hace este módulo— es convertir la nube de pares (fase, flujo) en dos vectores
de longitud fija que una red pueda ingerir.

Criterios, todos del linaje AstroNet (ver CONTEXTO.md §6.6):

  Vista global  2001 bins sobre la órbita completa.
                Paso Δ = ancho δ = período / 2001. Bins contiguos.

  Vista local    201 bins sobre ±k·duración, con k = 4.
                Paso Δ = 2·k·duración / 201 ≈ 0,0398·d
                Ancho δ = 0,16·duración
                δ/Δ ≈ 4: los bins SE SOLAPAN. Es una mediana móvil.

  Valor de cada bin  la mediana de los puntos que caen dentro de su ventana.
  Bins vacíos        interpolación lineal contra los vecinos.
  Normalización      v' = v − mediana(v);  v'' = v' / |mín(v')|
                     cada vista por separado.

DOS CONVENCIONES DEL FORMATO, verificadas contra archivos reales:

  `PHASE` está en DÍAS pero su rango es [−P/4, +3P/4), no [−P/2, +P/2).
  Hay que envolverla antes de binear o un cuarto de la órbita queda vacío y
  otro cuarto se descarta, sin ningún error visible.

  `TDUR` en la cabecera está en HORAS ('transit duration [hr]'), mientras que
  `PHASE` está en días. Hay que dividir por 24.

Uso:
    python -m tesisnnexo.data.fold --catalogo data/raw/catalogo.csv \\
                                   --dv D:/tesisNNexo/dv --out data/folded
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from astropy.io import fits

BINS_GLOBAL = 2001
BINS_LOCAL = 201
K = 4.0                 # duraciones de tránsito a cada lado, en la vista local
ANCHO_LOCAL = 0.16      # ancho de bin local, en unidades de duración
COLUMNA_FLUJO = "LC_DETREND"


# --------------------------------------------------------------------------
# geometría del plegado
# --------------------------------------------------------------------------
def envolver_fase(fase: np.ndarray, periodo: float) -> np.ndarray:
    """Lleva la fase al rango [−P/2, +P/2), con el tránsito en 0.

    Los DVT entregan `PHASE` en [−P/4, +3P/4). La fase es periódica, así que
    envolverla no pierde ni inventa nada: solo recentra el rango.
    """
    return (fase + periodo / 2.0) % periodo - periodo / 2.0


def binear(fase: np.ndarray, flujo: np.ndarray, centros: np.ndarray,
           ancho: float) -> np.ndarray:
    """Mediana del flujo dentro de una ventana de `ancho` alrededor de cada centro.

    Si `ancho` es igual al paso entre centros, los bins son contiguos. Si es
    mayor, se solapan y el resultado es una mediana móvil.

    Los bins sin ningún punto quedan NaN; `rellenar` los resuelve después.
    """
    orden = np.argsort(fase)
    f, y = fase[orden], flujo[orden]

    izq = np.searchsorted(f, centros - ancho / 2.0, side="left")
    der = np.searchsorted(f, centros + ancho / 2.0, side="right")

    salida = np.full(len(centros), np.nan)
    for i, (a, b) in enumerate(zip(izq, der)):
        if b > a:
            salida[i] = np.median(y[a:b])
    return salida


def rellenar(v: np.ndarray, flujo: np.ndarray) -> np.ndarray:
    """Rellena los bins vacíos con la mediana global de la curva.

    Es lo que hace AstroNet (`generate_view`: "Empty bins fall back to the
    global median"). No se interpola: con huecos de cientos de bins —que en
    períodos cortos ocurren por aliasing entre el período y la cadencia de
    29,4 min— interpolar inventaría una tendencia que nadie observó, mientras
    que la mediana dice "acá no hay medición, asumimos línea de base".
    """
    v = v.copy()
    vacio = ~np.isfinite(v)
    if vacio.all():
        raise ValueError("la vista quedó enteramente vacía")
    if vacio.any():
        v[vacio] = np.median(flujo)
    return v


def normalizar(v: np.ndarray) -> np.ndarray:
    """Criterio AstroNet: mediana a 0, punto más profundo a −1 exactamente."""
    v = v - np.median(v)
    m = np.abs(np.min(v))
    if m == 0 or not np.isfinite(m):
        return v
    return v / m


# --------------------------------------------------------------------------
# las dos vistas
# --------------------------------------------------------------------------
def generar_vista(fase: np.ndarray, flujo: np.ndarray, n_bins: int,
                  ancho: float, t_min: float, t_max: float) -> np.ndarray:
    """Binea, rellena vacíos y normaliza. Espeja a `generate_view` de AstroNet."""
    paso = (t_max - t_min) / n_bins
    centros = t_min + (np.arange(n_bins) + 0.5) * paso
    return normalizar(rellenar(binear(fase, flujo, centros, ancho), flujo))


def vista_global(fase: np.ndarray, flujo: np.ndarray,
                 periodo: float) -> np.ndarray:
    """2001 bins contiguos sobre la órbita completa: ancho = paso = P/2001."""
    return generar_vista(fase, flujo, BINS_GLOBAL, periodo / BINS_GLOBAL,
                         -periodo / 2.0, periodo / 2.0)


def vista_local(fase: np.ndarray, flujo: np.ndarray, duracion: float,
                periodo: float, recortar: bool = True) -> tuple[np.ndarray, bool]:
    """201 bins solapados sobre ±k·duración, recortados a la órbita disponible.

    AstroNet acota la ventana con max/min contra ±P/2, porque la curva plegada
    solo tiene una órbita de fase. Cuando 8·d ≥ P la ventana pedida no entra, y
    el recorte hace que la vista local cubra toda la órbita: para esas muestras
    pierde su carácter de zoom y se vuelve redundante con la global.

    Devuelve (vista, envolvente) para poder contarlas y auditarlas después.
    """
    medio = K * duracion
    envolvente = medio >= periodo / 2.0
    if envolvente and recortar:
        medio = periodo / 2.0
    return (generar_vista(fase, flujo, BINS_LOCAL, ANCHO_LOCAL * duracion,
                          -medio, medio),
            envolvente)


# --------------------------------------------------------------------------
# lectura del DVT
# --------------------------------------------------------------------------
def ruta_dvt(dv: str, kepid: int) -> str:
    return os.path.join(dv, f"{kepid // 1000:04d}", f"kplr{kepid:09d}_dvt.fits")


def leer_tce(dv: str, kepid: int, tce: str) -> dict:
    """Extrae fase envuelta, flujo y parámetros de una extensión TCE_<n>."""
    with fits.open(ruta_dvt(dv, kepid), memmap=False) as hdul:
        if tce not in [h.name for h in hdul]:
            raise KeyError(f"{tce} no existe en el DVT de KIC {kepid}")
        ext = hdul[tce]
        periodo = float(ext.header["TPERIOD"])          # días
        duracion = float(ext.header["TDUR"]) / 24.0     # cabecera en HORAS
        fase = np.asarray(ext.data["PHASE"], dtype=float)
        flujo = np.asarray(ext.data[COLUMNA_FLUJO], dtype=float)

    bueno = np.isfinite(fase) & np.isfinite(flujo)
    return {
        "fase": envolver_fase(fase[bueno], periodo),
        "flujo": flujo[bueno],
        "periodo": periodo,
        "duracion": duracion,
        "n_puntos": int(bueno.sum()),
    }


def plegar(dv: str, kepid: int, tce: str, recortar: bool = True) -> dict:
    d = leer_tce(dv, kepid, tce)
    g = vista_global(d["fase"], d["flujo"], d["periodo"])
    l, envolvente = vista_local(d["fase"], d["flujo"], d["duracion"],
                                d["periodo"], recortar=recortar)
    d.update({"global": g, "local": l, "envolvente": envolvente})
    return d


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    import csv

    ap = argparse.ArgumentParser(description="Pliega los DVT a 2001 + 201 bins.")
    ap.add_argument("--catalogo", default="data/raw/catalogo.csv")
    ap.add_argument("--dv", default="D:/tesisNNexo/dv")
    ap.add_argument("--out", default="data/folded")
    ap.add_argument("--limite", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.catalogo, encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    if args.limite:
        filas = filas[:args.limite]

    ok = fallo = envolventes = 0
    errores: dict[str, int] = {}
    t0 = time.perf_counter()

    for i, r in enumerate(filas, 1):
        kepid, tce, lab = int(r["kepid"]), r["tce_ext"], r["label"]
        # kepoi_name va en el nombre porque (kepid, tce_ext) NO es clave unica:
        # dos KOIs distintos pueden compartir koi_tce_plnt_num en la misma
        # estrella (p.ej. K01236.03 y K01236.04 en KIC 6677841, con periodos de
        # 54,4 y 98,4 d). Sin esto, el segundo sobrescribe al primero en
        # silencio. kepoi_name si es unica en las 6.280 filas del catalogo.
        destino = os.path.join(
            args.out, f"KIC_{kepid:09d}_{tce}_{r['kepoi_name']}_label{lab}.csv")
        if os.path.exists(destino):
            ok += 1
            continue
        try:
            d = plegar(args.dv, kepid, tce)
        except Exception as e:                                # noqa: BLE001
            fallo += 1
            k = type(e).__name__
            errores[k] = errores.get(k, 0) + 1
            continue

        envolventes += int(d["envolvente"])
        np.savetxt(destino,
                   np.column_stack([d["global"],
                                    np.pad(d["local"],
                                           (0, BINS_GLOBAL - BINS_LOCAL),
                                           constant_values=np.nan)]),
                   delimiter=",", header="global,local", comments="", fmt="%.6f")
        ok += 1

        if i % 250 == 0:
            dt = time.perf_counter() - t0
            print(f"  {i:>5}/{len(filas)}  ok={ok} fallo={fallo}  "
                  f"{dt/i:.3f} s/muestra  restan ~{(len(filas)-i)*dt/i/60:.1f} min",
                  flush=True)

    print(f"\nRESUMEN\n  plegadas   {ok}\n  fallidas   {fallo}\n"
          f"  ventana envolvente recortada  {envolventes}\n"
          f"  tiempo     {(time.perf_counter()-t0)/60:.1f} min")
    for k, n in sorted(errores.items(), key=lambda x: -x[1]):
        print(f"    {k}: {n}")


if __name__ == "__main__":
    sys.exit(main())
