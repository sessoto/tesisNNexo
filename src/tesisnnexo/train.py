"""
Una corrida = una configuración + una semilla.

Es el único camino de entrenamiento: las tres variantes, la búsqueda de Optuna y
el experimento final pasan por `entrenar()`. Si alguna variante necesitara una
excepción acá, el control experimental se habría roto (CONTEXTO.md §7).

    config (base.yaml + <variante>.yaml)
      → budget.py despeja C_mec bajo el techo                    (§5.7)
      → partición fija, agrupada por kepid                        (§6.8)
      → entrenamiento con pos_weight del fold de entrenamiento    (§6.8)
      → AUC de validación cada época; prueba solo en corridas finales

Protocolo. Lo decidido está referenciado a CONTEXTO.md; lo marcado PROPUESTO en
base.yaml sigue pendiente de confirmar, y este archivo no fija ninguno de esos
valores: todos se leen de la configuración.

  - Pérdida: `BCEWithLogitsLoss` con `pos_weight` = negativos/positivos del fold
    de entrenamiento, recalculado siempre desde el fold real. Solo en la pérdida
    de entrenamiento: en evaluación va sin peso, o la métrica de validación se
    distorsiona y la selección de época elige mal (§6.8).
  - El conjunto de prueba no se toca durante la búsqueda. Solo lo evalúa una
    corrida final (`final=True`).
  - Reproducibilidad: en CPU, con la semilla fijada, el entrenamiento es bit a
    bit reproducible (§15). Se siembran random, numpy y torch; el orden de los
    lotes sale de un generador propio. La semilla se vuelve a fijar justo antes
    de construir el modelo, porque `budget.py` instancia modelos al despejar y
    consume el generador global: sin eso, la inicialización dependería de
    cuántos candidatos probó la búsqueda binaria.

Uso:
    python -m tesisnnexo.train --variante conv --semilla 0 --epocas 2 --limite 400
    python -m tesisnnexo.train --variante conv --semilla 0 --final --guardar --etiqueta base
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import re
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from . import budget
from .models.build import Clasificador, argumentos, desglose

RAIZ = Path(__file__).resolve().parents[2]
VARIANTES = ("conv", "attention", "recurrence")
NOMBRE = re.compile(r"KIC_(\d+)_(TCE_\d+)_(K\d+\.\d+)_label([01])\.csv$")
PARTICIONES = ("entrenamiento", "validacion", "prueba")


# --------------------------------------------------------------------------
# configuración
# --------------------------------------------------------------------------
def _fusionar(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _fusionar(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def cargar_config(variante: str) -> dict:
    """`base.yaml` fusionado con `<variante>.yaml`. La variante solo agrega o pisa."""
    if variante not in VARIANTES:
        raise ValueError(f"variante desconocida: {variante!r}; esperaba una de {VARIANTES}")
    d = RAIZ / "configs"
    with open(d / "base.yaml", encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    with open(d / f"{variante}.yaml", encoding="utf-8") as f:
        extra = yaml.safe_load(f) or {}
    return _fusionar(base, extra)


# --------------------------------------------------------------------------
# datos y partición
# --------------------------------------------------------------------------
_CACHE: dict = {}


def cargar_datos(directorio: str | Path) -> dict:
    """Lee las curvas plegadas de `fold.py`. Se cachea por proceso: una búsqueda
    de Optuna corre muchas pruebas en el mismo proceso y no tiene sentido releer."""
    directorio = Path(directorio)
    if not directorio.is_absolute():
        directorio = RAIZ / directorio
    if str(directorio) in _CACHE:
        return _CACHE[str(directorio)]

    archivos = sorted(directorio.glob("KIC_*_label*.csv"))
    if not archivos:
        raise FileNotFoundError(f"no hay curvas plegadas en {directorio}; correr fold.py")
    g, l, y, kepid, koi = [], [], [], [], []
    for a in archivos:
        m = NOMBRE.search(a.name)
        if m is None:
            raise ValueError(f"nombre de archivo inesperado: {a.name}")
        arr = np.loadtxt(a, delimiter=",", skiprows=1, dtype=np.float32)
        g.append(arr[:, 0])
        loc = arr[:, 1]
        l.append(loc[np.isfinite(loc)])        # la columna local viene rellena con NaN
        kepid.append(int(m.group(1)))
        koi.append(m.group(3))
        y.append(int(m.group(4)))

    datos = {
        "global": torch.from_numpy(np.stack(g)).unsqueeze(-1),     # (N, 2001, 1)
        "local": torch.from_numpy(np.stack(l)).unsqueeze(-1),      # (N, 201, 1)
        "y": torch.tensor(y, dtype=torch.float32),
        "kepid": np.array(kepid),
        "koi": np.array(koi),
    }
    _CACHE[str(directorio)] = datos
    return datos


def particion(datos: dict, config: dict) -> dict[str, np.ndarray]:
    """Índices de entrenamiento, validación y prueba. Fija para todo el experimento.

    La primera vez se calcula con `StratifiedGroupKFold` agrupando por kepid y
    se guarda en `data/raw/particion.csv`, que está versionado. Después se lee
    de ahí, para que la partición no dependa de la versión de scikit-learn ni
    del orden de los archivos. Si el conjunto de muestras cambió —otro fold.py,
    otro catálogo— falla en vez de regenerar en silencio.
    """
    cfg = config["particion"]
    ruta = RAIZ / cfg["archivo"]
    koi = datos["koi"]

    if ruta.exists():
        with open(ruta, encoding="utf-8") as f:
            asignado = {r["kepoi_name"]: r["particion"] for r in csv.DictReader(f)}
        if set(asignado) != set(koi):
            raise ValueError(
                f"{ruta.name} no coincide con las curvas plegadas actuales "
                f"({len(asignado)} contra {len(koi)} KOIs). Si el cambio es "
                "deliberado, borrarlo para regenerarlo; si no, algo cambió en fold.py.")
        parte = np.array([asignado[k] for k in koi])
    else:
        y = datos["y"].numpy().astype(int)
        sgkf = StratifiedGroupKFold(n_splits=cfg["n_splits"], shuffle=True,
                                    random_state=cfg["random_state"])
        folds = [prueba for _, prueba in sgkf.split(np.zeros(len(y)), y, datos["kepid"])]
        parte = np.full(len(y), "entrenamiento", dtype="<U13")
        parte[folds[0]] = "prueba"
        parte[folds[1]] = "validacion"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["kepoi_name", "kepid", "label", "particion"])
            for fila in zip(koi, datos["kepid"], y, parte):
                w.writerow(fila)

    idx = {n: np.flatnonzero(parte == n) for n in PARTICIONES}

    # La garantía que justifica agrupar (§6.8): ninguna estrella en dos particiones.
    estrellas = {n: set(datos["kepid"][i].tolist()) for n, i in idx.items()}
    for a, b in (("entrenamiento", "validacion"), ("entrenamiento", "prueba"),
                 ("validacion", "prueba")):
        comun = estrellas[a] & estrellas[b]
        if comun:
            raise AssertionError(f"fuga: {len(comun)} estrellas en {a} y en {b}")
    return idx


# --------------------------------------------------------------------------
# entrenamiento
# --------------------------------------------------------------------------
def fijar_semilla(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


@torch.no_grad()
def _logits(modelo: nn.Module, xg: torch.Tensor, xl: torch.Tensor,
            lote: int = 256) -> torch.Tensor:
    modelo.eval()
    return torch.cat([modelo(xg[i:i + lote], xl[i:i + lote])
                      for i in range(0, len(xg), lote)])


def metricas(y: np.ndarray, prob: np.ndarray, umbral: float) -> dict:
    """AUC-ROC, precisión, recall y F1: las cuatro que fija el objetivo 5."""
    pred = (prob >= umbral).astype(int)
    return {
        "auc": float(roc_auc_score(y, prob)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "exactitud": float((pred == y).mean()),
    }


def entrenar(config: dict, semilla: int, *, final: bool = False,
             directorio: Path | None = None, etiqueta: str = "",
             trial=None, limite: int | None = None, epocas: int | None = None,
             verbose: bool = True) -> dict:
    """Entrena una configuración con una semilla y devuelve sus métricas.

    final       evalúa también sobre el conjunto de prueba. La búsqueda nunca lo hace.
    directorio  si se da, escribe config.yaml, metrics.json y los pesos, y agrega
                una línea a runs/index.csv. Solo para el experimento final:
                sweeps/ es exploración y runs/ es el experimento (§7).
    trial       prueba de Optuna: reporta el AUC de validación cada época y
                permite al podador cortarla.
    limite      submuestra el entrenamiento, solo para pruebas de humo.
    """
    t0 = time.perf_counter()
    ent = config["entrenamiento"]

    # 1. Presupuesto: C_mec se despeja sobre exactamente el modelo que se entrena.
    tipo, kw = argumentos(config)
    presupuesto = budget.despejar(tipo, config["presupuesto"]["techo"], **kw)
    budget.verificar(presupuesto)
    config = copy.deepcopy(config)
    config["mecanismo"]["c_mec"] = presupuesto.c_mec

    # 2. Datos y partición.
    datos = cargar_datos(config["datos"]["directorio"])
    idx = particion(datos, config)
    tr, va, te = idx["entrenamiento"], idx["validacion"], idx["prueba"]
    if limite:
        rng = np.random.default_rng(semilla)
        tr = np.sort(rng.choice(tr, min(limite, len(tr)), replace=False))
        va = np.sort(rng.choice(va, min(max(limite // 4, 50), len(va)), replace=False))
        te = np.sort(rng.choice(te, min(max(limite // 4, 50), len(te)), replace=False))
    tr, va, te = (torch.from_numpy(a) for a in (tr, va, te))
    xg, xl, y = datos["global"], datos["local"], datos["y"]

    y_tr = y[tr]
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    # 3. Modelo. La semilla se refija acá: budget.py consumió el generador global.
    fijar_semilla(semilla)
    modelo = Clasificador(tipo, presupuesto.c_mec, **kw)

    perdida_ent = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    perdida_eval = nn.BCEWithLogitsLoss()
    if ent.get("optimizador", "adam") != "adam":
        raise ValueError(f"optimizador no implementado: {ent['optimizador']}")
    opt = torch.optim.Adam(modelo.parameters(), lr=ent["lr"],
                           weight_decay=ent.get("weight_decay", 0.0))
    sch = None
    cfg_sch = ent.get("scheduler")
    if cfg_sch and cfg_sch.get("tipo") == "plateau":
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", patience=cfg_sch["paciencia"], factor=cfg_sch["factor"])

    n_epocas = epocas or (ent["epocas_final"] if final else ent["epocas_busqueda"])
    bs = ent["batch_size"]
    gen = torch.Generator().manual_seed(semilla)
    historia, mejor, sin_mejora = [], {"auc_val": -1.0, "epoca": -1, "estado": None}, 0

    # 4. Épocas.
    for epoca in range(n_epocas):
        te0 = time.perf_counter()
        modelo.train()
        orden = tr[torch.randperm(len(tr), generator=gen)]
        suma, n = 0.0, 0
        for i in range(0, len(orden), bs):
            b = orden[i:i + bs]
            if len(b) < 2:                  # BatchNorm no admite lotes de una muestra
                continue
            perdida = perdida_ent(modelo(xg[b], xl[b]), y[b])
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            if ent.get("clip_grad"):
                nn.utils.clip_grad_norm_(modelo.parameters(), ent["clip_grad"])
            opt.step()
            suma += perdida.item() * len(b)
            n += len(b)

        lg_va = _logits(modelo, xg[va], xl[va])
        auc_va = float(roc_auc_score(y[va].numpy(), torch.sigmoid(lg_va).numpy()))
        historia.append({"epoca": epoca + 1, "perdida_ent": suma / n,
                         "perdida_val": float(perdida_eval(lg_va, y[va])),
                         "auc_val": auc_va, "lr": opt.param_groups[0]["lr"],
                         "segundos": time.perf_counter() - te0})
        if verbose:
            h = historia[-1]
            print(f"  época {epoca + 1:>3}/{n_epocas}  pérdida {h['perdida_ent']:.4f}  "
                  f"val {h['perdida_val']:.4f}  AUC val {auc_va:.4f}  "
                  f"lr {h['lr']:.1e}  ({h['segundos']:.0f} s)", flush=True)

        if sch is not None:
            sch.step(auc_va)
        if auc_va > mejor["auc_val"]:
            mejor = {"auc_val": auc_va, "epoca": epoca + 1,
                     "estado": copy.deepcopy(modelo.state_dict())}
            sin_mejora = 0
        else:
            sin_mejora += 1

        if trial is not None:
            trial.report(auc_va, epoca)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if ent.get("paciencia") and sin_mejora >= ent["paciencia"]:
            break

    # 5. Selección y evaluación.
    if ent.get("seleccion", "mejor_auc_val") == "mejor_auc_val" and mejor["estado"]:
        modelo.load_state_dict(mejor["estado"])
    umbral = ent.get("umbral", 0.5)
    res = {
        "variante": tipo,
        "semilla": semilla,
        "c_mec": presupuesto.c_mec,
        "parametros": desglose(modelo),
        "pos_weight": pos_weight,
        "n": {"entrenamiento": len(tr), "validacion": len(va), "prueba": len(te)},
        "epoca_mejor": mejor["epoca"],
        "epocas_corridas": len(historia),
        "validacion": metricas(y[va].numpy(),
                               torch.sigmoid(_logits(modelo, xg[va], xl[va])).numpy(),
                               umbral),
        "historia": historia,
    }
    if final:
        res["prueba"] = metricas(y[te].numpy(),
                                 torch.sigmoid(_logits(modelo, xg[te], xl[te])).numpy(),
                                 umbral)
    res["minutos"] = (time.perf_counter() - t0) / 60

    if directorio is not None:
        _guardar(Path(directorio), config, res, modelo, etiqueta, final)
    return res


def _guardar(directorio: Path, config: dict, res: dict, modelo: nn.Module,
             etiqueta: str, final: bool) -> None:
    """Escribe la corrida y agrega su línea a runs/index.csv. Nada se sobrescribe."""
    if (directorio / "metrics.json").exists():
        raise FileExistsError(f"{directorio} ya tiene una corrida; usar otra etiqueta")
    directorio.mkdir(parents=True, exist_ok=True)
    (directorio / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (directorio / "metrics.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(modelo.state_dict(), directorio / "modelo.pth")

    fuente = "prueba" if final else "validacion"
    m = res[fuente]
    fila = [date.today().isoformat(), res["variante"], etiqueta, res["semilla"],
            res["parametros"]["total"], f"{m['auc']:.4f}", f"{m['precision']:.4f}",
            f"{m['recall']:.4f}", f"{m['f1']:.4f}", res["epocas_corridas"],
            f"{res['minutos']:.1f}",
            f"c_mec={res['c_mec']}; epoca_mejor={res['epoca_mejor']}; metricas={fuente}"]
    with open(RAIZ / "runs" / "index.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fila)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Entrena una configuración con una semilla.")
    ap.add_argument("--variante", required=True, choices=VARIANTES)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--limite", type=int, default=None,
                    help="submuestra el entrenamiento; solo para pruebas de humo")
    ap.add_argument("--final", action="store_true", help="evalúa también en prueba")
    ap.add_argument("--guardar", action="store_true",
                    help="escribe en runs/ — solo para el experimento final")
    ap.add_argument("--etiqueta", default="manual")
    args = ap.parse_args()

    config = cargar_config(args.variante)
    directorio = None
    if args.guardar:
        directorio = (RAIZ / "runs" / args.variante /
                      f"{date.today().isoformat()}_{args.etiqueta}" / f"seed{args.semilla}")
    res = entrenar(config, args.semilla, final=args.final, directorio=directorio,
                   etiqueta=args.etiqueta, limite=args.limite, epocas=args.epocas)

    print(f"\n{res['variante']}  semilla {res['semilla']}  C_mec {res['c_mec']}  "
          f"parámetros {res['parametros']['total']:,}")
    print(f"  mejor época {res['epoca_mejor']} de {res['epocas_corridas']}  "
          f"({res['minutos']:.1f} min)  pos_weight {res['pos_weight']:.3f}")
    for fuente in ("validacion", "prueba"):
        if fuente in res:
            m = res[fuente]
            print(f"  {fuente:<11} AUC {m['auc']:.4f}  precisión {m['precision']:.4f}  "
                  f"recall {m['recall']:.4f}  F1 {m['f1']:.4f}")
    if directorio:
        print(f"  guardado en {directorio.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
