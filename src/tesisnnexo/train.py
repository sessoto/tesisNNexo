"""
Una corrida = una configuración + una semilla + una ronda.

Es el único camino de entrenamiento: las tres variantes, la búsqueda de Optuna y
el experimento final pasan por `entrenar()`. Si alguna variante necesitara una
excepción acá, el control experimental se habría roto (CONTEXTO.md §7).

    config (base.yaml + <variante>.yaml)
      → budget.py despeja C_mec bajo el techo                    (§5.7)
      → reparto de la ronda sobre diez folds fijos por kepid      (§5.15, §6.8)
      → entrenamiento con pos_weight del fold de entrenamiento    (§6.8)
      → F1 de validación cada época; prueba solo en corridas finales

Protocolo. Referenciado a CONTEXTO.md §5.14 y §5.15; confirmado el 11 de
septiembre de 2026 y revisado el 14. Este archivo no fija ningún valor: todos se
leen de la configuración.

  - La métrica de validación (`entrenamiento.metrica`, F1 con umbral 0,5)
    gobierna cuatro cosas: la época que se conserva, el early stopping, el
    scheduler y, a través de `04_search.py`, el objetivo de Optuna.
  - Rondas: en la ronda r la prueba es el fold r-1, la validación los dos folds
    siguientes y el entrenamiento los siete restantes (70/20/10). La búsqueda
    usa siempre la ronda de `particion.ronda_busqueda`.
  - Optimizador: adam, adamw o sgd (con momentum y Nesterov fijos en la
    configuración). Lo elige Optuna.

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
    python -m tesisnnexo.train --variante conv --ronda 3 --semilla 0 --final --guardar --etiqueta base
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


def _calcular_folds(datos: dict, cfg: dict) -> np.ndarray:
    y = datos["y"].numpy().astype(int)
    sgkf = StratifiedGroupKFold(n_splits=cfg["n_splits"], shuffle=True,
                                random_state=cfg["random_state"])
    fold = np.full(len(y), -1, dtype=int)
    for i, (_, prueba) in enumerate(sgkf.split(np.zeros(len(y)), y, datos["kepid"])):
        fold[prueba] = i
    return fold


def _escribir_folds(ruta: Path, datos: dict, fold: np.ndarray) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    y = datos["y"].numpy().astype(int)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kepoi_name", "kepid", "label", "fold"])
        for fila in zip(datos["koi"], datos["kepid"], y, fold):
            w.writerow(fila)


def folds(datos: dict, config: dict) -> np.ndarray:
    """El fold (0..n_splits-1) de cada muestra. Fijo para todo el experimento.

    La primera vez se calcula con `StratifiedGroupKFold` agrupando por kepid y
    se guarda en `data/raw/particion.csv`, que está versionado. Después se lee
    de ahí, para que no dependa de la versión de scikit-learn ni del orden de los
    archivos. Si el conjunto de muestras cambió —otro fold.py, otro catálogo—
    falla en vez de regenerar en silencio.

    Migración: hasta el 14 de septiembre de 2026 el archivo guardaba solo la
    partición única 80/10/10 (fold 0 prueba, fold 1 validación). Si lo encuentra
    en ese formato, recalcula los folds, verifica que reproducen exactamente esa
    partición y lo reescribe con la columna `fold`.
    """
    cfg = config["particion"]
    ruta = RAIZ / cfg["archivo"]
    koi = datos["koi"]
    if not ruta.exists():
        fold = _calcular_folds(datos, cfg)
        _escribir_folds(ruta, datos, fold)
        return fold

    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    guardado = {r["kepoi_name"]: r for r in filas}
    if set(guardado) != set(koi):
        raise ValueError(
            f"{ruta.name} no coincide con las curvas plegadas actuales "
            f"({len(guardado)} contra {len(koi)} KOIs). Si el cambio es "
            "deliberado, borrarlo para regenerarlo; si no, algo cambió en fold.py.")
    if "fold" in filas[0]:
        return np.array([int(guardado[k]["fold"]) for k in koi])

    antigua = np.array([guardado[k]["particion"] for k in koi])
    fold = _calcular_folds(datos, cfg)
    if not (np.array_equal(fold == 0, antigua == "prueba")
            and np.array_equal(fold == 1, antigua == "validacion")):
        raise ValueError(f"los folds recalculados no reproducen la partición guardada en "
                         f"{ruta.name}; no se migra")
    _escribir_folds(ruta, datos, fold)
    return fold


def reparto(ronda: int, config: dict) -> dict[str, list[int]]:
    """Qué folds cumplen cada papel en la ronda (1..rondas), contando en círculo."""
    cfg = config["particion"]
    n, n_te, n_va = cfg["n_splits"], cfg["folds_prueba"], cfg["folds_validacion"]
    if not 1 <= ronda <= cfg["rondas"]:
        raise ValueError(f"ronda {ronda} fuera de 1..{cfg['rondas']}")
    inicio = (ronda - 1) * n_te
    orden = [(inicio + k) % n for k in range(n)]
    return {"prueba": orden[:n_te], "validacion": orden[n_te:n_te + n_va],
            "entrenamiento": orden[n_te + n_va:]}


def particion(datos: dict, config: dict, ronda: int) -> dict[str, np.ndarray]:
    """Índices de entrenamiento, validación y prueba de la ronda."""
    fold = folds(datos, config)
    papeles = reparto(ronda, config)
    idx = {n: np.flatnonzero(np.isin(fold, papeles[n])) for n in PARTICIONES}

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


OPTIMIZADORES = ("adam", "adamw", "sgd")


def _optimizador(parametros, ent: dict) -> torch.optim.Optimizer:
    """Adam y SGD aplican el weight decay como L2 sobre el gradiente; AdamW lo
    aplica desacoplado, directo sobre los pesos (§5.15)."""
    tipo, lr, wd = ent.get("optimizador", "adam"), ent["lr"], ent.get("weight_decay", 0.0)
    if tipo == "adam":
        return torch.optim.Adam(parametros, lr=lr, weight_decay=wd)
    if tipo == "adamw":
        return torch.optim.AdamW(parametros, lr=lr, weight_decay=wd)
    if tipo == "sgd":
        return torch.optim.SGD(parametros, lr=lr, weight_decay=wd,
                               momentum=ent["sgd"]["momentum"],
                               nesterov=ent["sgd"]["nesterov"])
    raise ValueError(f"optimizador desconocido: {tipo!r}; esperaba uno de {OPTIMIZADORES}")


def entrenar(config: dict, semilla: int, *, ronda: int | None = None, final: bool = False,
             directorio: Path | None = None, etiqueta: str = "",
             trial=None, limite: int | None = None, epocas: int | None = None,
             verbose: bool = True) -> dict:
    """Entrena una configuración con una semilla en una ronda y devuelve sus métricas.

    ronda       reparto de los folds (1..10). Por defecto, el de la búsqueda.
    final       evalúa también sobre el conjunto de prueba. La búsqueda nunca lo hace.
    directorio  si se da, escribe config.yaml, metrics.json y los pesos, y agrega
                una línea a runs/index.csv. Solo para el experimento final:
                sweeps/ es exploración y runs/ es el experimento (§7).
    trial       ensayo de Optuna: le reporta la métrica de validación cada época
                y permite al podador cortarlo.
    limite      submuestra el entrenamiento, solo para pruebas de humo.
    """
    t0 = time.perf_counter()
    ent = config["entrenamiento"]
    metrica = ent.get("metrica", "f1")
    if metrica not in ("f1", "auc"):
        raise ValueError(f"métrica desconocida: {metrica!r}; esperaba f1 o auc")
    umbral = ent.get("umbral", 0.5)
    ronda = ronda or config["particion"]["ronda_busqueda"]

    # 1. Presupuesto: C_mec se despeja sobre exactamente el modelo que se entrena.
    tipo, kw = argumentos(config)
    presupuesto = budget.despejar(tipo, config["presupuesto"]["techo"], **kw)
    budget.verificar(presupuesto)
    config = copy.deepcopy(config)
    config["mecanismo"]["c_mec"] = presupuesto.c_mec

    # 2. Datos y partición.
    datos = cargar_datos(config["datos"]["directorio"])
    idx = particion(datos, config, ronda)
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
    opt = _optimizador(modelo.parameters(), ent)
    sch = None
    cfg_sch = ent.get("scheduler")
    if cfg_sch and cfg_sch.get("tipo") == "plateau":
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", patience=cfg_sch["paciencia"], factor=cfg_sch["factor"])

    n_epocas = epocas or (ent["epocas_final"] if final else ent["epocas_busqueda"])
    bs = ent["batch_size"]
    gen = torch.Generator().manual_seed(semilla)
    historia, mejor, sin_mejora = [], {"valor": -1.0, "epoca": -1, "estado": None}, 0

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
        m_va = metricas(y[va].numpy(), torch.sigmoid(lg_va).numpy(), umbral)
        valor = m_va[metrica]
        historia.append({"epoca": epoca + 1, "perdida_ent": suma / n,
                         "perdida_val": float(perdida_eval(lg_va, y[va])),
                         "f1_val": m_va["f1"], "auc_val": m_va["auc"],
                         "lr": opt.param_groups[0]["lr"],
                         "segundos": time.perf_counter() - te0})
        if verbose:
            h = historia[-1]
            print(f"  época {epoca + 1:>3}/{n_epocas}  pérdida {h['perdida_ent']:.4f}  "
                  f"val {h['perdida_val']:.4f}  F1 val {m_va['f1']:.4f}  "
                  f"AUC val {m_va['auc']:.4f}  lr {h['lr']:.1e}  ({h['segundos']:.0f} s)",
                  flush=True)

        if sch is not None:
            sch.step(valor)
        if valor > mejor["valor"]:
            mejor = {"valor": valor, "epoca": epoca + 1,
                     "estado": copy.deepcopy(modelo.state_dict())}
            sin_mejora = 0
        else:
            sin_mejora += 1

        if trial is not None:
            # La historia completa queda en el estudio época a época, también para
            # los ensayos que el podador corta y los que se interrumpen.
            trial.set_user_attr("historia", historia)
            trial.report(valor, epoca)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if ent.get("paciencia") and sin_mejora >= ent["paciencia"]:
            break

    # 5. Selección y evaluación.
    if ent.get("seleccion", "mejor_val") == "mejor_val" and mejor["estado"]:
        modelo.load_state_dict(mejor["estado"])
    res = {
        "variante": tipo,
        "semilla": semilla,
        "ronda": ronda,
        "folds": reparto(ronda, config),
        "metrica": metrica,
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
    fila = [date.today().isoformat(), res["variante"], etiqueta, res["ronda"],
            res["semilla"], res["parametros"]["total"], f"{m['f1']:.4f}",
            f"{m['precision']:.4f}", f"{m['recall']:.4f}", f"{m['auc']:.4f}",
            res["epocas_corridas"], f"{res['minutos']:.1f}",
            f"c_mec={res['c_mec']}; epoca_mejor={res['epoca_mejor']}; "
            f"optimizador={config['entrenamiento'].get('optimizador', 'adam')}; metricas={fuente}"]
    with open(RAIZ / "runs" / "index.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fila)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Entrena una configuración con una semilla.")
    ap.add_argument("--variante", required=True, choices=VARIANTES)
    ap.add_argument("--ronda", type=int, default=None,
                    help="reparto de los folds, 1..10; por defecto el de la búsqueda")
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
    ronda = args.ronda or config["particion"]["ronda_busqueda"]
    directorio = None
    if args.guardar:
        directorio = (RAIZ / "runs" / args.variante /
                      f"{date.today().isoformat()}_{args.etiqueta}" /
                      f"ronda{ronda:02d}" / f"seed{args.semilla}")
    res = entrenar(config, args.semilla, ronda=ronda, final=args.final,
                   directorio=directorio, etiqueta=args.etiqueta, limite=args.limite,
                   epocas=args.epocas)

    print(f"\n{res['variante']}  ronda {res['ronda']}  semilla {res['semilla']}  "
          f"C_mec {res['c_mec']}  parámetros {res['parametros']['total']:,}")
    print(f"  mejor época {res['epoca_mejor']} de {res['epocas_corridas']}  "
          f"({res['minutos']:.1f} min)  pos_weight {res['pos_weight']:.3f}")
    for fuente in ("validacion", "prueba"):
        if fuente in res:
            m = res[fuente]
            print(f"  {fuente:<11} F1 {m['f1']:.4f}  precisión {m['precision']:.4f}  "
                  f"recall {m['recall']:.4f}  AUC {m['auc']:.4f}")
    if directorio:
        print(f"  guardado en {directorio.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
