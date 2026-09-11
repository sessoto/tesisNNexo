"""
Búsqueda de hiperparámetros con Optuna, una arquitectura a la vez y en tandas.

    python scripts/04_search.py --variante conv --trials 5

Cada invocación abre el estudio de la variante en sweeps/study.db, corre N
pruebas y sale. La persistencia es nativa de Optuna: cada prueba se guarda apenas
termina, y al reinvocar el muestreador lee todo el historial, así que una tanda
continúa donde quedó la anterior sin reexplorar. Si el proceso se cae se pierde
como mucho la prueba en vuelo (CONTEXTO.md §5.12).

Lo que implementa, todo de §5.12:
  - un estudio por variante. El podador compara cada prueba contra la mediana de
    su propia familia, lo que elimina el sesgo de podar variantes que convergen
    a ritmos distintos;
  - MedianPruner(n_startup_trials=5, n_warmup_steps=8), leído de base.yaml;
  - el espacio de búsqueda sale de la configuración: el común de base.yaml, con
    rangos idénticos para las tres, más el específico de la variante;
  - C_mec no se busca: lo despeja budget.py dentro de cada prueba;
  - la métrica es el AUC de validación. El conjunto de prueba no se toca.

SEMILLA DEL MUESTREADOR. TPE arranca con pruebas aleatorias. Si cada tanda
creara el muestreador con la misma semilla fija, la segunda tanda repetiría los
mismos puntos aleatorios que la primera. Por eso la semilla es el número de
pruebas que ya tiene el estudio: la secuencia sigue siendo reproducible dado el
historial, pero cada tanda propone puntos nuevos.

SEMILLA DEL ENTRENAMIENTO. Todas las pruebas usan la misma (`busqueda.semilla`),
para que las diferencias entre pruebas reflejen los hiperparámetros y no la
inicialización. La varianza entre semillas se mide en el experimento final.

PROTECCIONES DEL ESTUDIO REAL
  - Falla si el espacio de búsqueda del YAML cambió respecto del que quedó
    registrado en el estudio: mezclar rangos dentro de un estudio rompería la
    promesa de rangos idénticos de §5.4.
  - Se niega a correr pruebas recortadas (--epocas, --limite) contra study.db.
    Para probar el script se usa otra base:

    python scripts/04_search.py --variante conv --trials 2 --epocas 1 \\
        --limite 300 --almacenamiento sqlite:///C:/ruta/prueba.db
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import optuna  # noqa: E402

from tesisnnexo.train import RAIZ, VARIANTES, cargar_config, entrenar  # noqa: E402

# nombre en el espacio de búsqueda  ->  (sección, clave) en la configuración
DESTINO = {
    "lr": ("entrenamiento", "lr"),
    "weight_decay": ("entrenamiento", "weight_decay"),
    "batch_size": ("entrenamiento", "batch_size"),
    "dropout_cabeza": ("cabeza", "dropout"),
    "dropout_mecanismo": ("mecanismo", "dropout"),
    "n_capas": ("mecanismo", "n_capas"),
    "cabezales": ("mecanismo", "cabezales"),
}


def proponer(trial: optuna.Trial, espacio: dict) -> dict:
    """Pide a Optuna un valor por hiperparámetro, según el tipo declarado en el YAML."""
    valores = {}
    for nombre, spec in espacio.items():
        tipo = spec["tipo"]
        if tipo == "log":
            valores[nombre] = trial.suggest_float(nombre, *spec["rango"], log=True)
        elif tipo == "uniforme":
            valores[nombre] = trial.suggest_float(nombre, *spec["rango"])
        elif tipo == "categorico":
            valores[nombre] = trial.suggest_categorical(nombre, spec["opciones"])
        else:
            raise ValueError(f"tipo de hiperparámetro desconocido: {tipo!r} en {nombre}")
    return valores


def aplicar(config: dict, valores: dict) -> dict:
    """Escribe los valores propuestos en su lugar de la configuración."""
    config = copy.deepcopy(config)
    for nombre, v in valores.items():
        if nombre not in DESTINO:
            raise KeyError(f"{nombre!r} no tiene destino en la configuración")
        seccion, clave = DESTINO[nombre]
        config[seccion][clave] = v
    return config


def verificar_espacio(study: optuna.Study, espacio: dict) -> None:
    """Falla si el espacio actual difiere del registrado al crear el estudio."""
    registrado = study.user_attrs.get("espacio")
    if registrado is not None and registrado != espacio:
        raise SystemExit(
            f"el espacio de búsqueda de '{study.study_name}' cambió respecto del "
            "registrado al crearlo. Mezclar rangos dentro de un estudio rompería "
            "la promesa de rangos idénticos (§5.4). Si el cambio es deliberado, "
            "crear un estudio nuevo.")


def resolver_almacenamiento(url: str) -> str:
    """Las rutas sqlite relativas se toman desde la raíz del repositorio."""
    prefijo = "sqlite:///"
    if not url.startswith(prefijo):
        return url
    ruta = Path(url[len(prefijo):])
    if not ruta.is_absolute():
        ruta = RAIZ / ruta
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return prefijo + ruta.as_posix()


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.2e}" if (v != 0 and abs(v) < 1e-2) else f"{v:.3f}"
    return str(v)


def objetivo_para(config_base: dict, semilla: int, epocas: int | None,
                  limite: int | None):
    espacio = config_base["busqueda"]["espacio"]

    def objetivo(trial: optuna.Trial) -> float:
        valores = proponer(trial, espacio)
        config = aplicar(config_base, valores)
        print(f"\n--- prueba #{trial.number}   "
              + "   ".join(f"{k}={_fmt(v)}" for k, v in valores.items()), flush=True)
        res = entrenar(config, semilla, trial=trial, epocas=epocas, limite=limite)
        trial.set_user_attr("c_mec", res["c_mec"])
        trial.set_user_attr("parametros", res["parametros"]["total"])
        trial.set_user_attr("epoca_mejor", res["epoca_mejor"])
        trial.set_user_attr("epocas_corridas", res["epocas_corridas"])
        trial.set_user_attr("validacion", res["validacion"])
        trial.set_user_attr("minutos", round(res["minutos"], 2))
        return res["validacion"]["auc"]

    return objetivo


def main() -> None:
    ap = argparse.ArgumentParser(description="Una tanda de búsqueda de Optuna.")
    ap.add_argument("--variante", required=True, choices=VARIANTES)
    ap.add_argument("--trials", type=int, default=5, help="pruebas en esta tanda")
    ap.add_argument("--almacenamiento", default=None,
                    help="otra base; por defecto la de base.yaml (sweeps/study.db)")
    ap.add_argument("--epocas", type=int, default=None,
                    help="solo para probar el script, nunca contra el estudio real")
    ap.add_argument("--limite", type=int, default=None,
                    help="solo para probar el script, nunca contra el estudio real")
    args = ap.parse_args()

    config = cargar_config(args.variante)
    bus = config["busqueda"]
    if args.almacenamiento is None and (args.epocas or args.limite):
        sys.exit("--epocas y --limite son solo para probar el script y no se usan "
                 "contra el estudio real. Pasar --almacenamiento con otra base.")
    almacenamiento = resolver_almacenamiento(args.almacenamiento or bus["almacenamiento"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    existentes = optuna.study.get_all_study_names(storage=almacenamiento)
    previas = (len(optuna.load_study(study_name=args.variante,
                                     storage=almacenamiento).trials)
               if args.variante in existentes else 0)

    study = optuna.create_study(
        study_name=args.variante, storage=almacenamiento, load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=previas),
        pruner=optuna.pruners.MedianPruner(**bus["pruner"]))
    verificar_espacio(study, bus["espacio"])
    if previas == 0:
        study.set_user_attr("espacio", bus["espacio"])
        study.set_user_attr("metrica", bus["metrica"])
        study.set_user_attr("semilla_entrenamiento", bus["semilla"])

    print(f"estudio '{args.variante}' en {almacenamiento}")
    print(f"  pruebas previas: {previas}   esta tanda: {args.trials}   "
          f"semilla del muestreador: {previas}")

    t0 = time.perf_counter()
    study.optimize(objetivo_para(config, bus["semilla"], args.epocas, args.limite),
                   n_trials=args.trials, catch=(Exception,), gc_after_trial=True)

    tanda = study.trials[previas:]
    print(f"\n=== tanda terminada en {(time.perf_counter() - t0) / 60:.1f} min ===")
    for t in tanda:
        valor = f"AUC {t.value:.4f}" if t.value is not None else ""
        pasos = len(t.intermediate_values)
        print(f"  #{t.number:<4} {t.state.name:<9} {valor:<11} épocas {pasos:<3} "
              + "  ".join(f"{k}={_fmt(v)}" for k, v in t.params.items()))
    estados = Counter(t.state.name for t in study.trials)
    print(f"\n  estudio completo: {len(study.trials)} pruebas   "
          + "   ".join(f"{k} {v}" for k, v in sorted(estados.items())))
    if estados.get("FAIL"):
        print("  ATENCIÓN: hay pruebas fallidas; el motivo quedó arriba en el registro")
    if estados.get("COMPLETE"):
        b = study.best_trial
        print(f"  mejor hasta ahora: #{b.number}  AUC val {b.value:.4f}  "
              f"época {b.user_attrs.get('epoca_mejor')}  C_mec {b.user_attrs.get('c_mec')}")
        print("    " + "  ".join(f"{k}={_fmt(v)}" for k, v in b.params.items()))


if __name__ == "__main__":
    main()
