"""
Búsqueda de hiperparámetros con Optuna, una arquitectura a la vez y en tandas.

    python scripts/04_search.py --variante conv --ensayos 5

Cada invocación abre el estudio de la variante en sweeps/study.db, corre una
tanda de ensayos y sale. La persistencia es nativa de Optuna: cada ensayo se
guarda apenas termina, y al reinvocar el muestreador lee todo el historial, así
que una tanda continúa donde quedó la anterior sin reexplorar. Si el proceso se
cae se pierde como mucho el ensayo en vuelo (CONTEXTO.md §5.12).

Lo que implementa, de §5.12 y §5.15:
  - un estudio por variante, llamado según `busqueda.estudio` ("{variante}_f1").
    El estudio "{variante}" de la primera tanda optimizó AUC y queda como
    registro. El podador compara cada ensayo contra la mediana de su propia
    familia, lo que elimina el sesgo de podar variantes que convergen distinto;
  - el objetivo es la métrica de validación de `entrenamiento.metrica` (F1);
  - todos los ensayos entrenan y validan con el reparto de la ronda
    `particion.ronda_busqueda`. El conjunto de prueba no se toca;
  - TPE multivariado: los primeros `busqueda.aleatorios` ensayos son al azar y
    después aprende las combinaciones de hiperparámetros, no cada uno por
    separado. Con `group=True` además maneja el espacio condicional;
  - podador de mediana con paciencia (§5.17), leído de base.yaml: compara el
    mejor F1 del ensayo contra la mediana de los completos en esa época, y
    solo poda si además el ensayo lleva `paciencia` épocas sin mejorar;
  - tope de `busqueda.ensayos` por variante: una tanda nunca lo supera. Cuentan
    los ensayos completos y los podados, no los fallidos;
  - el optimizador es fijo por variante (§5.16) y cada YAML declara el rango de
    learning rate y de weight decay que le corresponde; los rangos comunes
    —dropouts y tamaño de lote— son idénticos en las tres. El espacio admite
    hiperparámetros condicionales (`si: {...}`), hoy sin uso;
  - C_mec no se busca: lo despeja budget.py dentro de cada ensayo.

SEMILLA DEL MUESTREADOR. La fase aleatoria del muestreador depende de su
semilla. Si cada tanda creara el muestreador con la misma semilla fija, la
segunda tanda repetiría los mismos puntos que la primera. Por eso la semilla es
el número de ensayos que ya tiene el estudio: la secuencia sigue siendo
reproducible dado el historial, pero cada tanda propone puntos nuevos.

SEMILLA DEL ENTRENAMIENTO. Todos los ensayos usan la misma (`busqueda.semilla`),
para que las diferencias entre ensayos reflejen los hiperparámetros y no la
inicialización. La varianza entre semillas se mide en el experimento final.

PROTECCIONES DEL ESTUDIO REAL
  - Al crear el estudio se registra el protocolo: espacio, métrica, ronda,
    épocas, fase aleatoria, muestreador, podador y semilla. Si al reabrirlo algo
    cambió en la configuración, falla: mezclar protocolos dentro de un estudio
    rompería la promesa de condiciones idénticas (§5.4).
  - Se niega a correr ensayos recortados (--epocas, --limite) contra study.db.
    Para probar el script se usa otra base:

    python scripts/04_search.py --variante conv --ensayos 2 --epocas 1 \\
        --limite 300 --almacenamiento sqlite:///C:/ruta/prueba.db
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import optuna  # noqa: E402
from optuna.trial import TrialState  # noqa: E402

from tesisnnexo.train import RAIZ, VARIANTES, cargar_config, entrenar  # noqa: E402

# group=True y multivariate=True son experimentales en Optuna 4.8: avisan en cada
# ensayo. El comportamiento está verificado en las pruebas del script.
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

# nombre en el espacio de búsqueda  ->  (sección, clave) en la configuración
DESTINO = {
    "lr": ("entrenamiento", "lr"),
    "optimizador": ("entrenamiento", "optimizador"),
    "weight_decay": ("entrenamiento", "weight_decay"),
    "weight_decay_adamw": ("entrenamiento", "weight_decay"),
    "batch_size": ("entrenamiento", "batch_size"),
    "dropout_cabeza": ("cabeza", "dropout"),
    "dropout_mecanismo": ("mecanismo", "dropout"),
    "n_capas": ("mecanismo", "n_capas"),
    "cabezales": ("mecanismo", "cabezales"),
}
CONTADOS = (TrialState.COMPLETE, TrialState.PRUNED)


def _sugerir(trial: optuna.Trial, nombre: str, spec: dict):
    tipo = spec["tipo"]
    if tipo == "log":
        return trial.suggest_float(nombre, *spec["rango"], log=True)
    if tipo == "uniforme":
        return trial.suggest_float(nombre, *spec["rango"])
    if tipo == "categorico":
        return trial.suggest_categorical(nombre, spec["opciones"])
    raise ValueError(f"tipo de hiperparámetro desconocido: {tipo!r} en {nombre}")


def proponer(trial: optuna.Trial, espacio: dict) -> dict:
    """Pide a Optuna un valor por hiperparámetro, según el tipo declarado en el YAML.

    Los condicionales (`si`) se resuelven después de aquello de lo que dependen, y
    solo se proponen si la condición se cumple."""
    valores, resueltos, pendientes = {}, set(), dict(espacio)
    while pendientes:
        listos = [n for n, s in pendientes.items() if set(s.get("si", {})) <= resueltos]
        if not listos:
            raise ValueError(f"condiciones sin resolver en el espacio: {sorted(pendientes)}")
        for nombre in listos:
            spec = pendientes.pop(nombre)
            resueltos.add(nombre)
            if all(valores.get(k) in v for k, v in spec.get("si", {}).items()):
                valores[nombre] = _sugerir(trial, nombre, spec)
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


def protocolo(config: dict) -> dict:
    """Lo que no puede cambiar dentro de un estudio."""
    bus, ent = config["busqueda"], config["entrenamiento"]
    return {
        "espacio": bus["espacio"],
        "metrica": ent["metrica"],
        "umbral": ent["umbral"],
        "ronda": config["particion"]["ronda_busqueda"],
        "particion": {k: config["particion"][k]
                      for k in ("n_splits", "random_state", "folds_prueba", "folds_validacion")},
        "epocas": ent["epocas_busqueda"],
        "aleatorios": bus["aleatorios"],
        "multivariado": bus["multivariado"],
        "pruner": bus["pruner"],
        "semilla_entrenamiento": bus["semilla"],
    }


def verificar_protocolo(study: optuna.Study, actual: dict) -> None:
    """Falla si el protocolo actual difiere del registrado al crear el estudio."""
    registrado = study.user_attrs.get("protocolo")
    if registrado is not None and registrado != actual:
        distintos = sorted(k for k in set(registrado) | set(actual)
                           if registrado.get(k) != actual.get(k))
        raise SystemExit(
            f"el protocolo de '{study.study_name}' cambió respecto del registrado al "
            f"crearlo ({', '.join(distintos)}). Mezclar protocolos dentro de un estudio "
            "rompería la promesa de condiciones idénticas (§5.4). Si el cambio es "
            "deliberado, crear un estudio nuevo.")


def crear_podador(cfg: dict) -> optuna.pruners.BasePruner:
    """Mediana sobre los ensayos completos, envuelta en paciencia: el ensayo solo
    se corta si además lleva `paciencia` épocas sin mejorar su propio F1 (§5.17)."""
    cfg = dict(cfg)
    paciencia = cfg.pop("paciencia", None)
    podador = optuna.pruners.MedianPruner(**cfg)
    return optuna.pruners.PatientPruner(podador, patience=paciencia) if paciencia else podador


def crear_muestreador(bus: dict, semilla: int) -> optuna.samplers.TPESampler:
    multi = bool(bus["multivariado"])
    return optuna.samplers.TPESampler(seed=semilla, n_startup_trials=bus["aleatorios"],
                                      multivariate=multi, group=multi)


def abrir_estudio(config: dict, variante: str, almacenamiento: str) -> tuple[optuna.Study, int]:
    """Crea o reabre el estudio de la variante. Devuelve el estudio y cuántos
    ensayos tenía antes de esta tanda."""
    bus = config["busqueda"]
    nombre = bus["estudio"].format(variante=variante)
    existentes = optuna.study.get_all_study_names(storage=almacenamiento)
    previas = (len(optuna.load_study(study_name=nombre, storage=almacenamiento).trials)
               if nombre in existentes else 0)
    study = optuna.create_study(
        study_name=nombre, storage=almacenamiento, load_if_exists=True,
        direction="maximize", sampler=crear_muestreador(bus, previas),
        pruner=crear_podador(bus["pruner"]))
    actual = protocolo(config)
    verificar_protocolo(study, actual)
    if previas == 0:
        study.set_user_attr("protocolo", actual)
    return study, previas


def contados(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=CONTADOS))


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
    metrica = config_base["entrenamiento"]["metrica"]

    def objetivo(trial: optuna.Trial) -> float:
        valores = proponer(trial, espacio)
        config = aplicar(config_base, valores)
        print(f"\n--- ensayo #{trial.number}   "
              + "   ".join(f"{k}={_fmt(v)}" for k, v in valores.items()), flush=True)
        res = entrenar(config, semilla, trial=trial, epocas=epocas, limite=limite)
        trial.set_user_attr("ronda", res["ronda"])
        trial.set_user_attr("c_mec", res["c_mec"])
        trial.set_user_attr("parametros", res["parametros"]["total"])
        trial.set_user_attr("epoca_mejor", res["epoca_mejor"])
        trial.set_user_attr("epocas_corridas", res["epocas_corridas"])
        trial.set_user_attr("validacion", res["validacion"])
        trial.set_user_attr("minutos", round(res["minutos"], 2))
        return res["validacion"][metrica]

    return objetivo


def main() -> None:
    ap = argparse.ArgumentParser(description="Una tanda de búsqueda de Optuna.")
    ap.add_argument("--variante", required=True, choices=VARIANTES)
    ap.add_argument("--ensayos", type=int, default=5, help="ensayos en esta tanda")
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
    study, previas = abrir_estudio(config, args.variante, almacenamiento)
    hechos = contados(study)
    restantes = bus["ensayos"] - hechos
    if restantes <= 0:
        sys.exit(f"el estudio '{study.study_name}' ya tiene sus {bus['ensayos']} ensayos.")
    n = min(args.ensayos, restantes)

    fase = "al azar" if hechos < bus["aleatorios"] else "guiada por el historial"
    print(f"estudio '{study.study_name}' en {almacenamiento}")
    print(f"  ensayos hechos: {hechos} de {bus['ensayos']}   esta tanda: {n}   "
          f"fase: {fase} (los primeros {bus['aleatorios']} son al azar)   "
          f"semilla del muestreador: {previas}")
    print(f"  métrica: {config['entrenamiento']['metrica']} de validación   "
          f"ronda {config['particion']['ronda_busqueda']}   "
          f"épocas por ensayo: {args.epocas or config['entrenamiento']['epocas_busqueda']}")

    t0 = time.perf_counter()
    study.optimize(objetivo_para(config, bus["semilla"], args.epocas, args.limite),
                   n_trials=n, catch=(Exception,), gc_after_trial=True)

    tanda = study.trials[previas:]
    print(f"\n=== tanda terminada en {(time.perf_counter() - t0) / 60:.1f} min ===")
    for t in tanda:
        valor = f"F1 {t.value:.4f}" if t.value is not None else ""
        pasos = len(t.intermediate_values)
        print(f"  #{t.number:<4} {t.state.name:<9} {valor:<10} épocas {pasos:<3} "
              + "  ".join(f"{k}={_fmt(v)}" for k, v in t.params.items()))
    estados = Counter(t.state.name for t in study.trials)
    print(f"\n  estudio: {contados(study)} de {bus['ensayos']} ensayos   "
          + "   ".join(f"{k} {v}" for k, v in sorted(estados.items())))
    if estados.get("FAIL"):
        print("  ATENCIÓN: hay ensayos fallidos; el motivo quedó arriba en el registro")
    if estados.get("COMPLETE"):
        b = study.best_trial
        v = b.user_attrs.get("validacion", {})
        print(f"  mejor hasta ahora: #{b.number}  F1 val {b.value:.4f}  "
              f"(precisión {v.get('precision', float('nan')):.4f}  recall "
              f"{v.get('recall', float('nan')):.4f}  AUC {v.get('auc', float('nan')):.4f})  "
              f"época {b.user_attrs.get('epoca_mejor')}  C_mec {b.user_attrs.get('c_mec')}")
        print("    " + "  ".join(f"{k}={_fmt(v)}" for k, v in b.params.items()))


if __name__ == "__main__":
    main()
