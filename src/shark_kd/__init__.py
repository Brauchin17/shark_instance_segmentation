"""
shark_kd — código compartido de la tesis (segmentación de instancias de tiburones con
destilación multi-profesor).

Los módulos de esta carpeta NO se importan uno a uno: se ejecutan, en orden, dentro del
espacio de nombres del notebook o script que los pide, igual que las celdas del notebook
único del que provienen. Así los cinco pasos comparten exactamente el mismo código:

    import shark_kd
    shark_kd.preparar(globals(), "entrenamiento")

Etapas disponibles (cada una incluye las anteriores que necesita):
    "datos"          configuración + datos + particiones por video
    "entrenamiento"  + modelos, destilación, evaluación y entrenamiento
    "seleccion"      + estadística de la selección
    "final"          + selección recalculada desde outputs/ + modelo final y test
    "ablacion"       + selección recalculada desde outputs/ + variantes de la ablación
"""
import os
from pathlib import Path

_AQUI = Path(__file__).resolve().parent
RAIZ = _AQUI.parents[1]                       # carpeta del repositorio

_BASE = ["config", "_derivados", "datos", "preparar_datos"]
_ENTRENAR = _BASE + ["modelos", "destilacion", "evaluacion", "entrenamiento"]
ETAPAS = {
    "datos":         _BASE,
    "entrenamiento": _ENTRENAR,
    "seleccion":     _ENTRENAR + ["seleccion"],
    "final":         _ENTRENAR + ["seleccion", "cargar_seleccion", "final"],
    "ablacion":      _ENTRENAR + ["seleccion", "cargar_seleccion", "ablacion"],
}


def _ejecutar(ruta, ns):
    ruta = Path(ruta)
    codigo = "\n".join(l for l in ruta.read_text(encoding="utf-8").split("\n")
                       if not l.lstrip().startswith(("!", "%")))
    exec(compile(codigo, str(ruta), "exec"), ns)


def carpeta_de_trabajo():
    """Carpeta con rf_pool/, rf_test/ y outputs/. Por defecto la raíz del repositorio;
    se cambia con la variable de entorno SHARK_KD_WORKDIR (p. ej. /content)."""
    return Path(os.environ.get("SHARK_KD_WORKDIR", RAIZ)).resolve()


def preparar(ns, etapa, hasta_config=False):
    """Carga en `ns` (normalmente globals()) el código necesario para una etapa.

    Después de definir CFG se ejecuta, si existe, la configuración local
    (configs/local.py, o el archivo indicado en SHARK_KD_LOCAL): sirve para cambiar
    rutas, tamaño de lote o número de workers sin tocar el código versionado."""
    assert etapa in ETAPAS, f"etapa desconocida: {etapa!r} (opciones: {list(ETAPAS)})"
    wd = carpeta_de_trabajo(); os.chdir(wd)
    print(f"[shark_kd] carpeta de trabajo: {wd}")
    for modulo in ETAPAS[etapa]:
        _ejecutar(_AQUI / f"{modulo}.py", ns)
        if modulo == "config":
            local = Path(os.environ.get("SHARK_KD_LOCAL", RAIZ / "configs" / "local.py"))
            if local.exists():
                print(f"[shark_kd] configuración local: {local}")
                _ejecutar(local, ns)
            if hasta_config:
                return ns
        extra = ns.get("_DESPUES_DE", {}).get(modulo)      # uso avanzado (pruebas rápidas)
        if extra:
            exec(extra, ns)
    return ns
