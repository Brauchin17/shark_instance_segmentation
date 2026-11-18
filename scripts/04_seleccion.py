# -*- coding: utf-8 -*-
"""Generado desde notebooks/04_seleccion.ipynb — mismo contenido, para ejecutar en un servidor:
    python -u scripts/04_seleccion.py > 04_seleccion.log 2>&1
"""
import matplotlib
matplotlib.use("Agg")


# ────────────────────────────────────────────────────────────────────────────────────────
# # 04 · Selección del modelo (solo validación)
# 
# Lee las corridas de `outputs/` y decide qué modelo pasa al test. **No entrena y no toca el test**: todas las decisiones salen de los 7 videos de validación.
# 
# - Cada arquitectura (estudiante ← profesor) se resume en su época de mejor media y un vector de 7 valores, uno por video.
# - Las comparaciones son **pareadas** (los mismos videos para todos): Friedman, comparaciones contra el pivote con corrección de Holm, y la diferencia con su intervalo de confianza.
# - Se eligen dos modelos: el **final** (mejor media) y el **liviano** (menos parámetros entre los que no se distinguen del pivote).
# ────────────────────────────────────────────────────────────────────────────────────────

import os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # ← GPU a usar (antes de cargar torch)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") # entrenamiento determinista
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import shark_kd

shark_kd.preparar(globals(), "seleccion")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Consolidación de métricas
# 
# Una fila por (arquitectura, grupo, época) leída de disco, así que funciona aunque el kernel se haya reiniciado.
# ────────────────────────────────────────────────────────────────────────────────────────

EPOCHS_DF = consolidate_metrics()
ST_EP = EPOCHS_DF[EPOCHS_DF.role == "student"].copy() if len(EPOCHS_DF) else EPOCHS_DF

print(f"Métricas por época : {len(EPOCHS_DF):>7} filas  → {CFG['output_dir']}/metricas_por_epoca.csv")
if len(ST_EP):
    n_runs = ST_EP.groupby(["model", "teacher", "fold"]).ngroups
    print(f"Corridas de estudiante completadas: {n_runs} de {N_RUNS}")
    m = f"val_{CFG['selection']['metric']}"
    print(f"\nMáximo de {m} por arquitectura y video (cada corrida en su mejor época; solo descriptivo):")
    print(ST_EP.groupby(["combo", "video"])[m].max().unstack()[FOLD_VIDEOS].round(4).to_string())
else:
    print("Todavía no hay corridas de estudiante.")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Selección entre arquitecturas (solo validación)
# 
# ## Qué se compara
# 
# La unidad de comparación es la **arquitectura**: un estudiante con un profesor, o un estudiante sin profesor (control). Cada una se entrenó 7 veces, una por video de validación.
# 
# 1. **Época representativa *E***: la época cuya **media entre los 7 videos** es máxima (`best_mean`). Se lee el valor de los 7 grupos *en esa misma época*.
# 2. **Vector de la arquitectura**: los 7 valores de `mask_AP50` de validación en la época *E*, uno por video. Se reporta su **media ± desviación estándar**.
# 3. **Pivote**: la arquitectura con la mejor media.
# 
# ## Por qué la comparación es pareada
# 
# Todas las arquitecturas se evaluaron en **los mismos 7 videos**, así que sus resultados están relacionados: un video difícil baja el valor de todas a la vez. Una prueba de dos muestras independientes (Mann-Whitney) ignora esa relación, mezcla la dificultad de los videos con la diferencia entre arquitecturas y pierde potencia. Por eso el análisis principal compara **video a video**:
# 
# | Prueba | Qué responde | Observaciones |
# |---|---|---|
# | **Friedman** (global) | ¿Hay alguna diferencia entre las arquitecturas? Ordena las arquitecturas dentro de cada video y compara rangos medios | Procedimiento estándar para varios modelos sobre varios conjuntos (Demšar, 2006). Se reporta también la corrección de Iman-Davenport y la W de Kendall |
# | **Rangos de Friedman vs pivote** + Holm | ¿Qué arquitecturas tienen un rango medio distinto al del pivote? | Es la prueba que decide por defecto (`test: friedman_holm`). Usa una aproximación normal |
# | **Wilcoxon** pareada + Holm | Lo mismo, con las diferencias por video | Con 7 videos su *p* mínimo es 0,0156: tras Holm **no puede** dar significancia. Se reporta, pero no sirve para decidir |
# | ***t* pareada** + Holm | Lo mismo, asumiendo diferencias aproximadamente normales | Sensible a un video atípico |
# | **Mann-Whitney** + Holm | Comparación no pareada | Era la prueba del protocolo anterior; se conserva como referencia |
# 
# Las cuatro se calculan siempre y aparecen en la misma tabla. `CFG["selection"]["test"]` solo indica cuál marca la columna "se distingue". **La prueba principal conviene acordarla con el tutor antes de ver los resultados.**
# 
# ## Diferencias, no solo *p*
# 
# Que una prueba no encuentre diferencias **no demuestra que dos arquitecturas sean equivalentes**: con 7 videos solo se detectan diferencias grandes y consistentes. Por eso, para cada arquitectura se reporta la diferencia frente al pivote, video a video:
# 
# * **Δ medio** y su **desviación estándar**;
# * **intervalo de confianza del 95 %** de Δ;
# * **mínimo y máximo** de Δ, y **en cuántos de los 7 videos** gana el pivote;
# * tamaño del efecto estandarizado (*d_z*).
# 
# Cómo leerlo: un intervalo estrecho alrededor de cero indica que las dos arquitecturas rinden parecido; un intervalo ancho que incluye cero y también diferencias grandes indica que **los datos no alcanzan para decidir**. El veredicto de la tabla dice "no se distingue", nunca "equivalente".
# 
# ## Qué pasa con las que no se distinguen
# 
# El **modelo final** es por defecto el pivote (`final_rule: "pivot"`). Con `"parsimony"` se toma la arquitectura más liviana entre las que no se distinguen del pivote. En ambos casos la decisión se toma **sin mirar el test**. Las arquitecturas que no se distinguen quedan reportadas como alternativas, con todas sus métricas y su costo.
# 
# ## Lo que la prueba puede y no puede decir
# 
# * La celda imprime, para el número de videos y de comparaciones del experimento, el *p* mínimo que puede dar cada prueba y si puede o no superar el umbral de Holm.
# * Los 7 valores de una arquitectura vienen de grupos que comparten buena parte del entrenamiento, así que no son independientes (Dietterich, 1998). Las pruebas se usan como **criterio de selección**.
# * La época *E* se elige con la misma validación, de modo que la media de validación es algo optimista para todas las arquitecturas por igual.
# ────────────────────────────────────────────────────────────────────────────────────────

SEL, ARCH_DF = select_architectures()

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Tablas de resultados de la validación cruzada
# 
# 1. **Arquitectura × video**: el valor de cada arquitectura en cada video, con media, desviación y rango medio. Muestra qué videos son difíciles y hace visible el desbalance entre grupos.
# 2. **Diferencias frente al pivote**: tamaño de la diferencia, su variación, su intervalo y las cuatro pruebas.
# 3. **Ganancia de la destilación**: cada estudiante con cada profesor frente al mismo estudiante sin profesor, video a video.
# 4. **Estudiante × profesor**: vista de conjunto, media ± DE.
# 5. **Pivote y arquitecturas que no se distinguen de él**: todas las métricas.
# 
# Todas se guardan en `outputs/tabla_*.csv`.
# ────────────────────────────────────────────────────────────────────────────────────────

if SEL:
    ARCH_VIDEO_DF, _n_por_video = arch_video_table()
    DIFF_DF, KD_GAIN_DF, GRID_DF, KEPT_DF = differences_table(), kd_gain_table(), grid_table(), kept_metrics_table()
    _m, _o = CFG["selection"]["metric"], CFG["output_dir"]
    ARCH_VIDEO_DF.to_csv(f"{_o}/tabla_arquitectura_x_video.csv")
    DIFF_DF.to_csv(f"{_o}/tabla_diferencias_vs_pivote.csv", index=False)
    KD_GAIN_DF.to_csv(f"{_o}/tabla_ganancia_destilacion.csv", index=False)
    GRID_DF.to_csv(f"{_o}/tabla_estudiante_x_profesor.csv")
    KEPT_DF.to_csv(f"{_o}/tabla_arquitecturas_no_distinguibles.csv", index=False)
    SEL["friedman"]["ranks"].to_csv(f"{_o}/rangos_por_video.csv")
    try:
        from IPython.display import display, Markdown
        display(Markdown(f"### Tabla 1 — Arquitectura × video ({_m} de validación, época representativa)"))
        display(pd.concat([ARCH_VIDEO_DF.round(4), _n_por_video.to_frame().T]).fillna(""))
        display(Markdown("### Tabla 2 — Diferencias frente al pivote "
                         f"(**{SEL['pivot']}**), video a video"))
        display(DIFF_DF.style.hide(axis="index"))
        if len(KD_GAIN_DF):
            display(Markdown("### Tabla 3 — Ganancia de la destilación frente al mismo estudiante sin profesor"))
            display(KD_GAIN_DF.style.hide(axis="index"))
        display(Markdown(f"### Tabla 4 — Estudiante × profesor ({_m}, media ± DE entre videos)"))
        display(GRID_DF)
        display(Markdown("### Tabla 5 — Pivote y arquitecturas que no se distinguen de él: todas las métricas"))
        display(KEPT_DF.style.hide(axis="index"))
    except Exception:
        for nombre, d in [("Arquitectura × video", ARCH_VIDEO_DF.round(4)), ("Diferencias vs pivote", DIFF_DF),
                          ("Ganancia de la destilación", KD_GAIN_DF), ("Estudiante × profesor", GRID_DF),
                          ("No distinguibles", KEPT_DF)]:
            print(f"\n── {nombre} ──"); print(d.to_string())
else:
    ARCH_VIDEO_DF = DIFF_DF = KD_GAIN_DF = GRID_DF = KEPT_DF = pd.DataFrame()

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Siguiente paso
# 
# La selección queda guardada en `outputs/seleccion_arquitecturas.csv`. `05_modelo_final_y_test.ipynb` la recalcula desde las mismas corridas, reentrena los modelos elegidos con los 7 videos y los evalúa una vez en test.
# ────────────────────────────────────────────────────────────────────────────────────────
