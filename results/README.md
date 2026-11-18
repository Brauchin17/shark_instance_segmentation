# Resultados

Tablas y figuras finales del experimento. Se generan con:

```bash
python scripts/copiar_resultados.py
```

que copia desde `outputs/` solo lo liviano (sin pesos ni corridas).

## `experimento/`

| Archivo | Contenido | Paso |
|---|---|---|
| `tabla_grupos_cv.csv` | videos, imágenes e instancias de cada grupo de validación | 02 |
| `particiones.json` | identificadores de imagen de cada grupo y del test | 02 |
| `config.json`, `condiciones_experimento.csv` | configuración exacta del experimento | 03 |
| `tabla_profesores_validacion.csv`, `tabla_profesor_x_video.csv` | profesores en validación | 03 |
| `metricas_por_epoca.csv` | todas las métricas de validación, por época, de las 196 corridas | 04 |
| `seleccion_arquitecturas.csv` | las 28 arquitecturas: época, media, rango, diferencia con el pivote, p de Holm, modelo final y liviano | 04 |
| `tabla_arquitectura_x_video.csv` | arquitectura × video | 04 |
| `tabla_diferencias_vs_pivote.csv` | diferencias pareadas con intervalo de confianza | 04 |
| `tabla_ganancia_destilacion.csv` | cada estudiante con y sin profesor | 04 |
| `tabla_estudiante_x_profesor.csv`, `tabla_arquitecturas_no_distinguibles.csv`, `rangos_por_video.csv` | tablas de apoyo | 04 |
| `threshold_sweep.json` | elección del threshold operativo en validación | 05 |
| `metricas_test.csv`, `tabla_test.csv`, `diferencias_test.csv` | evaluación única en test | 05 |
| `figuras/` | figuras del experimento | 05 |

## `ablacion_componentes/`

| Archivo | Contenido |
|---|---|
| `variantes.csv` | qué se quita en cada variante y cuántos parámetros quedan |
| `profesores_usados.csv` | profesor que enseña en cada grupo (el que no vio el video de validación) |
| `ablacion_componentes.csv` | resultado de cada variante y diferencia con la arquitectura completa |
| `ablacion_componentes_por_video.csv` | lo mismo, video a video |
| `ablacion_componentes_consistencia.csv` | en cuántos videos gana la arquitectura completa |
| `resumen_ablacion_componentes.csv` | resumen por modelo |
| `figuras/` | figuras de la ablación |
