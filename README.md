# Segmentación de instancias de tiburones con destilación multi-profesor

Código de la tesis: modelos **Mask R-CNN** livianos (estudiantes) que aprenden de modelos más grandes (profesores) mediante destilación de conocimiento, para segmentar tiburones en video submarino.

El repositorio contiene el experimento completo, desde la extracción de frames hasta la ablación, con un protocolo pensado para **evitar la fuga de datos**: la validación cruzada se hace por video completo y el video de prueba se evalúa una sola vez.

## Qué se hizo, en breve

- **Datos.** 7 videos para entrenar y validar (309 imágenes, 4441 instancias) y **un video aparte para la prueba** (49 imágenes, 563 instancias), anotados en Roboflow.
- **Validación cruzada por video.** 7 grupos, un video por grupo: el modelo que se evalúa en un video nunca vio imágenes de ese video.
- **Profesores.** 6 Mask R-CNN preentrenados (ResNet-50 v1 y v2, ResNet-101, ResNeXt-101, ConvNeXt-T, Swin-T), afinados **uno por grupo**, de modo que el profesor tampoco ve el video de validación.
- **Estudiantes.** 4 redes entrenadas desde cero: MobileNetV3, ResNet-18 y dos arquitecturas propias, **TiraNet-M** y **ParcialNet-T**. Cada una se entrena con cada profesor y sin profesor (control): 28 combinaciones × 7 grupos = 196 corridas.
- **Selección.** Solo con validación, mediante comparaciones pareadas por video (Friedman, Holm, diferencias con intervalo de confianza). Pasan al test dos modelos: el **final** (mejor media) y el **liviano** (menos parámetros entre los que no se distinguen del mejor).
- **Prueba.** Los modelos elegidos se reentrenan con los 7 videos y se evalúan una vez, con intervalos por *bootstrap* de bloques.
- **Ablación.** A los dos modelos se les quita un componente cada vez (normalización, conexiones residuales, capas, módulos propios, destilación).

## Resultados principales

Validación cruzada del modelo final (`ResNet-18 ← ResNet-50 v2`): mask AP50 = **0.780 ± 0.106** (media ± DE entre 7 videos).

Video de prueba (49 imágenes, evaluación única):

| Modelo | Rol | mask AP50 [IC 95 %] | mask AP | F1 | Parámetros |
|---|---|---|---|---|---|
| ResNet-50 v2 | profesor | 0.738 [0.657, 0.816] | 0.417 | 0.759 | 45.9 M |
| **ResNet-18 ← ResNet-50 v2** | **modelo final** | **0.546 [0.426, 0.688]** | 0.269 | 0.580 | 30.9 M |
| ResNet-18 sin profesor | control | 0.497 [0.402, 0.628] | 0.236 | 0.542 | 30.9 M |
| ParcialNet-T ← ResNet-50 v1 | modelo liviano | 0.444 [0.349, 0.594] | 0.186 | 0.503 | 20.8 M |

Diferencias pareadas en test (mask AP50):

| Comparación | Diferencia | IC 95 % | Lectura |
|---|---|---|---|
| final − control (efecto de la destilación) | +0.049 | [−0.003, +0.106] | no concluyente |
| final − profesor | −0.192 | [−0.262, −0.097] | el profesor es mejor |
| final − liviano | +0.102 | [+0.040, +0.162] | el final es mejor |

### Ablación de componentes

A cada uno de los dos modelos se le quitó un componente cada vez y se reentrenó con la misma receta en los 7 grupos. Δ = arquitectura completa − variante, en mask AP50 de validación, pareado por video.

**Modelo final — ResNet-18 ← ResNet-50 v2** (completa: 0.780 ± 0.106)

| Se quita | mask AP50 | Δ [IC 95 %] | Gana la completa | Lectura |
|---|---|---|---|---|
| Normalización (GroupNorm) | 0.623 ± 0.115 | +0.157 [+0.115, +0.200] | 7/7 | aporta |
| Capas: [2,2,2,2] → [1,1,1,1] | 0.748 ± 0.111 | +0.033 [+0.001, +0.064] | 6/7 | aporta (marginal) |
| Destilación (control) | 0.761 ± 0.104 | +0.020 [−0.008, +0.048] | 5/7 | no concluyente |
| Conexiones residuales | 0.780 ± 0.098 | +0.000 [−0.016, +0.016] | 4/7 | no concluyente |

**Modelo liviano — ParcialNet-T ← ResNet-50 v1** (completa: 0.684 ± 0.123)

| Se quita | mask AP50 | Δ [IC 95 %] | Gana la completa | Lectura |
|---|---|---|---|---|
| Normalización (GroupNorm) | 0.550 ± 0.135 | +0.134 [+0.081, +0.188] | 7/7 | aporta |
| Conexiones residuales | 0.579 ± 0.149 | +0.105 [+0.067, +0.143] | 7/7 | aporta |
| Capas: [1,2,4,2] → [1,1,2,1] | 0.589 ± 0.141 | +0.095 [+0.064, +0.126] | 7/7 | aporta |
| Contexto alargado (StripContext) | 0.642 ± 0.158 | +0.042 [−0.012, +0.096] | 6/7 | no concluyente |
| Reducción *space-to-depth* | 0.656 ± 0.160 | +0.029 [−0.029, +0.086] | 5/7 | no concluyente |
| Destilación (control) | 0.679 ± 0.117 | +0.005 [−0.012, +0.022] | 6/7 | no concluyente |

En los dos modelos la arquitectura completa es la de mejor media y ninguna variante la supera de forma concluyente. La normalización es el componente que más pesa. Los dos módulos propios de ParcialNet-T y la destilación muestran una diferencia a favor que, con 7 videos, no se puede confirmar. Los intervalos no están corregidos por comparaciones múltiples.

Las tablas completas y las figuras están en [`results/`](results/). El protocolo y sus limitaciones, en [`docs/PROTOCOLO.md`](docs/PROTOCOLO.md).

## Estructura

```
├── notebooks/                    un notebook por paso, en orden
│   ├── 01_extraccion_frames.ipynb        videos → frames (para subir a Roboflow)
│   ├── 02_datos_y_particiones.ipynb      descarga, dataset maestro, grupos por video, controles de fuga
│   ├── 03_entrenamiento.ipynb            profesores por grupo + 196 corridas de estudiantes
│   ├── 04_seleccion.ipynb                estadística y elección del modelo (solo validación)
│   ├── 05_modelo_final_y_test.ipynb      reentrenamiento, threshold, evaluación única en test
│   └── 06_ablacion_componentes.ipynb     ablación de los dos modelos que pasaron al test
├── scripts/                      los pasos 02 a 06 en .py, para un servidor, y utilidades
├── src/shark_kd/                 código compartido por todos los pasos
├── configs/                      ajustes locales (rutas, lote, workers)
├── results/                      tablas y figuras finales
└── docs/                         protocolo y limitaciones
```

`src/shark_kd/` no es un paquete convencional: sus archivos se ejecutan, en orden, dentro del notebook o script que los pide (`shark_kd.preparar(globals(), "etapa")`). Así los cinco pasos comparten exactamente el mismo código que produjo los resultados.

## Cómo reproducirlo

**Requisitos:** Python 3.11 y una GPU con CUDA. Los resultados se obtuvieron con PyTorch 2.6.0, torchvision 0.21.0 y CUDA 12.4.

```bash
git clone <url-del-repositorio> && cd tesis-tiburones-kd
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
export ROBOFLOW_API_KEY="tu_clave"        # nunca se guarda en el repositorio
export CUDA_VISIBLE_DEVICES=0             # GPU a usar
```

| Paso | Comando | Qué produce | Costo |
|---|---|---|---|
| 01 | `notebooks/01_extraccion_frames.ipynb` | `output_frames/` | minutos |
| 02 | `python scripts/02_datos_y_particiones.py` | `rf_pool/`, `rf_test/`, `dataset_master/`, tabla de grupos | minutos |
| 03 | `python -u scripts/03_entrenamiento.py > 03.log 2>&1` | `outputs/runs/` (42 profesores, 196 corridas) | el más largo |
| 04 | `python scripts/04_seleccion.py` | tablas de selección | segundos, sin GPU |
| 05 | `python -u scripts/05_modelo_final_y_test.py > 05.log 2>&1` | modelos finales, `metricas_test.csv`, figuras | algunos entrenamientos |
| 06 | `python -u scripts/06_ablacion_componentes.py > 06.log 2>&1` | `outputs/ablacion_componentes/` | 56 corridas |

Todos los entrenamientos son **reanudables**: si un paso se corta, se vuelve a lanzar el mismo comando y continúa donde quedó.

Los datos y resultados se leen y escriben en la carpeta del repositorio. Para usar otra carpeta (por ejemplo `/content` en un contenedor):

```bash
export SHARK_KD_WORKDIR=/content
```

Para cambiar el tamaño de lote, los *workers* u otras opciones sin tocar el código, copia `configs/local_ejemplo.py` a `configs/local.py`.

### Comprobar resultados ya calculados

Si ya tienes una carpeta `outputs/` con las corridas, este comando verifica que el código del repositorio reproduce la selección y los valores de test guardados, sin entrenar nada:

```bash
python scripts/comprobar_outputs.py --test
```

## Datos y pesos

- **Imágenes y anotaciones:** no están en el repositorio. Se descargan de Roboflow en el paso 02 (proyectos `tiburones-lzy5l` y `test-tiburones`, versión 1 de cada uno, espacio de trabajo `brandons-workspace-jo5df`).
- **Pesos de los modelos:** en la página de [Releases](https://github.com/Brauchin17/shark_instance_segmentation/releases):
  `r18__r50v2__ep92.pth` (modelo final), `pi_t__r50v1__ep100.pth` (modelo liviano) y `r18__sin_kd__ep90.pth` (control sin destilación).

## Cronología del análisis

Para leer los resultados con el contexto correcto:

1. La validación cruzada y la selección del **modelo final** se hicieron antes de mirar el test.
2. El **modelo liviano** se añadió después de la primera evaluación en test. Se elige únicamente con validación y no reemplaza al modelo final.
3. La **ablación** es posterior a todo lo anterior, usa solo validación y no cambia ninguna decisión.

## Autoría

Tesis de grado en Matemáticas aplicadas y computación , Universidad San Francisco de Quito, 2026.

- **Autor:** Brandon Mosquera
- **Tutor:** Noel Pérez Pérez

## Sobre los datos

El conjunto de datos fue construido para esta tesis.

- **Videos:** [quién los grabó, dónde y con qué cámara].
- **Frames:** se extrajeron con `notebooks/01_extraccion_frames.ipynb`, uno cada 1 segundo en los
  videos de entrenamiento y uno cada 0.5 segundos en el video de prueba, que se muestreó más seguido
  para simular un video continuo.
- **Anotaciones:** todas las máscaras fueron anotadas manualmente por el autor en Roboflow con ayuda del modelo SAM disponible dentro de Roboflow.

## Licencia y cita

El código se distribuye bajo la licencia MIT (ver `LICENSE`). Los datos y anotaciones, bajo CC BY 4.0.

> Mosquera, B. (2026). *Lightweight Shark Instance Segmentation in Underwater Video through an Exhaustive Teacher–Student Knowledge Distillation Comparison*. Universidad San Francisco de Quito.

## Limitaciones

Siete videos de validación y un solo video de prueba y un conjunto de datos pequeño. Los intervalos de confianza son anchos y varias diferencias no son concluyentes; se reportan con su tamaño e intervalo en lugar de como "significativas" o "no significativas". El detalle está en [`docs/PROTOCOLO.md`](docs/PROTOCOLO.md).
