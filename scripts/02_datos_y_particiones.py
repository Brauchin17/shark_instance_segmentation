# -*- coding: utf-8 -*-
"""Generado desde notebooks/02_datos_y_particiones.ipynb — mismo contenido, para ejecutar en un servidor:
    python -u scripts/02_datos_y_particiones.py > 02_datos_y_particiones.log 2>&1
"""
import matplotlib
matplotlib.use("Agg")


# ────────────────────────────────────────────────────────────────────────────────────────
# # 02 · Datos y particiones por video
# 
# Descarga las dos versiones del dataset desde Roboflow, construye el **dataset maestro** y arma la validación cruzada con **un video por grupo**. Aquí están los controles contra la fuga de datos:
# 
# - cada grupo de validación contiene **un solo video** y ningún video aparece en dos grupos;
# - el video de **test** viene de un proyecto de Roboflow distinto y no entra en ningún grupo;
# - se buscan imágenes casi duplicadas entre el pool y el test.
# 
# Produce `dataset_master/`, `outputs/tabla_grupos_cv.csv` y `outputs/particiones.json`. No entrena nada.
# ────────────────────────────────────────────────────────────────────────────────────────

import os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # ← GPU a usar (antes de cargar torch)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") # entrenamiento determinista
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import shark_kd

shark_kd.preparar(globals(), "datos", hasta_config=True)

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Descarga desde Roboflow
# 
# La clave de la API **no está en el repositorio**. Se lee, en este orden, de la variable de entorno `ROBOFLOW_API_KEY`, de los secretos de Colab o se pide por teclado. Si las carpetas `rf_pool/` y `rf_test/` ya existen, no se descarga nada.
# ────────────────────────────────────────────────────────────────────────────────────────

# Descarga las dos versiones del dataset (pool y test) en carpetas SEPARADAS.
# La API key NO se escribe en el notebook: se lee de la variable de entorno
# ROBOFLOW_API_KEY, de los secretos de Colab (🔑 → ROBOFLOW_API_KEY) o se pide por teclado.
FORCE_DOWNLOAD = False      # True = volver a descargar aunque las carpetas ya existan

_rf = CFG["roboflow"]
_faltan = [c["dir"] for c in (_rf["pool"], _rf["test"])
           if not list(Path(c["dir"]).rglob("_annotations.coco.json"))]

if FORCE_DOWNLOAD or _faltan:
    try:
        from roboflow import Roboflow
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "roboflow"])
        from roboflow import Roboflow

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("ROBOFLOW_API_KEY")
        except Exception:
            key = None
    if not key:
        from getpass import getpass
        key = getpass("API key de Roboflow: ")

    ws = Roboflow(api_key=key).workspace(_rf["workspace"])
    for c in (_rf["pool"], _rf["test"]):
        shutil.rmtree(c["dir"], ignore_errors=True)
        ws.project(c["project"]).version(c["version"]).download(_rf["format"], location=f"./{c['dir']}")
    # el maestro se reconstruye a partir de la descarga nueva
    shutil.rmtree(CFG["master_dir"], ignore_errors=True)
    del key
else:
    print(f"Ya existen {_rf['pool']['dir']}/ y {_rf['test']['dir']}/: no se vuelve a descargar "
          f"(FORCE_DOWNLOAD = True para forzarlo).")

for c in (_rf["pool"], _rf["test"]):
    print(f"{c['dir']:<8} ← {_rf['workspace']}/{c['project']} v{c['version']}: "
          f"{[str(p) for p in Path(c['dir']).rglob('_annotations.coco.json')]}")

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Dataset maestro y grupos
# 
# La celda siguiente ejecuta `src/shark_kd/preparar_datos.py`: cuenta las imágenes por video, une las descargas en un único dataset con identificadores estables, separa el test y construye los grupos. Los demás notebooks ejecutan este mismo paso al empezar, así que todos trabajan con las mismas particiones.
# ────────────────────────────────────────────────────────────────────────────────────────

shark_kd.preparar(globals(), "datos")      # dataset maestro + los 7 grupos + controles de fuga

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Dataset maestro, test aparte y validación cruzada por video
# 
# Se unifican las carpetas en un único conjunto COCO. Las imágenes de `rf_test/` quedan marcadas como **test**. Las del pool se agrupan por **video** (el prefijo del nombre de archivo) y cada video forma un grupo: para el grupo *k*, validación = ese video y entrenamiento = los demás.
# 
# * Los videos con muy pocas imágenes (`cv_min_images`) son frames sueltos sin video de origen identificable y se **excluyen**: no se puede garantizar que no pertenezcan a un video de otro grupo o del test.
# * No existe respaldo "por imagen": si el número de videos no coincide con `n_folds`, la celda se detiene y dice qué valor poner.
# * Se comprueba que ninguna imagen ni ningún video esté en dos particiones, y se buscan casi-duplicados entre el pool y el test.
# 
# La tabla que imprime esta celda (video, imágenes e instancias de cada grupo) es la que debe ir en el documento.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Ventajas y limitaciones del diseño
# 
# ### Por qué 7 grupos, uno por video
# 
# | Alternativa | Qué pasa |
# |---|---|
# | Repartir frames al azar (cualquier número de grupos) | Frames a 1 s de distancia caen en entrenamiento y validación: fuga. Las métricas de validación salen infladas y parecidas entre sí |
# | 10 grupos partiendo los videos largos en bloques | Se conservan 10 grupos, pero los bloques de un mismo video comparten escena e individuos: fuga menor, no nula |
# | 5 grupos juntando videos | Sin fuga, pero con 5 valores por arquitectura las pruebas exactas (Wilcoxon, Mann-Whitney) no pueden dar significancia tras la corrección de Holm |
# | **7 grupos, un video cada uno** | **Sin fuga entre entrenamiento y validación. Cada grupo mide lo que interesa: el rendimiento en un video no visto** |
# 
# ### Ventajas
# 
# * **Validación sin fuga.** Ningún video está a la vez en entrenamiento y validación, ni en el pool y el test.
# * **El número de grupos lo dictan los datos**, no una elección: es fácil de describir y de reproducir.
# * **Comparación pareada.** Todas las arquitecturas se evalúan en los mismos 7 videos, lo que permite comparar video a video y descontar que unos videos son más difíciles que otros.
# * **Profesores por grupo.** El profesor de cada grupo se afina sin el video de validación y con receta fija (última época), así que ese video no interviene en nada antes de evaluar al estudiante.
# * **Control sin destilación.** Permite decir si la destilación aporta algo, y no solo qué profesor es mejor.
# * **Test limpio y usado una vez.** La arquitectura, la época y el threshold se fijan antes de mirarlo.
# * **Modelo final con todos los datos.** El modelo que se entrega se entrena con los 7 videos, no con 6.
# 
# ### Limitaciones (hay que declararlas)
# 
# * **Pocos videos, poca potencia.** Con 7 valores por arquitectura, las pruebas solo detectan diferencias grandes y consistentes. Que una prueba "no distinga" dos arquitecturas **no demuestra que sean equivalentes**: por eso se reportan las diferencias con su intervalo. Un intervalo ancho significa "no se sabe", no "son iguales".
# * **Grupos desiguales.** Los videos tienen entre 17 y 100 imágenes y uno concentra la mitad de las anotaciones (ver la tabla de grupos). Consecuencias: el AP de los grupos pequeños es ruidoso; cada grupo entrena con una cantidad distinta de datos; la media no ponderada da el mismo peso a cada video; y la desviación estándar refleja sobre todo la diferencia de dificultad entre videos. Afecta por igual a todas las arquitecturas, así que la comparación sigue siendo justa.
# * **Los 7 valores no son independientes.** Los grupos comparten gran parte del entrenamiento (Dietterich, 1998), y la comparación de rangos contra el pivote usa una aproximación normal con solo 7 videos. Los *p* se usan como **criterio de selección**, no como pruebas de hipótesis estrictas.
# * **La media de validación del elegido es optimista.** La época se elige con la misma validación, y el pivote es el máximo de varias arquitecturas. El sesgo es común a todas, pero la estimación de rendimiento que vale es la del test.
# * **"Video no visto" no garantiza "sitio no visto".** Si varios videos provienen de la misma inmersión o cámara, la validación sigue siendo más fácil que un despliegue en un sitio nuevo.
# * **Un solo video de test, con frames consecutivos.** El resultado describe ese sitio y esas condiciones. El intervalo de confianza usa bloques de frames para no tratar frames vecinos como independientes, pero no captura la variación entre videos.
# * **Una sola semilla.** No se mide la variación por inicialización y orden de los datos; diferencias pequeñas entre arquitecturas pueden deberse a eso.
# * **El modelo final no tiene validación propia.** Se entrena con más datos que cualquier modelo de la validación cruzada y hasta la época fijada allí. Su threshold operativo se elige con los modelos de la validación cruzada.
# * **Imágenes excluidas.** Los frames sueltos sin video de origen quedan fuera del experimento.
# 
# ### Lo que sí se puede afirmar con este diseño
# 
# * Qué arquitectura rinde mejor **en promedio sobre videos no vistos**, y cuáles quedan claramente por debajo.
# * Cuánto cambia el rendimiento al añadir un profesor, **video a video**, con su intervalo.
# * El rendimiento del modelo final en **un video independiente**, con su intervalo.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Clase `SharkDataset` y DataLoaders por grupo
# ────────────────────────────────────────────────────────────────────────────────────────

_ds = SharkDataset(CFG["master_dir"], coco=MASTER_COCO)
print(f"Imágenes en el maestro (pool + test + excluidas): {len(_ds)}")
img, tgt = _ds[0]
print(f"  sample img size : {img.size}")
print(f"  boxes           : {tgt['boxes'].shape}")
print(f"  masks           : {tgt['masks'].shape}")
print(f"  labels          : {tgt['labels']}")


def show_sample(dataset, idx=0, alpha=0.4):
    img, target = dataset[idx]
    img_np = np.array(img)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.axis("off")

    # Original
    axes[0].imshow(img_np)
    axes[0].set_title("Original", color="black", fontsize=13)

    # With masks & boxes
    overlay = img_np.copy()
    colors = [(255,56,56),(56,255,100),(56,100,255),(255,200,56)]
    for i, (box, mask) in enumerate(zip(target["boxes"], target["masks"])):
        c = colors[i % len(colors)]
        mask_np = mask.numpy()
        colored = np.zeros_like(overlay)
        colored[mask_np == 1] = c
        overlay = cv2.addWeighted(overlay, 1.0, colored, alpha, 0)
        x1,y1,x2,y2 = map(int, box.numpy())
        cv2.rectangle(overlay, (x1,y1), (x2,y2), c, 2)

    axes[1].imshow(overlay)
    axes[1].set_title(f"Masks + Boxes ({len(target['boxes'])} instances)", color="black", fontsize=13)
    plt.tight_layout()
    plt.show()

# Show 3 random samples
for i in random.sample(range(len(_ds)), min(3, len(_ds))):
    show_sample(_ds, i)

# ────────────────────────────────────────────────────────────────────────────────────────
# # Data augmentation
# 
# Se aplica en línea y solo al conjunto de entrenamiento de cada grupo. Validación y test van sin aumentar.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Visualización
# ────────────────────────────────────────────────────────────────────────────────────────

_tr_ids, _ = fold_split(FOLDS, 0)
aug_ds = SharkDataset(CFG["master_dir"], ids=_tr_ids, coco=MASTER_COCO,
                      transforms=get_transforms(augment=True))
raw_ds = SharkDataset(CFG["master_dir"], ids=_tr_ids, coco=MASTER_COCO,
                      transforms=get_transforms(augment=False))

def overlay_masks_and_boxes(img_np, target, alpha=0.4):
    """Dibuja máscaras coloreadas + bboxes sobre img_np (H,W,3) float [0,1])."""
    vis = (img_np * 255).astype(np.uint8).copy()
    PALETTE = [
        (255, 56,  56 ),
        (56,  255, 100),
        (56,  100, 255),
        (255, 200, 56 ),
        (200, 56,  255),
    ]
    for i, (box, mask) in enumerate(zip(target["boxes"], target["masks"])):
        c        = PALETTE[i % len(PALETTE)]
        mask_np  = mask.numpy().astype(np.uint8)

        # Máscara coloreada
        colored          = np.zeros_like(vis)
        colored[mask_np == 1] = c
        vis = cv2.addWeighted(vis, 1.0, colored, alpha, 0)

        # Contorno de la máscara
        cnts, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, c, 2)

        # Bounding box
        x1, y1, x2, y2 = map(int, box.numpy())
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)

        # Label
        label = f"shark {i}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), c, -1)
        cv2.putText(vis, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return vis.astype(np.float32) / 255.0


def show_aug_comparison(idx=0, n_aug=4):
    def denorm(t): return t.clamp(0, 1).permute(1, 2, 0).numpy()   # ya está en [0,1]

    # ── Recoger muestras ──────────────────────────────────────────────────────
    img_raw, tgt_raw = raw_ds[idx]
    aug_samples = [aug_ds[idx] for _ in range(n_aug)]   # n_aug versiones aumentadas

    # ── Layout: fila superior = imagen sola, fila inferior = con anotaciones ──
    n_cols = n_aug + 1
    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))
    fig.patch.set_facecolor("white")
    for row in axes:
        for ax in row:
            ax.set_facecolor("white")
            ax.axis("off")

    # Títulos de filas
    axes[0][0].set_ylabel("Imagen", color="black", fontsize=11, labelpad=8)
    axes[1][0].set_ylabel("+ Mask & BBox", color="black", fontsize=11, labelpad=8)

    # ── Columna 0: original ───────────────────────────────────────────────────
    raw_np = denorm(img_raw)
    axes[0][0].imshow(raw_np)
    axes[0][0].set_title("Original", color="black", fontsize=12, pad=6)
    axes[1][0].imshow(overlay_masks_and_boxes(raw_np, tgt_raw))
    axes[1][0].set_title(f"({len(tgt_raw['boxes'])} inst.)", color="#555555", fontsize=10)

    # ── Columnas 1…n_aug: versiones aumentadas ────────────────────────────────
    for i, (img_aug, tgt_aug) in enumerate(aug_samples, start=1):
        aug_np = denorm(img_aug)
        axes[0][i].imshow(aug_np)
        axes[0][i].set_title(f"Aug {i}", color="black", fontsize=12, pad=6)
        axes[1][i].imshow(overlay_masks_and_boxes(aug_np, tgt_aug))
        axes[1][i].set_title(f"({len(tgt_aug['boxes'])} inst.)", color="#555555", fontsize=10)

    plt.suptitle("Data Augmentation — Imagen  /  Máscaras + BBoxes",
                 color="black", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()


# ── Mostrar varios índices ────────────────────────────────────────────────────
for sample_idx in random.sample(range(len(raw_ds)), min(3, len(raw_ds))):
    print(f"Sample idx={sample_idx}")
    show_aug_comparison(idx=sample_idx, n_aug=4)
