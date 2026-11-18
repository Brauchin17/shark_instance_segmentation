# -*- coding: utf-8 -*-
"""Generado desde notebooks/03_entrenamiento.ipynb — mismo contenido, para ejecutar en un servidor:
    python -u scripts/03_entrenamiento.py > 03_entrenamiento.log 2>&1
"""
import matplotlib
matplotlib.use("Agg")


# ────────────────────────────────────────────────────────────────────────────────────────
# # 03 · Entrenamiento: profesores por grupo y validación cruzada
# 
# Ejecuta la parte costosa del experimento, **solo con validación**:
# 
# 1. Afina los 6 profesores, **uno por grupo** (42 afinados): el profesor del grupo *k* no ve el video *k*.
# 2. Entrena los 4 estudiantes con cada profesor y sin profesor (control), en los 7 grupos: **196 corridas**.
# 
# Todo es reanudable: las corridas terminadas se saltan y una corrida interrumpida continúa desde su último punto guardado. En un servidor conviene lanzar `scripts/03_entrenamiento.py`.
# 
# El video de test no se evalúa en este paso.
# ────────────────────────────────────────────────────────────────────────────────────────

# !nvidia-smi

import os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # ← GPU a usar (antes de cargar torch)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") # entrenamiento determinista
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import shark_kd

shark_kd.preparar(globals(), "entrenamiento")

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Condiciones del experimento
# 
# Tabla generada desde `CFG`: lo que aquí se lee es exactamente lo que se ejecuta.
# ────────────────────────────────────────────────────────────────────────────────────────

def conditions_table(cfg=CFG) -> pd.DataFrame:
    """Tabla de condiciones del experimento, generada desde CFG para que lo
    documentado y lo ejecutado no puedan divergir."""
    es, nms, kd, sel = cfg["early_stop"], cfg["nms"], cfg["kd"], cfg["selection"]
    ck, rf, fin = cfg["checkpoint"], cfg["roboflow"], cfg["final"]
    sp, tp = cfg["student_phases"], cfg["teacher_phases"]
    n = cfg["n_folds"]
    def fases(ph):
        partes = []
        for f in ph:
            t = f"{f['name']}: {f['epochs']} ép., {f['optim'].upper()} lr={f['lr']:g}"
            if f.get("freeze_backbone"): t += ", backbone congelado"
            if f.get("warmup"):          t += f", warmup {f['warmup']} ép."
            partes.append(t)
        return " → ".join(partes)

    filas = [
        ("Datos", "Pool (validación cruzada)",
         f"Roboflow {rf['workspace']}/{rf['pool']['project']} versión {rf['pool']['version']}"),
        ("Datos", "Test", f"Roboflow {rf['workspace']}/{rf['test']['project']} versión {rf['test']['version']} "
                          f"(video aparte)"),
        ("Datos", "Tamaño de imagen", f"{cfg['image_size']}×{cfg['image_size']} px"),
        ("Datos", "Clases", f"{cfg['num_classes']} (fondo + tiburón)"),
        ("Datos", "Batch size", cfg["batch_size"]),
        ("Datos", "Data augmentation",
         "solo en entrenamiento, en línea: flip H (p=0.5), flip V (p=0.3), brillo/contraste/"
         "saturación/tono, desenfoque gaussiano (p=0.2), rotación ±15° (p=0.3)"),

        ("Validación", "Esquema", f"validación cruzada de {n} grupos dejando un video fuera"),
        ("Validación", "Agrupación", "por video completo: ningún video aparece en dos particiones"),
        ("Validación", "Particiones por grupo", f"val = 1 video · train = los otros {n-1} videos"),
        ("Validación", "Imágenes excluidas",
         f"videos con menos de {cfg['cv_min_images']} imágenes (frames sueltos sin video de origen)"),
        ("Validación", "Test", f"video(s) aparte en {cfg['holdout']['dirs']}; no participa en ninguna decisión"),
        ("Validación", "Uso del test", "una sola evaluación: el modelo final y las referencias declaradas"),

        ("Profesores", "Modelos", ", ".join(TEACHER_NAMES)),
        ("Profesores", "Inicialización", "pesos pre-entrenados (ver tabla de profesores)"),
        ("Profesores", "Fine-tuning", fases(tp)),
        ("Profesores", "Weight decay", cfg["teacher_weight_decay"]),
        ("Profesores", "Datos de afinado", f"un profesor por grupo: se afina con los mismos {n-1} videos que su "
                                           "estudiante y nunca ve el video de validación"
                                           if cfg["teacher_per_fold"]
                                           else "un afinado sobre TODO el pool (el profesor ya vio el video de validación)"),
        ("Profesores", "Pesos usados", "última época (receta fija; la validación no elige nada)"
                                       if cfg["teacher_checkpoint"] == "last" else "mejor época de validación"),

        ("Estudiantes", "Modelos", ", ".join(f"{s} ({STUDENT_LABEL.get(s, s)})" for s in STUDENT_NAMES)),
        ("Estudiantes", "Inicialización",
         "DESDE CERO — solo arquitectura, sin pesos pre-entrenados" if cfg["student_scratch"]
         else "pesos ImageNet"),
        ("Estudiantes", "Control sin destilación",
         "sí: cada estudiante se entrena también sin profesor, con la misma receta"
         if cfg["include_control"] else "no"),
        ("Estudiantes", "Normalización", cfg["student_norm"] + " (BatchNorm no es fiable desde cero)"),
        ("Estudiantes", "Entrenamiento", fases(sp)),
        ("Estudiantes", "Scheduler", f"warmup lineal + coseno hasta lr×{cfg['lr_min_ratio']:g}"),
        ("Estudiantes", "Weight decay", cfg["student_weight_decay"]),
        ("Estudiantes", "Gradient clipping", cfg["gradient_clip"]),
        ("Estudiantes", "AMP (mixed precision)", "sí" if cfg["amp"] else "no"),

        ("Early stopping", "Activo", "sí" if es["enabled"] else
         "NO — todas las corridas completan las mismas épocas"),
        ("Early stopping", "Métrica monitoreada", f"{es['monitor']} en validación ({es['mode']})"),

        ("Checkpoints", "Reanudación", f"last.pth (modelo+optimizador+scheduler) cada "
                                       f"{ck['every_epochs']} época(s)"),
        ("Checkpoints", "Estudiantes de la validación cruzada", "best.pth, mejor época de validación de cada corrida"),
        ("Checkpoints", "Profesores y modelo final", "final.pth, pesos de la última época"),

        ("Destilación", "Features", f"{kd['feat']} sobre niveles FPN {list(kd['feat_levels'])}, "
                                    f"peso {kd['feat_weight']}"),
        ("Destilación", "Salida", f"máscaras suaves (BCE){' + logits de clase (KL, T=' + str(kd['temperature']) + ')' if kd['out_cls'] else ''}, "
                                  f"peso {kd['out_weight']}"),
        ("Destilación", "ROIs destiladas", f"score ≥ {kd['teacher_score_thresh']} "
                                           f"e IoU ≥ {kd['match_gt_iou']} con una anotación real"),
        ("Destilación", "Balanceo de pérdidas", "EMA(task)/EMA(término)" if kd["balance"] else "pesos fijos"),

        ("Inferencia", "Score threshold (AP)", nms["score_thresh"]),
        ("Inferencia", "NMS (IoU)", nms["nms_thresh"]),
        ("Inferencia", "Supresión de fragmentos (IoS)", nms["ios_thresh"]),
        ("Inferencia", "Detecciones máx./imagen", nms["detections_per_img"]),
        ("Inferencia", "Threshold operativo P/R/F1",
         f"{nms['prf_thresh']} durante el entrenamiento; el del modelo final se elige en validación "
         f"(máximo F1 sobre {cfg['threshold_grid']})"),

        ("Métricas", "Por época (validación)",
         "mask AP, AP50, AP75, AP_S/M/L · bbox AP, AP50, AP75, AP_S/M/L · P, R, F1, mIoU"),
        ("Métricas", "Por época (entrenamiento)",
         "task loss y sus componentes + pérdidas de destilación (features, máscara, clase)"),
        ("Métricas", "En test", f"las mismas, con IC 95 % por bootstrap de bloques de "
                                f"{fin['bootstrap']['block']} frames ({fin['bootstrap']['n']} remuestreos)"),

        ("Selección", "Unidad de comparación",
         f"la ARQUITECTURA (estudiante ← profesor, o estudiante sin profesor): {N_ARCH} arquitecturas"),
        ("Selección", "Época representativa",
         {"best_single": "la del mejor grupo aislado",
          "best_mean":   f"la de mejor media entre los {n} videos"}[sel["epoch_rule"]]),
        ("Selección", "Valor de cada arquitectura",
         f"media ± DE de {sel['metric']} de validación en esa época sobre los {n} videos"),
        ("Selección", "Pivote", "arquitectura con la mejor media"),
        ("Selección", "Pruebas reportadas",
         "Friedman global; contra el pivote: rangos de Friedman, Wilcoxon pareada, t pareada y "
         "Mann-Whitney (no pareada), todas con Holm"),
        ("Selección", "Prueba que decide", sel["test"]),
        ("Selección", "Corrección", f"{sel['correction']} sobre {N_ARCH-1} comparaciones, α = {sel['alpha']}"),
        ("Selección", "Diferencias reportadas",
         "Δ frente al pivote video a video: media, DE, IC 95 %, mínimo, máximo y nº de videos ganados"),
        ("Selección", "Modelo final",
         {"pivot": "el pivote", "parsimony": "la arquitectura más liviana entre las que no se distinguen "
                                             "del pivote"}[sel["final_rule"]]
         + f", reentrenado con los {n} videos hasta su época representativa"),
        ("Selección", "Referencias en test", ", ".join(fin["references"]) or "ninguna"),

        ("Cómputo", "Corridas de estudiante",
         f"{len(STUDENT_NAMES)} × {len(KD_SOURCES)} × {n} = {N_RUNS}"),
        ("Cómputo", "Afinados de profesor",
         len(cfg["teacher_names"]) * (n if cfg["teacher_per_fold"] else 1)),
        ("Cómputo", "Semilla", f"{cfg['seed']} (una sola semilla por corrida)"),
        ("Cómputo", "Determinismo de kernels", "sí" if cfg["deterministic"] else "no (solo semillas)"),
        ("Cómputo", "Reanudación", "por época (history.json + last.pth en cada época)"),
    ]
    return pd.DataFrame(filas, columns=["Bloque", "Condición", "Valor"])


COND_DF = conditions_table()
try:
    from IPython.display import display, Markdown
    display(Markdown("### Condiciones del experimento"))
    display(COND_DF.style.hide(axis="index").set_properties(**{"text-align": "left"}))
except Exception:
    print(COND_DF.to_string(index=False))

Path(CFG["output_dir"]).mkdir(exist_ok=True)
COND_DF.to_csv(f"{CFG['output_dir']}/condiciones_experimento.csv", index=False)
json.dump(CFG, open(f"{CFG['output_dir']}/config.json", "w"), indent=2, default=str)

# ────────────────────────────────────────────────────────────────────────────────────────
# # Modelos
# 
# **Profesores (6):** Mask R-CNN con distintos backbones, todos con FPN de 256 canales, lo que
# permite destilar tanto características como salidas con un único esquema.
# 
# **Estudiantes (4):** dos de referencia (MobileNetV3-FPN y ResNet-18-FPN) y dos propios (sección
# 4.0). Todos se instancian **sin pesos**; solo se usa la arquitectura. Como entrenar desde cero con
# lotes pequeños hace inservible a BatchNorm (y `FrozenBatchNorm` congelaría estadísticas
# aleatorias), todos usan **GroupNorm**. Comparten FPN de 256 canales, RPN y cabezas: lo único que
# cambia entre estudiantes es el cuerpo.
# 
# **Control:** los mismos estudiantes, con la misma receta y **sin profesor** (`sin_kd`). No es un
# modelo distinto, es la condición de referencia.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Estudiantes propios: TiraNet-M y ParcialNet-T
# 
# Dos cuerpos diseñados para este trabajo, con la misma interfaz que los de referencia (4 etapas → FPN-256 → cabezas de Mask R-CNN). **Están armados con componentes publicados**, y eso hay que decirlo en el documento: lo propio es la combinación y el dimensionamiento, no los bloques.
# 
# | | TiraNet-M (`strip_m`) | ParcialNet-T (`pi_t`) |
# |---|---|---|
# | Papel | CNN moderna de núcleo grande; tamaño de ResNet-18 | Cuerpo muy liviano para CPU ARM (Raspberry Pi) |
# | Bloque | depthwise 7×7 + rama "tira" 1×11 → 11×1 sumada como residuo, GroupNorm, cuello invertido ×4, GELU, LayerScale | conv 3×3 sobre 1/4 de los canales + dos 1×1 (×2), GroupNorm, ReLU |
# | Anchos / profundidades | [64, 128, 256, 512] / [2, 2, 6, 2] | [32, 64, 128, 256] / [1, 2, 4, 2] |
# | Reducción de resolución | GroupNorm → conv 3×3 stride 2 | space-to-depth 2×2 + 1×1 |
# | Extra | — | contexto de tira 1×11 → 11×1 con compuerta de canal en las etapas 3 y 4 |
# 
# **Antecedentes que deben citarse**
# 
# * **Convoluciones "tira" tras un depthwise cuadrado:** SegNeXt (Guo et al., 2022) y, sobre todo, **Strip R-CNN (Yuan et al., 2025), cuyo backbone se llama StripNet** y usa la misma idea central. Por eso este estudiante no se llama "StripNet".
# * **Bloque parcial:** es el bloque de **FasterNet** (Chen et al., 2023) con otra normalización e inicialización. No es una aportación propia.
# * **Bloque tipo ConvNeXt y LayerScale:** Liu et al. (2022); Touvron et al. (2021).
# * **Space-to-depth:** Sunkara y Luo (2022). **Compuerta eSE:** Lee y Park (2020). **GroupNorm:** Wu y He (2018).
# 
# Los nombres se cambian en `STUDENT_LABEL` (celda de configuración). `pi_t_lite` es un perfil de despliegue con FPN de 128 canales; está disponible pero no entra en el experimento.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Tablas de modelos
# ────────────────────────────────────────────────────────────────────────────────────────

def teacher_table() -> pd.DataFrame:
    """Profesores: nombre, backbone y con qué fueron PRE-ENTRENADOS (antes del fine-tuning)."""
    filas = []
    for name in CFG["teacher_names"]:
        _, backbone, pretrain, papel = TEACHER_ZOO[name]
        m = build_teacher(name, CFG["num_classes"], CFG["image_size"])
        filas.append({"Profesor": name, "Backbone": backbone,
                      "Pre-entrenado en": pretrain, "Papel en el diseño": papel,
                      "Parámetros (M)": round(count_params(m)[0] / 1e6, 1)})
        del m; gc.collect()
    if CFG["include_ensemble"]:
        filas.append({"Profesor": "ensemble", "Backbone": "fusión de los 3 mejores en validación",
                      "Pre-entrenado en": "—(derivado)", "Papel en el diseño": "¿varios profesores > el mejor?",
                      "Parámetros (M)": None})
    return pd.DataFrame(filas)


def student_table() -> pd.DataFrame:
    """Estudiantes: se instancian SIN pesos (solo arquitectura)."""
    filas = []
    for name in STUDENT_NAMES:
        m = STUDENTS[name](CFG["num_classes"], CFG["image_size"])
        n_gn = sum(1 for _ in m.modules() if isinstance(_, nn.GroupNorm))
        n_bn = sum(1 for _ in m.modules() if isinstance(_, nn.BatchNorm2d))
        filas.append({"Estudiante": name, "Arquitectura": STUDENT_LABEL[name],
                      "Inicialización": "aleatoria (desde cero)" if CFG["student_scratch"] else "ImageNet",
                      "Normalización": f"GroupNorm×{n_gn}" + (f" / BatchNorm×{n_bn}" if n_bn else ""),
                      "Parámetros (M)": round(count_params(m)[0] / 1e6, 1)})
        del m; gc.collect()
    return pd.DataFrame(filas)


TEACHER_DF, STUDENT_DF = teacher_table(), student_table()
try:
    from IPython.display import display, Markdown
    display(Markdown("### Profesores y su pre-entrenamiento (antes del fine-tuning)"))
    display(TEACHER_DF.style.hide(axis="index"))
    display(Markdown("### Estudiantes (solo arquitectura: sin pesos pre-entrenados)"))
    display(STUDENT_DF.style.hide(axis="index"))
except Exception:
    print(TEACHER_DF.to_string(index=False)); print(); print(STUDENT_DF.to_string(index=False))

TEACHER_DF.to_csv(f"{CFG['output_dir']}/tabla_profesores.csv", index=False)
STUDENT_DF.to_csv(f"{CFG['output_dir']}/tabla_estudiantes.csv", index=False)

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Interfaz común de profesores (`TeacherWrapper`)
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# # Destilación multi-nivel
# 
# $$\mathcal{L} = \mathcal{L}_{task} + w_f\,\beta_f\,\mathcal{L}_{feat}
# + w_o\,\beta_o\,(\mathcal{L}_{mask} + \mathcal{L}_{cls})$$
# 
# * $\mathcal{L}_{feat}$: **PKD** (correlación de Pearson por canal) entre niveles de la FPN.
# * $\mathcal{L}_{mask}$: BCE entre los logits de máscara del estudiante sobre las **ROIs del
#   profesor** y la máscara suave del profesor recortada con `roi_align`.
# * $\mathcal{L}_{cls}$: KL con temperatura entre las distribuciones de clase.
# * $\beta$: balanceo automático EMA(task)/EMA(término), para que ningún término domine.
# * Solo se destilan ROIs del profesor con score ≥ 0.5 **e** IoU ≥ 0.5 con una anotación real.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# # Métricas y supresión de fragmentos
# 
# Se registran **todas** las métricas en cada evaluación: mask/bbox AP, AP50, AP75 y AP por tamaño
# (S/M/L), más precisión, recall, F1 y mIoU al threshold operativo.
# 
# El **NMS** no elimina dos detecciones parciales del mismo tiburón, porque su IoU entre sí es bajo.
# Se añade una supresión por **IoS** (intersección sobre el área menor), aplicada por igual a
# profesores y estudiantes.
# 
# Al final de la celda están las funciones del **intervalo de confianza en test**: un bootstrap por
# bloques de frames consecutivos. Los frames vecinos de un video se parecen mucho, así que
# remuestrear frames sueltos daría intervalos demasiado estrechos.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# # Entrenamiento (reanudación por época)
# 
# `train_run` entrena un modelo en un grupo y escribe, **en cada época**:
# 
# * `history.json` — todas las métricas de validación de esa época (la materia prima de la selección);
# * `best.pth` — mejor checkpoint de validación hasta el momento (estudiantes de la validación cruzada);
# * `last.pth` — modelo + optimizador + scheduler, para **reanudar**.
# 
# Los profesores y el modelo final usan `final_ckpt="last"`: se quedan con los pesos de la **última
# época** (`final.pth`), sin que la validación elija nada.
# 
# Si la corrida se corta —OOM, caída del servidor, kernel reiniciado— basta volver a ejecutar la
# celda: se reanuda en la época siguiente. Un corte cuesta como máximo una época. Si la corrida ya
# terminó (`done.json`), se salta. **Early stopping desactivado**: todas las corridas completan las
# 100 épocas.
# ────────────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Comprobación de reproducibilidad
# ────────────────────────────────────────────────────────────────────────────────────────

def check_reproducibility(seed=None, n_steps=2):
    """
    Entrena el estudiante n_steps pasos dos veces con la misma semilla y comprueba
    que las pérdidas coinciden. Si difieren, alguna operación no determinista
    (p.ej. roi_align backward en CUDA) está activa: con la misma semilla los resultados
    se reproducen salvo ruido numérico pequeño, pero no bit a bit.
    """
    seed = CFG["seed"] if seed is None else seed
    def _run():
        set_seed(seed)
        loader, _, _ = make_fold_loaders(CFG, 0, seed=seed)
        model = STUDENTS[STUDENT_NAMES[0]](CFG["num_classes"], CFG["image_size"]).to(DEVICE); model.train()
        opt = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
        losses = []
        for i, (images, targets) in enumerate(loader):
            if i == n_steps: break
            images = [im.to(DEVICE) for im in images]; targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values()); opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        return losses
    a, b = _run(), _run()
    same = np.allclose(a, b, rtol=0, atol=1e-6)
    print(f"Run 1: {np.round(a, 6)}\nRun 2: {np.round(b, 6)}\nReproducible bit a bit: {same}")
    return same

check_reproducibility()

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Estimación de costo
# 
# Conviene medir antes de lanzar las 196 corridas de estudiante y los 42 afinados de profesor.
# ────────────────────────────────────────────────────────────────────────────────────────

def estimate_cost(n_batches=6, student="mbv3", teacher_name=None):
    """Mide unos batches y extrapola el costo total del experimento.
    Correr ANTES de lanzar todas las corridas: si el total no cabe en el tiempo
    disponible, conviene bajar épocas o el tamaño de imagen, o reducir teacher_names
    (el número de grupos lo fijan los videos disponibles)."""
    set_seed(CFG["seed"])
    tr, va, _ = make_fold_loaders(CFG, 0, seed=CFG["seed"])
    model = STUDENTS[student](CFG["num_classes"], CFG["image_size"]).to(DEVICE)
    opt   = optim.AdamW(model.parameters(), lr=1e-4)   # (los adaptadores KD no se optimizan aquí: solo se mide tiempo)
    scaler = torch.amp.GradScaler("cuda") if (CFG["amp"] and DEVICE.type == "cuda") else None

    T = None
    if teacher_name is not None:
        T = get_teacher(teacher_name, 0)

    model.train(); t0 = time.time(); seen = 0
    hook = None
    kd = DistillationModule(CFG["kd"], CFG["num_classes"],
                            student_channels=model.backbone.out_channels).to(DEVICE) if T else None
    if T: hook = FeatureHook(); hook.register(model)
    for i, (images, targets) in enumerate(tr):
        if i >= n_batches: break
        images  = [im.to(DEVICE) for im in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
        with torch.autocast(device_type=DEVICE.type, enabled=(scaler is not None)):
            if hook: hook.clear()
            ld = model(images, targets)
            if T is not None:
                with torch.no_grad():
                    tp = T.predict(images, targets)
                    tf = T.features if T.supports_features else {}
                loss, _ = kd(model, ld, hook.features, tf, tp,
                             targets, [tuple(im.shape[-2:]) for im in images])
            else:
                loss = sum(ld.values())
        opt.zero_grad(set_to_none=True)
        (scaler.scale(loss).backward(), scaler.step(opt), scaler.update()) if scaler else \
            (loss.backward(), opt.step())
        seen += 1
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    s_per_batch = (time.time() - t0) / max(seen, 1)

    t1 = time.time(); evaluate(model_predict_fn(model), va); s_eval = time.time() - t1

    n_tr_batches = len(tr)
    ep_s   = s_per_batch * n_tr_batches + s_eval
    st_ep  = CFG["student_phases"][0]["epochs"]
    te_ep  = sum(p["epochs"] for p in CFG["teacher_phases"])
    n_teacher_runs = len(CFG["teacher_names"]) * (CFG["n_folds"] if CFG["teacher_per_fold"] else 1)

    n_final = 1 + (1 if "control" in CFG["final"]["references"] else 0)
    n_kd    = len(STUDENT_NAMES) * len(TEACHER_NAMES) * CFG["n_folds"]
    n_ctrl  = N_RUNS - n_kd

    print(f"\n{'═'*70}\n  Estimación de costo (medida en {seen} batches, grupo 0"
          f"{', con destilación' if T is not None else ', SIN destilación'})\n{'═'*70}")
    print(f"  Batches de entrenamiento por época : {n_tr_batches}")
    print(f"  Tiempo por batch                   : {s_per_batch:.2f} s")
    print(f"  Evaluación de validación           : {s_eval:.1f} s")
    print(f"  → Época completa (estudiante)      : {ep_s/60:.1f} min")
    print(f"\n  Estudiantes: {N_RUNS} corridas × {st_ep} ép. ≈ {N_RUNS*st_ep*ep_s/3600:>7.1f} h"
          f"   ({n_kd} con profesor + {n_ctrl} de control sin destilación)")
    print(f"  Profesores : {n_teacher_runs} corridas × {te_ep} ép. ≈ "
          f"{n_teacher_runs*te_ep*ep_s/3600:>7.1f} h  (los profesores son más lentos: multiplicar ×1.5-3)")
    print(f"  Fase final : {n_final} estudiante(s) + 1 profesor con todo el pool ≈ "
          f"{(n_final*st_ep + te_ep)*ep_s/3600:>7.1f} h como mucho")
    print(f"\n  El grupo 0 es el video más grande en validación, así que es el que MENOS datos de")
    print(f"  entrenamiento tiene: los demás grupos tardan algo más por época.")
    if not CFG["early_stop"]["enabled"]:
        print(f"  El early stopping está desactivado a propósito (todas las corridas completan las "
              f"{st_ep} épocas),\n  así que el total es firme, no una cota superior.")
    print("\n  Si no cabe: baja épocas o image_size, o reduce teacher_names.")
    if hook: hook.remove()
    del model, opt, T, kd; gc.collect(); torch.cuda.empty_cache()
    return {"s_per_batch": s_per_batch, "s_eval": s_eval, "epoch_s": ep_s}

# estimate_cost()                      # ← descomenta para medir antes de lanzar todo
# estimate_cost(teacher_name="r50v2")  # ← con destilación (más realista)

# ────────────────────────────────────────────────────────────────────────────────────────
# # Fine-tuning de los profesores
# 
# Los 6 profesores se afinan con **la misma receta**, **uno por grupo**: el profesor del grupo *k*
# se entrena con los mismos 6 videos que su estudiante y **no ve el video de validación**. Se usan
# los pesos de la última época, así que ese video tampoco interviene en elegir el checkpoint.
# 
# Las tablas muestran el rendimiento de cada profesor en validación (media ± DE entre videos, y
# profesor × video). **Ningún profesor se evalúa en el test** en esta etapa.
# ────────────────────────────────────────────────────────────────────────────────────────

finetune_teachers()
TEACHER_RESULTS_DF, TEACHER_BY_VIDEO_DF = teacher_results_table()
_donde = ("validación: cada profesor se evalúa en el video que NO vio" if CFG["teacher_per_fold"]
          else "⚠️ diagnóstico: con teacher_per_fold=False el 'val' del profesor está dentro de su entrenamiento")
try:
    from IPython.display import display, Markdown
    display(Markdown(f"### Profesores tras el fine-tuning ({_donde})"))
    display(TEACHER_RESULTS_DF.style.hide(axis="index"))
    if len(TEACHER_BY_VIDEO_DF):
        display(Markdown(f"### Profesor × video — {CFG['selection']['metric']} de validación"))
        display(TEACHER_BY_VIDEO_DF)
except Exception:
    print(TEACHER_RESULTS_DF.to_string(index=False)); print(); print(TEACHER_BY_VIDEO_DF.to_string())
TEACHER_RESULTS_DF.to_csv(f"{CFG['output_dir']}/tabla_profesores_validacion.csv", index=False)
TEACHER_BY_VIDEO_DF.to_csv(f"{CFG['output_dir']}/tabla_profesor_x_video.csv")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Experimento principal (solo validación)
# 
# 4 estudiantes × (6 profesores + 1 control sin destilación) × 7 grupos = **196 entrenamientos** de
# **100 épocas completas**. Lo único que varía es el profesor (o su ausencia), el estudiante y el
# grupo. El bucle recorre profesores por fuera para mantener **un solo profesor en memoria** a la vez.
# 
# De cada corrida se guardan las métricas de validación por época, `best.pth` y `last.pth`.
# **El test no se toca.**
# ────────────────────────────────────────────────────────────────────────────────────────

run_experiment()

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Siguiente paso
# 
# Con las 196 corridas terminadas, `04_seleccion.ipynb` lee `outputs/` y elige el modelo. No hace falta mantener este notebook abierto: nada de lo que sigue depende de variables en memoria.
# ────────────────────────────────────────────────────────────────────────────────────────
