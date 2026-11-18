# ════════════════════════════════════════════════════════════════════════════
#  Valores derivados de CFG
#  Listas de profesores y estudiantes, semillas y dispositivo. Se ejecuta DESPUÉS de configs/local.py.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

# Combinaciones del experimento
CONTROL       = "sin_kd"         # "profesor" ficticio de la condición sin destilación
TEACHER_NAMES = list(CFG["teacher_names"]) + (["ensemble"] if CFG["include_ensemble"] else [])
KD_SOURCES    = TEACHER_NAMES + ([CONTROL] if CFG["include_control"] else [])
STUDENT_NAMES = list(CFG["student_names"])
STUDENT_LABEL = {"mbv3": "Mask R-CNN MobileNetV3-FPN", "r18": "Mask R-CNN ResNet-18-FPN",
                 # Arquitecturas propias. El nombre público se cambia AQUÍ (las claves no):
                 "strip_m":   "Mask R-CNN TiraNet-M-FPN",
                 "pi_t":      "Mask R-CNN ParcialNet-T-FPN",
                 "pi_t_lite": "Mask R-CNN ParcialNet-T-FPN-128 (perfil Raspberry Pi)"}
N_COMBOS = len(STUDENT_NAMES) * len(KD_SOURCES)
N_RUNS   = N_COMBOS * CFG["n_folds"]
N_EPOCHS_STUDENT  = sum(p["epochs"] for p in CFG["student_phases"])
# Unidad de comparación: la ARQUITECTURA (estudiante ← profesor, o estudiante sin profesor) en
# su época representativa, descrita por un vector de n_folds valores de validación (uno por video)
N_ARCH = N_COMBOS


def set_seed(seed: int, deterministic: bool = None):
    if deterministic is None:
        deterministic = CFG.get("deterministic", True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)


def seed_worker(worker_id):
    ws = torch.initial_seed() % 2**32
    np.random.seed(ws); random.seed(ws)


def make_generator(seed: int):
    g = torch.Generator(); g.manual_seed(seed); return g


set_seed(CFG["seed"])
DEVICE = torch.device(CFG["device"])
Path(CFG["output_dir"]).mkdir(exist_ok=True)

print(f"Device: {CFG['device']}   Torch: {torch.__version__}   torchvision: {torchvision.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}  "
          f"({torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GiB)")
_n_t = len(CFG["teacher_names"]) * (CFG["n_folds"] if CFG["teacher_per_fold"] else 1)
print(f"\nValidación cruzada: {CFG['n_folds']} grupos, un video por grupo (leave-one-video-out)")
print(f"Profesores : {len(CFG['teacher_names'])} arquitecturas × "
      f"{CFG['n_folds'] if CFG['teacher_per_fold'] else 1} = {_n_t} afinados "
      f"({'uno por grupo, sin ver el video de validación' if CFG['teacher_per_fold'] else 'sobre TODO el pool'}; "
      f"pesos de la {'última época' if CFG['teacher_checkpoint'] == 'last' else 'mejor época'})")
print(f"Estudiantes: {len(STUDENT_NAMES)} × ({len(TEACHER_NAMES)} profesores"
      f"{' + 1 control sin destilación' if CFG['include_control'] else ''}) × {CFG['n_folds']} grupos "
      f"= {N_RUNS} corridas de {N_EPOCHS_STUDENT} épocas (early stopping "
      f"{'ACTIVO' if CFG['early_stop']['enabled'] else 'desactivado'})")
print(f"\nSelección (solo validación): {N_ARCH} arquitecturas, cada una con {CFG['n_folds']} valores "
      f"(uno por video) en su época '{CFG['selection']['epoch_rule']}'")
print(f"  · pivote = mejor media; prueba '{CFG['selection']['test']}' contra las otras {N_ARCH-1}; "
      f"corrección {CFG['selection']['correction']}")
print(f"  · modelo final = '{CFG['selection']['final_rule']}', reentrenado con los {CFG['n_folds']} videos")
print(f"  · TEST = {CFG['holdout']['dirs']}: se evalúa UNA vez, con el modelo final"
      + (f" y las referencias {CFG['final']['references']}" if CFG['final']['references'] else ""))
