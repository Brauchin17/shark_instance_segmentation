# ════════════════════════════════════════════════════════════════════════════
#  Datos
#  Nombres de archivo → video, dataset maestro, particiones por video, Dataset, loaders y aumentos.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

# Rutas reales de las anotaciones y conteo por video (antes de construir nada).
_FRAME_RE = re.compile(
    r"^(?P<video>.+?)_(?P<frame>\d{3,6})(?:_f\d+)?(?:_(?:jpg|jpeg|png))?"
    r"(?:\.rf\.[0-9A-Za-z]+)?\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)

def video_id_from_filename(file_name: str) -> str:
    """'JRG_1750_0018_jpg.rf.AYIT42Bz.jpg' → 'JRG_1750'. Si el nombre no sigue el patrón
    video_NNNN, la imagen queda como su propio 'video' (y luego se excluye por tamaño)."""
    m = _FRAME_RE.match(Path(file_name).name)
    return m.group("video") if m else Path(file_name).stem

def frame_index_from_filename(file_name: str) -> int:
    m = _FRAME_RE.match(Path(file_name).name)
    return int(m.group("frame")) if m else 0

def coco_dirs(roots):
    return sorted({str(p.parent) for r in roots for p in Path(r).rglob("_annotations.coco.json")})


def find_roboflow_dirs(raw_dirs):
    """Carpetas con `_annotations.coco.json` DENTRO de las rutas dadas (no se busca fuera:
    así el video de test nunca puede colarse en el pool)."""
    found = coco_dirs(raw_dirs)
    if not found:
        raise FileNotFoundError(f"No hay _annotations.coco.json bajo {list(raw_dirs)} "
                                f"(cwd={Path.cwd()}). Ejecuta la celda de descarga.")
    return [Path(d) for d in found]


def build_master_dataset(raw_dirs, master_dir, holdout_dirs):
    """Unifica TODAS las carpetas de Roboflow en un único dataset COCO.
    Las imágenes de `holdout_dirs` se marcan con "holdout": true (TEST); el resto es el
    POOL de validación cruzada. Cada imagen guarda su `video` y su `frame`."""
    master = Path(master_dir)
    jpath = master / "_annotations.coco.json"
    if jpath.exists():
        print(f"Dataset maestro ya existe en {master}. Se reutiliza.")
        return str(master)

    dirs  = [(d, False) for d in find_roboflow_dirs(raw_dirs)]
    dirs += [(d, True)  for d in find_roboflow_dirs(holdout_dirs)]

    master.mkdir(parents=True, exist_ok=True)
    images, annotations, categories = [], [], None
    next_img = next_ann = 1
    for d, is_holdout in dirs:
        data = json.load(open(Path(d) / "_annotations.coco.json"))
        usados = {a["category_id"] for a in data["annotations"]}
        cats = [c for c in data["categories"] if c["id"] in usados]
        for c in cats:
            c["supercategory"] = "none"
        categories = categories or cats
        anns_by_img = defaultdict(list)
        for a in data["annotations"]:
            anns_by_img[a["image_id"]].append(a)
        for img in data["images"]:
            new = dict(img); new["id"] = next_img
            src = Path(d) / img["file_name"]
            dst = master / f"{next_img:06d}_{img['file_name']}"
            if not dst.exists():
                shutil.copy(src, dst)
            new["file_name"] = dst.name
            new["source_file"] = img["file_name"]
            new["video"]   = video_id_from_filename(img["file_name"])
            new["frame"]   = frame_index_from_filename(img["file_name"])
            new["holdout"] = bool(is_holdout)
            images.append(new)
            for a in anns_by_img[img["id"]]:
                na = dict(a); na["id"] = next_ann; na["image_id"] = next_img
                annotations.append(na); next_ann += 1
            next_img += 1

    json.dump({"images": images, "annotations": annotations, "categories": categories},
              open(jpath, "w"))
    print(f"Dataset maestro: {len(images)} imágenes, {len(annotations)} anotaciones, "
          f"{len({im['video'] for im in images})} nombres de video → {master}")
    return str(master)


def make_partitions(master_dir, n_folds, min_images):
    """
    Particiones del experimento, todas por VIDEO COMPLETO:
      · TEST   = imágenes de las carpetas de hold-out (video(s) aparte);
      · CV     = un video del pool por grupo (leave-one-video-out);
      · fuera  = videos del pool con menos de `min_images` imágenes (frames sueltos cuyo
                 video de origen no se puede identificar: no se puede garantizar que no
                 pertenezcan a un video de otro grupo o del test).
    No hay respaldo "por imagen": si los videos no alcanzan para n_folds, se detiene.
    Devuelve (folds, fold_videos, holdout_ids, excluded_ids).
    """
    data = json.load(open(Path(master_dir) / "_annotations.coco.json"))
    ho = sorted(im["id"] for im in data["images"] if im.get("holdout"))
    if not ho:
        raise ValueError("El test está vacío: revisa CFG['holdout']['dirs'].")
    by_video = defaultdict(list)
    for im in data["images"]:
        if not im.get("holdout"):
            by_video[im["video"]].append(im["id"])
    excluded = sorted(i for v, ids in by_video.items() if len(ids) < min_images for i in ids)
    videos   = {v: sorted(ids) for v, ids in by_video.items() if len(ids) >= min_images}
    if len(videos) != n_folds:
        raise ValueError(
            f"El pool tiene {len(videos)} videos con al menos {min_images} imágenes "
            f"({sorted(videos)}) y CFG['n_folds'] = {n_folds}. Con un video por grupo deben "
            f"coincidir: pon CFG['n_folds'] = {len(videos)} y vuelve a ejecutar desde la celda de "
            f"configuración.")
    orden = sorted(videos, key=lambda v: (-len(videos[v]), v))         # grupo 0 = video más grande
    folds = [videos[v] for v in orden]
    return folds, orden, ho, excluded


def fold_split(folds, k):
    """val = grupo k (un video) · train = los otros n-1 videos. El TEST es común a todos
    y ningún modelo lo ve al entrenar ni al seleccionar. Con k == "all" el entrenamiento
    usa el POOL completo (modelo final) y 'val' es el grupo 0, que entonces está dentro
    del entrenamiento: solo sirve como curva de diagnóstico."""
    n = len(folds)
    if k == "all":
        return [i for f in folds for i in f], list(folds[0])
    val_ids   = list(folds[k])
    train_ids = [i for j in range(n) if j != k for i in folds[j]]
    return train_ids, val_ids


def cv_groups_table(master_dir, folds, fold_videos, holdout_ids, excluded_ids):
    """Tabla del diseño: qué video y cuántas imágenes/instancias tiene cada grupo,
    con cuánto se entrena cuando ese grupo es la validación, y el test."""
    data = json.load(open(Path(master_dir) / "_annotations.coco.json"))
    n_inst = Counter(a["image_id"] for a in data["annotations"])
    video_of = {im["id"]: im["video"] for im in data["images"]}
    tot_img  = sum(len(f) for f in folds)
    tot_inst = sum(n_inst[i] for f in folds for i in f)
    filas = []
    for k, (f, v) in enumerate(zip(folds, fold_videos)):
        ni = sum(n_inst[i] for i in f)
        filas.append({"Grupo": k, "Video (validación)": v, "Imágenes": len(f),
                      "% imágenes": round(100 * len(f) / tot_img, 1),
                      "Instancias": ni, "% instancias": round(100 * ni / tot_inst, 1),
                      "Inst./imagen": round(ni / len(f), 1),
                      "Imágenes de entrenamiento": tot_img - len(f),
                      "Instancias de entrenamiento": tot_inst - ni})
    filas.append({"Grupo": "CV", "Video (validación)": f"{len(folds)} videos", "Imágenes": tot_img,
                  "% imágenes": 100.0, "Instancias": tot_inst, "% instancias": 100.0,
                  "Inst./imagen": round(tot_inst / tot_img, 1),
                  "Imágenes de entrenamiento": "—", "Instancias de entrenamiento": "—"})
    hi = sum(n_inst[i] for i in holdout_ids)
    filas.append({"Grupo": "TEST", "Video (validación)": ", ".join(sorted({video_of[i] for i in holdout_ids})),
                  "Imágenes": len(holdout_ids), "% imágenes": "—", "Instancias": hi,
                  "% instancias": "—", "Inst./imagen": round(hi / max(len(holdout_ids), 1), 1),
                  "Imágenes de entrenamiento": tot_img, "Instancias de entrenamiento": tot_inst})
    if excluded_ids:
        ei = sum(n_inst[i] for i in excluded_ids)
        filas.append({"Grupo": "fuera", "Video (validación)": "imágenes sueltas (sin video de origen)",
                      "Imágenes": len(excluded_ids), "% imágenes": "—", "Instancias": ei,
                      "% instancias": "—", "Inst./imagen": round(ei / len(excluded_ids), 1),
                      "Imágenes de entrenamiento": "—", "Instancias de entrenamiento": "—"})
    return pd.DataFrame(filas)


def dhash(path, size=8):
    """Hash perceptual de diferencias (64 bits): dos frames casi idénticos difieren en pocos bits."""
    g = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR), np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def near_duplicates(master_dir, ids_a, ids_b, max_hamming):
    """Pares (a, b) de imágenes casi idénticas entre dos conjuntos."""
    data = json.load(open(Path(master_dir) / "_annotations.coco.json"))
    info = {im["id"]: im for im in data["images"]}
    H = {i: dhash(Path(master_dir) / info[i]["file_name"]) for i in list(ids_a) + list(ids_b)}
    A, B = np.stack([H[i] for i in ids_a]), np.stack([H[i] for i in ids_b])
    dist = (A[:, None, :] != B[None, :, :]).sum(-1)
    return [(info[ids_a[i]]["source_file"], info[ids_b[j]]["source_file"], int(dist[i, j]))
            for i, j in zip(*np.where(dist <= max_hamming))]


class SharkDataset(Dataset):
    """
    Dataset COCO. `ids` permite restringirlo a un subconjunto de imágenes
    (un fold), sin duplicar archivos en disco.
    """
    def __init__(self, root: str, ids=None, transforms=None, coco=None):
        self.root = Path(root)
        self.transforms = transforms
        self.coco = coco if coco is not None else COCO(str(self.root / "_annotations.coco.json"))
        self.ids = list(sorted(self.coco.imgs.keys())) if ids is None else list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id   = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img      = Image.open(str(self.root / img_info["file_name"])).convert("RGB")

        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))
        boxes, masks, labels = [], [], []
        for ann in anns:
            if ann.get("iscrowd", 0): continue
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w <= 0 or h <= 0: continue
            boxes.append([x, y, x + w, y + h])
            masks.append(torch.as_tensor(self.coco.annToMask(ann), dtype=torch.uint8))
            labels.append(ann["category_id"])

        if len(boxes) == 0:
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            masks  = torch.zeros((0, img.size[1], img.size[0]), dtype=torch.uint8)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes  = torch.as_tensor(boxes, dtype=torch.float32)
            masks  = torch.stack(masks)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        area     = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd  = torch.zeros((len(labels),), dtype=torch.int64)
        target   = dict(boxes=boxes, masks=masks, labels=labels,
                        image_id=torch.tensor([img_id]), area=area, iscrowd=iscrowd)

        if self.transforms:
            img, target = self.transforms(img, target)
        return img, target


def collate_fn(batch):
    """Transforma listas individuales en un batch."""
    return tuple(zip(*batch))


def make_fold_loaders(cfg, fold, seed=0, augment_train=True):
    """DataLoaders del grupo: train (con augmentation) / val / test.
    val = el video del grupo; test = el video aparte, el mismo para todos los grupos.
    fold == "all" → train = los n_folds videos juntos (modelo final y su profesor); su
    'val' es el grupo 0, que entonces está dentro del entrenamiento (solo diagnóstico)."""
    tr_ids, va_ids = fold_split(FOLDS, fold)
    te_ids = list(HOLDOUT_IDS)
    tfm = lambda aug: get_transforms(aug, cfg["image_size"])
    mk  = lambda ids, aug: SharkDataset(cfg["master_dir"], ids=ids,
                                        transforms=tfm(aug), coco=MASTER_COCO)
    common = dict(num_workers=cfg["num_workers"], collate_fn=collate_fn,
                  pin_memory=True, worker_init_fn=seed_worker)
    train_loader = DataLoader(mk(tr_ids, augment_train), batch_size=cfg["batch_size"],
                              shuffle=True, drop_last=False,
                              generator=make_generator(seed + 1000 * (fold if isinstance(fold, int) else cfg["n_folds"])),
                              **common)
    val_loader   = DataLoader(mk(va_ids, False), batch_size=cfg["batch_size"], shuffle=False, **common)
    test_loader  = DataLoader(mk(te_ids, False), batch_size=cfg["batch_size"], shuffle=False, **common)
    return train_loader, val_loader, test_loader


def get_transforms(augment: bool, image_size: int = 640):
  """
    Crea una función de transformación que redimensiona y, opcionalmente,
    aplica aumentos aleatorios a una imagen y sus etiquetas (objetivos).
  """
  def transform(img: Image.Image, target: dict):
        orig_w, orig_h = img.size #ancho y alto origina
        img = TF.resize(img, [image_size, image_size]) # Escalar imagen a lo deseado
        # Redimensionar mascaras
        if len(target["masks"]) > 0:
            target["masks"] = torch.stack([
                # --- FIX AQUÍ: Aplicar umbral para mantener la máscara binaria ---
                (TF.resize(m.unsqueeze(0), [image_size, image_size],
                           interpolation=TF.InterpolationMode.NEAREST).squeeze(0) > 0.5).to(torch.uint8)
                for m in target["masks"]
            ])

        # Redimensionar bbox
        if len(target["boxes"]) > 0:
            sx = image_size / orig_w
            sy = image_size / orig_h
            boxes = target["boxes"].clone().float()
            boxes[:, [0, 2]] *= sx   # x1, x2
            boxes[:, [1, 3]] *= sy   # y1, y2
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, image_size)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, image_size)
            target["boxes"] = boxes
            # --- FIX AQUÍ: Recalcular el área con las nuevas dimensiones ---
            target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        # AUGMENTATION #
        if augment:
            # Horizontal flip (p = 0.5)
            if random.random() < 0.5:
                img = TF.hflip(img)
                if len(target["masks"]) > 0:
                    target["masks"] = torch.stack([TF.hflip(m) for m in target["masks"]])
                if len(target["boxes"]) > 0:
                    w = img.width
                    b = target["boxes"].clone()
                    b[:, [0,2]] = w - b[:, [2,0]]
                    target["boxes"] = b

            # Verical flip (p = 0.3)
            if random.random() < 0.3:
                img = TF.vflip(img)
                if len(target["masks"]) > 0:
                    target["masks"] = torch.stack([TF.vflip(m) for m in target["masks"]])
                if len(target["boxes"]) > 0:
                    h = img.height
                    b = target["boxes"].clone()
                    b[:, [1,3]] = h - b[:, [3,1]]
                    target["boxes"] = b


            if random.random() < 0.5: # Brillo
                img = TF.adjust_brightness(img, random.uniform(0.6, 1.4))
            if random.random() < 0.5: # Contraste
                img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))
            if random.random() < 0.4: # Saturacion
                img = TF.adjust_saturation(img, random.uniform(0.7, 1.3))
            if random.random() < 0.3: # Tono
                img = TF.adjust_hue(img, random.uniform(-0.1, 0.1))
            if random.random() < 0.2: # Desenfoque
                img = TF.gaussian_blur(img, random.choice([3, 5]))
            if random.random() < 0.3:  # Rotation
              angle = random.uniform(-15, 15)
              img = TF.rotate(img, angle)
              # Rotar mascaras
              if len(target["masks"]) > 0:
                  rotated_masks = torch.stack([
                      TF.rotate(m.unsqueeze(0), angle).squeeze(0)
                      for m in target["masks"]
                  ])
                  target["masks"] = rotated_masks

                  # Recalcular bbox desde las mask rotadas
                  new_boxes = []
                  valid_idx = []
                  for i, mask in enumerate(rotated_masks):
                      ys, xs = torch.where(mask > 0)
                      if len(xs) == 0 or len(ys) == 0:
                          # La rotación puede sacar la instancia del frame
                          continue
                      x1, x2 = xs.min().float(), xs.max().float()
                      y1, y2 = ys.min().float(), ys.max().float()
                      # Filtrar boxes degeneradas
                      if x2 - x1 < 1 or y2 - y1 < 1:
                          continue
                      new_boxes.append([x1, y1, x2, y2])
                      valid_idx.append(i)

                  if len(new_boxes) > 0:
                      target["boxes"]  = torch.tensor(new_boxes, dtype=torch.float32)
                      target["masks"]  = rotated_masks[valid_idx]
                      target["labels"] = target["labels"][valid_idx]
                      target["area"]   = (target["boxes"][:, 3] - target["boxes"][:, 1]) * \
                                        (target["boxes"][:, 2] - target["boxes"][:, 0])
                  else:
                      # Ninguna instancia sobrevivió la rotación
                      target["boxes"]  = torch.zeros((0, 4), dtype=torch.float32)
                      target["masks"]  = torch.zeros((0, *rotated_masks.shape[1:]), dtype=torch.uint8)
                      target["labels"] = torch.zeros((0,), dtype=torch.int64)
                      target["area"]   = torch.zeros((0,), dtype=torch.float32)



        # Convertir a tensor en [0,1]. NO se normaliza con ImageNet: los modelos de
        # detección de torchvision lo hacen internamente (GeneralizedRCNNTransform);
        # normalizar aquí producía una doble normalización.
        img = TF.to_tensor(img)
        return img, target
  return transform
