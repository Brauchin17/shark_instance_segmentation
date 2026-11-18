# ════════════════════════════════════════════════════════════════════════════
#  Evaluación
#  AP de COCO, precisión/recall/F1 a un threshold, supresión de fragmentos, bootstrap por bloques.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

def suppress_fragments(pred, ios_thresh=None):
    """
    Elimina detecciones 'fragmento': cajas mayormente contenidas en otra de mayor
    score. Usa IoS = intersección / área de la caja menor, porque dos fragmentos del
    mismo tiburón (cabeza y cola) tienen IoU bajo entre sí —el NMS no los suprime—
    pero IoS alto respecto a la detección completa.
    Se aplica IGUAL a profesores y estudiantes para que la comparación sea justa.
    """
    if ios_thresh is None:
        ios_thresh = CFG["nms"]["ios_thresh"]
    boxes, scores = pred["boxes"], pred["scores"]
    n = boxes.shape[0]
    if ios_thresh is None or n <= 1:
        return pred
    order = torch.argsort(scores, descending=True)
    b     = boxes[order]
    area  = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt    = torch.max(b[:, None, :2], b[None, :, :2])
    rb    = torch.min(b[:, None, 2:], b[None, :, 2:])
    wh    = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    ios   = inter / torch.min(area[:, None], area[None, :]).clamp(min=1e-6)
    keep  = torch.ones(n, dtype=torch.bool, device=boxes.device)
    for i in range(n):                      # greedy por score descendente
        if not keep[i]:
            continue
        sup = ios[i] > ios_thresh
        sup[: i + 1] = False                # solo suprime detecciones de menor score
        keep &= ~sup
    idx, _ = torch.sort(order[keep])
    return {k: v[idx] for k, v in pred.items()}


def model_predict_fn(model, ios_thresh="cfg"):
    """Convierte un Mask R-CNN de torchvision en predict_fn con el formato común."""
    if ios_thresh == "cfg":
        ios_thresh = CFG["nms"]["ios_thresh"]
    model.eval()
    @torch.no_grad()
    def _fn(images):
        outs = model(images)
        res = [{"boxes": o["boxes"], "scores": o["scores"],
                "labels": o["labels"], "masks": o["masks"][:, 0]} for o in outs]
        return [suppress_fragments(r, ios_thresh) for r in res]
    return _fn


@torch.no_grad()
def collect_predictions(predict_fn, data_loader, image_size, min_score=0.05):
    """Corre el modelo una vez sobre el loader y devuelve las detecciones en
    coordenadas ORIGINALES (bbox xywh + máscara RLE), listas para COCOeval."""
    coco_gt = data_loader.dataset.coco
    dets = []
    for images, targets in data_loader:
        images = [img.to(DEVICE) for img in images]
        outs = predict_fn(images)
        for out, tgt in zip(outs, targets):
            img_id = int(tgt["image_id"].item())
            info   = coco_gt.loadImgs(img_id)[0]
            oh, ow = info["height"], info["width"]
            sx, sy = ow / image_size, oh / image_size
            keep   = out["scores"] >= min_score
            boxes  = out["boxes"][keep].cpu().numpy();  scores = out["scores"][keep].cpu().numpy()
            labels = out["labels"][keep].cpu().numpy(); masks  = out["masks"][keep].cpu().numpy()
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                m = cv2.resize((masks[i] > 0.5).astype(np.uint8), (ow, oh),
                               interpolation=cv2.INTER_NEAREST)
                rle = mask_util.encode(np.asfortranarray(m))
                rle["counts"] = rle["counts"].decode("utf-8")
                dets.append({"image_id": img_id, "category_id": int(labels[i]),
                             "score": float(scores[i]),
                             "bbox": [float(x1 * sx), float(y1 * sy),
                                      float((x2 - x1) * sx), float((y2 - y1) * sy)],
                             "segmentation": rle})
    return dets


def coco_ap(coco_gt, dets, iou_type, img_ids, verbose=False):
    """AP de COCO restringido a las imágenes del fold (img_ids)."""
    keys = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"]
    if not dets:
        return {k: 0.0 for k in keys}
    sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with sink:
        coco_dt = coco_gt.loadRes(copy.deepcopy(dets))
        ev = COCOeval(coco_gt, coco_dt, iou_type)
        ev.params.imgIds = sorted(img_ids)     # ← clave: solo el fold evaluado
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return {k: (float(v) if v == v else 0.0) for k, v in zip(keys, ev.stats[:6])}


def prf_at_threshold(coco_gt, dets, score_thresh, img_ids, iou_thresh=0.5):
    """Precisión / Recall / F1 / mIoU de máscaras a un score_thresh (matching greedy IoU≥0.5)."""
    tp = fp = fn = 0; ious_matched = []
    by_img = defaultdict(list)
    for d in dets:
        if d["score"] >= score_thresh:
            by_img[d["image_id"]].append(d)
    for img_id in img_ids:
        gts = [coco_gt.annToRLE(a) for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id))
               if not a.get("iscrowd", 0)]
        preds = sorted(by_img.get(img_id, []), key=lambda d: -d["score"])
        if not gts:
            fp += len(preds); continue
        if not preds:
            fn += len(gts);  continue
        iou = np.asarray(mask_util.iou([p["segmentation"] for p in preds], gts, [0] * len(gts)))
        used = set()
        for p in range(len(preds)):
            g = int(np.argmax(iou[p])) if iou.shape[1] else -1
            if g >= 0 and iou[p, g] >= iou_thresh and g not in used:
                used.add(g); tp += 1; ious_matched.append(float(iou[p, g]))
            else:
                fp += 1
        fn += len(gts) - len(used)
    P  = tp / (tp + fp) if tp + fp else 0.0
    R  = tp / (tp + fn) if tp + fn else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return {"precision": P, "recall": R, "f1": F1,
            "mean_iou": float(np.mean(ious_matched)) if ious_matched else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def per_image_ap(coco_gt, dets, img_ids, iou_type="segm", iou_thr=0.5):
    """
    AP@`iou_thr` calculada IMAGEN POR IMAGEN (una AP por imagen, no una global).

    Es el vector que hace posible la prueba PAREADA de Wilcoxon: dos modelos
    evaluados sobre el mismo fold de validación producen dos valores por la MISMA
    imagen, y la prueba trabaja sobre las diferencias imagen a imagen.
    El AP global de COCO, en cambio, es un solo número por modelo — con un número
    por lado no existe prueba estadística posible.

    Procedimiento por imagen: detecciones ordenadas por score, emparejamiento
    greedy con las anotaciones (IoU ≥ iou_thr, sin reutilizar anotaciones),
    curva P-R acumulada e interpolación de 101 puntos (igual que COCO).
    Las imágenes SIN anotaciones devuelven NaN: no tienen recall definido y se
    excluyen del test pareado.
    """
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append(d)
    q   = np.linspace(0, 1, 101)
    out = np.full(len(img_ids), np.nan, dtype=np.float32)
    for i, img_id in enumerate(img_ids):
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id))
                if not a.get("iscrowd", 0)]
        n_gt = len(anns)
        if n_gt == 0:
            continue
        preds = sorted(by_img.get(img_id, []), key=lambda d: -d["score"])
        if not preds:
            out[i] = 0.0; continue
        if iou_type == "segm":
            g = [coco_gt.annToRLE(a) for a in anns]
            d = [p["segmentation"] for p in preds]
        else:
            g = np.array([[float(v) for v in a["bbox"]] for a in anns], dtype=np.float64)
            d = np.array([[float(v) for v in p["bbox"]] for p in preds], dtype=np.float64)
        iou = np.asarray(mask_util.iou(d, g, [0] * n_gt), dtype=np.float64).reshape(len(preds), n_gt)
        used = np.zeros(n_gt, bool)
        tp   = np.zeros(len(preds), np.float64)
        for r in range(len(preds)):
            cand = np.where(used, -1.0, iou[r])
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                used[j] = True; tp[r] = 1.0
        ctp  = np.cumsum(tp); cfp = np.cumsum(1.0 - tp)
        rec  = ctp / n_gt
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        prec = np.maximum.accumulate(prec[::-1])[::-1]      # envolvente monótona
        idx  = np.searchsorted(rec, q, side="left")
        vals = np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)
        out[i] = float(vals.mean())
    return out


def evaluate(predict_fn, data_loader, image_size=None, min_score=None,
             prf_thresh=None, verbose=False, return_dets=False, per_image=False):
    """TODAS las métricas: AP de máscara y de caja (con AP_S/M/L) + P/R/F1/mIoU.
    Con per_image=True devuelve además los vectores de AP50 por imagen (máscara y
    caja); con return_dets=True, las detecciones (las usa el bootstrap de test)."""
    image_size = image_size or CFG["image_size"]
    min_score  = CFG["nms"]["score_thresh"] if min_score  is None else min_score
    prf_thresh = CFG["nms"]["prf_thresh"]   if prf_thresh is None else prf_thresh
    coco_gt = data_loader.dataset.coco
    img_ids = list(data_loader.dataset.ids)
    dets = collect_predictions(predict_fn, data_loader, image_size, min_score)
    bm = coco_ap(coco_gt, dets, "bbox", img_ids, verbose)
    sm = coco_ap(coco_gt, dets, "segm", img_ids, verbose)
    out = {f"bbox_{k}": v for k, v in bm.items()}
    out.update({f"mask_{k}": v for k, v in sm.items()})
    out.update(prf_at_threshold(coco_gt, dets, prf_thresh, img_ids))
    out["n_dets"] = len(dets)
    extras = []
    if per_image:
        extras.append({"image_ids": np.asarray(img_ids, np.int64),
                       "mask_AP50": per_image_ap(coco_gt, dets, img_ids, "segm"),
                       "bbox_AP50": per_image_ap(coco_gt, dets, img_ids, "bbox")})
    if return_dets:
        extras.append(dets)
    return (out, *extras) if extras else out


METRIC_KEYS = (["mask_AP", "mask_AP50", "mask_AP75", "mask_AP_S", "mask_AP_M", "mask_AP_L"] +
               ["bbox_AP", "bbox_AP50", "bbox_AP75", "bbox_AP_S", "bbox_AP_M", "bbox_AP_L"] +
               ["precision", "recall", "f1", "mean_iou"])
PER_IMAGE_KEYS = ["mask_AP50", "bbox_AP50"]
print("Métricas registradas por época:", ", ".join(METRIC_KEYS))


# ═══════════ Intervalos de confianza en test: bootstrap por bloques de frames ═══════════
def match_records(coco_gt, dets, img_ids, iou_type="segm", iou_thr=0.5):
    """Por imagen: (scores ordenados, 1/0 si cada detección acierta una anotación, nº de
    anotaciones). Emparejamiento greedy por score, igual que COCO. Con estos registros el
    AP@iou_thr de CUALQUIER subconjunto (o remuestreo) de imágenes se calcula sin volver a
    correr el modelo."""
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append(d)
    recs = []
    for img_id in img_ids:
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id))
                if not a.get("iscrowd", 0)]
        preds = sorted(by_img.get(img_id, []), key=lambda d: -d["score"])
        sc = np.array([p["score"] for p in preds], np.float64)
        tp = np.zeros(len(preds), np.float64)
        if preds and anns:
            if iou_type == "segm":
                g = [coco_gt.annToRLE(a) for a in anns]
                d = [p["segmentation"] for p in preds]
            else:
                g = np.array([[float(v) for v in a["bbox"]] for a in anns], np.float64)
                d = np.array([[float(v) for v in p["bbox"]] for p in preds], np.float64)
            iou = np.asarray(mask_util.iou(d, g, [0] * len(anns)), np.float64).reshape(len(preds), len(anns))
            used = np.zeros(len(anns), bool)
            for r in range(len(preds)):
                cand = np.where(used, -1.0, iou[r])
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr:
                    used[j] = True; tp[r] = 1.0
        recs.append((sc, tp, len(anns)))
    return recs


def ap_from_records(recs, idx=None):
    """AP (interpolación de 101 puntos, como COCO) juntando las detecciones de las imágenes
    `idx` (con repetición permitida: es lo que necesita el bootstrap)."""
    idx = range(len(recs)) if idx is None else idx
    sc = np.concatenate([recs[i][0] for i in idx]) if len(idx) else np.zeros(0)
    tp = np.concatenate([recs[i][1] for i in idx]) if len(idx) else np.zeros(0)
    n_gt = sum(recs[i][2] for i in idx)
    if n_gt == 0 or len(sc) == 0:
        return 0.0
    o = np.argsort(-sc, kind="mergesort"); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1.0 - tp)
    rec  = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    q    = np.linspace(0, 1, 101)
    pos  = np.searchsorted(rec, q, side="left")
    return float(np.where(pos < len(prec), prec[np.minimum(pos, len(prec) - 1)], 0.0).mean())


def block_bootstrap_indices(n, n_boot, block, seed):
    """Índices de un bootstrap por BLOQUES móviles: se remuestrean tramos de `block` frames
    consecutivos, no frames sueltos, porque los frames vecinos de un video se parecen y
    tratarlos como independientes daría intervalos demasiado estrechos."""
    rng = np.random.default_rng(seed)
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]


def bootstrap_ap(recs, boot_idx):
    """Distribución bootstrap del AP (un valor por remuestreo)."""
    return np.array([ap_from_records(recs, row) for row in boot_idx])


def ci95(samples):
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
