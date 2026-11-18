# ════════════════════════════════════════════════════════════════════════════
#  Modelo final y test
#  Reentrenamiento con los 7 videos, threshold operativo en validación, evaluación única en test y exportación.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

def final_run_dir(student, source, epoch):
    return f"{CFG['output_dir']}/runs/final/{student}__{source}__ep{epoch}"


def train_final(student, source, epoch, tag):
    """Entrena `student` (con el profesor `source`, o sin profesor si es el control) sobre
    los n_folds videos JUNTOS, hasta la época `epoch` fijada en validación. El scheduler es
    el de la receta completa (no se recomprime), así que la trayectoria es la misma que se
    validó. Se guardan los pesos de esa última época (final.pth): aquí no hay validación
    con la que elegir nada, y el test no se mira."""
    T, kd_cfg = kd_setup(source, "all")        # afina el profesor con todo el pool si hace falta
    rdir = final_run_dir(student, source, epoch)
    res = train_run(STUDENTS[student], run_dir=rdir, fold="all",
                    phases=CFG["student_phases"], weight_decay=CFG["student_weight_decay"],
                    teacher=T, kd_cfg=kd_cfg, seed=CFG["seed"],
                    eval_test=False, per_image=False,
                    stop_after=int(epoch), final_ckpt="last", tag=tag)
    return {"student": student, "teacher": source, "combo": f"{student}←{source}",
            "epoch": int(epoch), "run_dir": rdir, "ckpt": str(Path(rdir) / "final.pth"),
            "minutes": res.get("minutes"), "params": res.get("params")}


def build_final_models(sel=None):
    """Modelo final (el elegido en validación) y, si están declaradas en CFG['final'],
    las referencias: el mismo estudiante sin destilación, el profesor del ganador y el
    modelo liviano (la arquitectura con menos parámetros entre las que no se distinguen)."""
    sel = sel or SEL
    t = sel["table"].set_index("combo")
    w = sel["winner"]; s, src = w.split("←"); E = int(t.loc[w, "epoch"])
    print(f"{'═'*92}\n  MODELO FINAL: {w}, época {E} — entrenado con los {CFG['n_folds']} videos del pool\n{'═'*92}")
    final = train_final(s, src, E, tag=f"FINAL {w}")
    final["rol"] = "MODELO FINAL"
    refs = []
    if "control" in CFG["final"]["references"] and src != CONTROL and f"{s}←{CONTROL}" in t.index:
        Ec = int(t.loc[f"{s}←{CONTROL}", "epoch"])
        r = train_final(s, CONTROL, Ec, tag=f"REFERENCIA {s} sin destilación")
        r["rol"] = "referencia: mismo estudiante sin destilación"; refs.append(r)
    if "teacher" in CFG["final"]["references"] and src != CONTROL and src != "ensemble":
        get_teacher(src, "all")                 # ya afinado arriba; aquí solo se registra
        refs.append({"student": None, "teacher": src, "combo": f"profesor {src}", "epoch": None,
                     "run_dir": teacher_run_dir(src, "all"),
                     "ckpt": str(Path(teacher_run_dir(src, "all")) / teacher_ckpt_name("all")),
                     "rol": "referencia: profesor del modelo final"})
    lig = sel.get("light")
    if "ligero" in CFG["final"]["references"] and lig and lig not in [w] + [r["combo"] for r in refs]:
        sl, srcl = lig.split("←"); El = int(t.loc[lig, "epoch"])
        print(f"\n  MODELO LIVIANO: {lig}, época {El} — menos parámetros entre los que no se "
              f"distinguen del pivote")
        r = train_final(sl, srcl, El, tag=f"LIVIANO {lig}")
        r["rol"] = "modelo liviano: menos parámetros entre los no distinguibles"; refs.append(r)
    _TEACHER_CACHE.clear(); gc.collect(); torch.cuda.empty_cache()
    return final, refs


def load_final(entry):
    """Carga un modelo de la fase final (estudiante o profesor de referencia)."""
    if entry["student"] is None:
        return load_run_model(lambda nc, s, _n=entry["teacher"]: build_teacher(_n, nc, s),
                              entry["run_dir"], ckpt=entry["ckpt"])
    return load_run_model(STUDENTS[entry["student"]], entry["run_dir"], ckpt=entry["ckpt"])


THRESHOLD_GRID = list(CFG["threshold_grid"])
_VAL_LOADERS = {}

def _val_loader(k):
    if k not in _VAL_LOADERS:
        _VAL_LOADERS[k] = make_fold_loaders(CFG, k, seed=CFG["seed"])[1]
    return _VAL_LOADERS[k]


def oof_threshold_sweep(load_fold_model, name):
    """Barrido del threshold con predicciones FUERA DE MUESTRA: para cada grupo se carga el
    modelo entrenado sin ese video y se predice sobre él; los aciertos y errores de los
    n_folds videos se suman y con ese total se calcula P/R/F1 por threshold.
    `load_fold_model(k)` devuelve el modelo del grupo k."""
    tot = {t: Counter() for t in THRESHOLD_GRID}
    iou_sum = {t: 0.0 for t in THRESHOLD_GRID}
    for k in range(CFG["n_folds"]):
        m = load_fold_model(k)
        loader = _val_loader(k)
        dets = collect_predictions(model_predict_fn(m), loader, CFG["image_size"],
                                   min_score=min(THRESHOLD_GRID))
        for t in THRESHOLD_GRID:
            r = prf_at_threshold(loader.dataset.coco, dets, t, list(loader.dataset.ids))
            tot[t].update({"tp": r["tp"], "fp": r["fp"], "fn": r["fn"]})
            iou_sum[t] += r["mean_iou"] * r["tp"]
        del m; gc.collect(); torch.cuda.empty_cache()
    res = {}
    for t in THRESHOLD_GRID:
        tp, fp, fn = tot[t]["tp"], tot[t]["fp"], tot[t]["fn"]
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        res[str(t)] = {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0,
                       "mean_iou": iou_sum[t] / tp if tp else 0.0, "tp": tp, "fp": fp, "fn": fn}
    best = max(res, key=lambda k: res[k]["f1"])
    print(f"  {name:<34} threshold = {best}  "
          f"(P={res[best]['precision']:.3f} R={res[best]['recall']:.3f} F1={res[best]['f1']:.3f})")
    return res, float(best)


def make_test_loader():
    """Test ordenado por (video, frame): el orden temporal es el que usan los bloques del bootstrap."""
    info = {im["id"]: im for im in MASTER_COCO.dataset["images"]}
    ids = sorted(HOLDOUT_IDS, key=lambda i: (info[i]["video"], info[i].get("frame", 0), i))
    ds = SharkDataset(CFG["master_dir"], ids=ids, coco=MASTER_COCO,
                      transforms=get_transforms(False, CFG["image_size"]))
    return DataLoader(ds, batch_size=CFG["batch_size"], shuffle=False,
                      num_workers=CFG["num_workers"], collate_fn=collate_fn, pin_memory=True)


def evaluate_on_test(entry, loader, boot_idx):
    """Evalúa UN modelo en el test: todas las métricas, P/R/F1 al threshold elegido en
    validación, costo, y la distribución bootstrap del AP50 de máscara y de caja."""
    m = load_final(entry)
    met, dets = evaluate(model_predict_fn(m), loader, return_dets=True)
    coco_gt, ids = loader.dataset.coco, list(loader.dataset.ids)
    thr = entry.get("threshold", CFG["nms"]["prf_thresh"])
    op  = prf_at_threshold(coco_gt, dets, thr, ids)
    rec_m = match_records(coco_gt, dets, ids, "segm")
    rec_b = match_records(coco_gt, dets, ids, "bbox")
    out = {"combo": entry["combo"], "rol": entry["rol"], "epoch": entry["epoch"],
           **{k: met[k] for k in METRIC_KEYS if k in met},
           "threshold": thr, "op_precision": op["precision"], "op_recall": op["recall"],
           "op_f1": op["f1"], "op_mean_iou": op["mean_iou"],
           "ap50_mask_agrupado": ap_from_records(rec_m), "ap50_bbox_agrupado": ap_from_records(rec_b),
           "params": count_params(m)[0],
           "latency_ms": round(benchmark_latency(m, CFG["image_size"], n=8), 2),
           "gflops": count_flops(m, CFG["image_size"])}
    boot = {"mask_AP50": bootstrap_ap(rec_m, boot_idx), "bbox_AP50": bootstrap_ap(rec_b, boot_idx)}
    for k in boot:
        out[f"{k}_lo"], out[f"{k}_hi"] = ci95(boot[k])
    del m; gc.collect(); torch.cuda.empty_cache()
    return out, boot


def test_evaluation(final=None, refs=None):
    """
    EVALUACIÓN ÚNICA EN TEST. Entran solo el modelo final (elegido y entrenado sin mirar
    el test) y las referencias declaradas de antemano en CFG['final']['references'].
    Ninguna decisión depende de estos números: se reportan tal como salgan.
    El IC 95 % es un bootstrap por bloques de frames consecutivos; las diferencias contra
    las referencias usan los MISMOS remuestreos (bootstrap pareado).
    """
    final = final or FINAL; refs = REFS if refs is None else refs
    loader = make_test_loader()
    n = len(loader.dataset); bcfg = CFG["final"]["bootstrap"]
    boot_idx = block_bootstrap_indices(n, bcfg["n"], bcfg["block"], CFG["seed"])
    rows, boots = [], {}
    for e in [final] + list(refs):
        r, b = evaluate_on_test(e, loader, boot_idx)
        rows.append(r); boots[e["combo"]] = b
    df = pd.DataFrame(rows)

    diffs = []
    for e in refs:
        for k in ("mask_AP50", "bbox_AP50"):
            d = boots[final["combo"]][k] - boots[e["combo"]][k]
            lo, hi = ci95(d)
            diffs.append({"Comparación": f"{final['combo']} − {e['combo']}", "Métrica": k,
                          "Diferencia": round(float(df.loc[0, k] - df.loc[df.combo == e["combo"], k].iloc[0]), 4),
                          "IC 95 % (bootstrap pareado)": f"[{lo:+.4f}, {hi:+.4f}]",
                          "Lectura": "el modelo final es mejor" if lo > 0 else
                                     ("el modelo final es peor" if hi < 0 else "no concluyente")})
    diff_df = pd.DataFrame(diffs)

    print(f"{'═'*100}\n  TEST — {n} imágenes de {sorted({MASTER_COCO.imgs[i]['video'] for i in loader.dataset.ids})} "
          f"· bootstrap: {bcfg['n']} remuestreos, bloques de {bcfg['block']} frames\n{'═'*100}")
    for _, r in df.iterrows():
        print(f"  {r.rol}\n    {r.combo}" + (f" (época {int(r.epoch)})" if pd.notna(r.epoch) else ""))
        print(f"    mask AP50 = {r.mask_AP50:.4f}  IC 95 % [{r.mask_AP50_lo:.4f}, {r.mask_AP50_hi:.4f}] · "
              f"mask AP = {r.mask_AP:.4f} · bbox AP50 = {r.bbox_AP50:.4f} "
              f"[{r.bbox_AP50_lo:.4f}, {r.bbox_AP50_hi:.4f}]")
        print(f"    a threshold {r.threshold}: P = {r.op_precision:.3f} · R = {r.op_recall:.3f} · "
              f"F1 = {r.op_f1:.3f} · mIoU = {r.op_mean_iou:.3f}")
        print(f"    {r.params/1e6:.1f} M parámetros · {r.latency_ms:.1f} ms/imagen"
              + (f" · {r.gflops:.1f} GFLOPs" if pd.notna(r.gflops) else "") + "\n")
        if abs(r.mask_AP50 - r.ap50_mask_agrupado) > 0.02:
            print(f"    (nota: el AP50 recalculado para el bootstrap es {r.ap50_mask_agrupado:.4f}; "
                  f"la diferencia con COCOeval viene de detalles de interpolación)\n")
    if len(diff_df):
        print(diff_df.to_string(index=False))
    df.to_csv(f"{CFG['output_dir']}/metricas_test.csv", index=False)
    diff_df.to_csv(f"{CFG['output_dir']}/diferencias_test.csv", index=False)
    return df, diff_df, boots


def test_table(df):
    """Tabla de test lista para el documento."""
    filas = []
    for _, r in df.iterrows():
        filas.append({"Modelo": r.combo, "Rol": r.rol,
                      "mask AP50 [IC 95 %]": f"{r.mask_AP50:.4f} [{r.mask_AP50_lo:.4f}, {r.mask_AP50_hi:.4f}]",
                      "mask AP": round(r.mask_AP, 4), "mask AP75": round(r.mask_AP75, 4),
                      "bbox AP50 [IC 95 %]": f"{r.bbox_AP50:.4f} [{r.bbox_AP50_lo:.4f}, {r.bbox_AP50_hi:.4f}]",
                      "Threshold": r.threshold, "Precisión": round(r.op_precision, 3),
                      "Recall": round(r.op_recall, 3), "F1": round(r.op_f1, 3),
                      "mIoU": round(r.op_mean_iou, 3),
                      "Parámetros (M)": round(r.params / 1e6, 1), "ms/imagen": r.latency_ms})
    return pd.DataFrame(filas)


def export_final(copy_weights=True):
    """
    Guarda en outputs/final/ todo lo necesario para reproducir, citar o desplegar el modelo:
      modelo_final.pth          pesos (state_dict) del modelo final
      manifest.json             configuración completa, particiones (image_ids por grupo, test
                                y excluidas), selección, época, threshold, métricas de validación
                                y de test con sus intervalos, y versiones de las librerías
      historia_validacion.csv   todas las épocas de sus n_folds corridas de validación cruzada
      (las tablas del análisis ya están en outputs/tabla_*.csv)
    """
    if not FINAL:
        print("Nada que exportar."); return None
    root = Path(CFG["output_dir"]) / "final"; root.mkdir(parents=True, exist_ok=True)
    s, t, E = FINAL["student"], FINAL["teacher"], FINAL["epoch"]
    row = SEL["table"].set_index("combo").loc[FINAL["combo"]]
    num = lambda r: {k: (None if pd.isna(v) else float(v)) for k, v in r.items()
                     if isinstance(v, (int, float, np.integer, np.floating))}
    manifest = {
        "modelo_final": FINAL["combo"], "estudiante": s, "arquitectura": STUDENT_LABEL.get(s, s),
        "profesor": None if t == CONTROL else t,
        "profesor_preentrenado_en": TEACHER_ZOO[t][2] if t in TEACHER_ZOO else None,
        "epoca": E, "threshold_operativo": FINAL.get("threshold"),
        "protocolo": {
            "validacion": f"un video por grupo ({CFG['n_folds']} grupos); profesores "
                          + ("afinados por grupo, sin ver el video de validación"
                             if CFG["teacher_per_fold"] else "afinados con todo el pool"),
            "epoca": CFG["selection"]["epoch_rule"],
            "seleccion": f"pivote = mejor media de {SEL['metric']}; prueba {CFG['selection']['test']} + Holm "
                         f"(α={CFG['selection']['alpha']}); regla final '{CFG['selection']['final_rule']}'",
            "entrenamiento_final": f"los {CFG['n_folds']} videos del pool juntos, hasta la época {E}",
            "test": "evaluado una sola vez, con el modelo final y las referencias declaradas",
        },
        "validacion_cruzada": {
            "media": float(row["mean"]), "de": float(row["std"]),
            "por_video": {v: float(x) for v, x in zip(FOLD_VIDEOS, SEL["vectors"][FINAL["combo"]])},
            "rango_medio": float(row["mean_rank"]), "es_pivote": bool(row["es_pivote"]),
            "no_se_distinguen_de_el": [c for c in SEL["kept"] if c != SEL["pivot"]],
            "friedman": {k: SEL["friedman"][k] for k in ("chi2", "p", "F", "p_F", "W", "k", "N")},
        },
        "test": [num(r) | {"modelo": r["combo"], "rol": r["rol"]} for _, r in TEST_DF.iterrows()],
        "test_diferencias": TEST_DIFF_DF.to_dict("records"),
        "particiones": {"videos_por_grupo": FOLD_VIDEOS, "grupos_image_ids": FOLDS,
                        "test_image_ids": list(HOLDOUT_IDS), "excluidas_image_ids": list(EXCLUDED_IDS),
                        "tabla": CV_TABLE.astype(str).to_dict("records")},
        "datos": CFG["roboflow"], "semilla": CFG["seed"],
        "entrenamiento": {"phases": CFG["student_phases"], "weight_decay": CFG["student_weight_decay"],
                          "lr_min_ratio": CFG["lr_min_ratio"], "gradient_clip": CFG["gradient_clip"],
                          "batch_size": CFG["batch_size"], "image_size": CFG["image_size"],
                          "desde_cero": CFG["student_scratch"], "normalizacion": CFG["student_norm"],
                          "amp": CFG["amp"]},
        "destilacion": None if t == CONTROL else CFG["kd"], "inferencia": CFG["nms"],
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "exportado": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(manifest, open(root / "manifest.json", "w"), indent=2, default=str)
    ST_EP[ST_EP.combo == FINAL["combo"]].to_csv(root / "historia_validacion.csv", index=False)
    mb = 0.0
    if copy_weights and Path(FINAL["ckpt"]).exists():
        shutil.copy(FINAL["ckpt"], root / "modelo_final.pth")
        mb = Path(FINAL["ckpt"]).stat().st_size / 2**20
    print(f"✓ {FINAL['combo']} (época {E}) exportado a {root}  ({mb:.0f} MB de pesos)")
    return root
