# ════════════════════════════════════════════════════════════════════════════
#  Entrenamiento
#  train_run (reanudable), afinado de profesores por grupo y el experimento de la validación cruzada.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

def _build_optimizer(model, extra_params, phase, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad] + list(extra_params)
    if phase["optim"].lower() == "sgd":
        return optim.SGD(params, lr=phase["lr"], momentum=phase.get("momentum", 0.9),
                         weight_decay=weight_decay)
    return optim.AdamW(params, lr=phase["lr"], weight_decay=weight_decay)


def _build_scheduler(optimizer, phase, lr_min_ratio):
    """Warmup lineal + decaimiento coseno DENTRO de la fase."""
    E, W = max(1, int(phase["epochs"])), int(phase.get("warmup", 0))
    def fn(e):
        if W and e < W:
            return (e + 1) / W
        p = (e - W) / max(1, E - W)
        return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return LambdaLR(optimizer, fn)


def _epoch_plan(phases):
    """[(fase_idx, época_dentro_de_la_fase)] para cada época global."""
    plan = []
    for pi, ph in enumerate(phases):
        plan += [(pi, e) for e in range(int(ph["epochs"]))]
    return plan


def train_one_epoch(model, optimizer, loader, scaler, kd=None, teacher=None,
                    student_hook=None, clip=5.0):
    """Una época. Devuelve el promedio de TODAS las componentes de la pérdida."""
    model.train()
    totals, n, n_bad = defaultdict(float), 0, 0
    for images, targets in loader:
        images  = [img.to(DEVICE, non_blocking=True) for img in images]
        targets = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.autocast(device_type=DEVICE.type, enabled=(scaler is not None)):
            if student_hook: student_hook.clear()
            loss_dict = model(images, targets)
            if teacher is not None and kd is not None:
                with torch.no_grad():
                    t_preds = teacher.predict(images, targets)
                    t_feats = teacher.features if teacher.supports_features else {}
                shapes = [tuple(img.shape[-2:]) for img in images]
                total, details = kd(model, loss_dict, student_hook.features, t_feats,
                                    t_preds, targets, shapes)
            else:
                total = sum(loss_dict.values())
                details = {k: float(v) for k, v in loss_dict.items()}
                details["task_loss"] = details["total_loss"] = float(total)

        if not torch.isfinite(total):          # protección: desde cero puede haber NaN
            n_bad += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        params = [p for g in optimizer.param_groups for p in g["params"]]
        if scaler:
            scaler.scale(total).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, clip)
            scaler.step(optimizer); scaler.update()
        else:
            total.backward(); nn.utils.clip_grad_norm_(params, clip); optimizer.step()

        for k, v in details.items():
            totals[k] += v
        n += 1

    out = {k: v / max(n, 1) for k, v in totals.items()}
    out["n_batches"] = n
    out["n_nonfinite"] = n_bad
    return out


def _save_topk(run_dir, epoch, model, score, keep_topk):
    """Guarda los pesos de la época (fp16) y conserva solo los K mejores."""
    if not keep_topk:
        return
    sd = {k: (v.half() if v.is_floating_point() else v).cpu()
          for k, v in model.state_dict().items()}
    torch.save({"epoch": epoch, "score": float(score), "model_state_dict": sd, "fp16": True},
               Path(run_dir) / f"ep{epoch:04d}.pth")
    snaps = sorted(Path(run_dir).glob("ep[0-9]*.pth"))
    if len(snaps) > keep_topk:
        scored = []
        for p in snaps:
            try:    scored.append((torch.load(p, map_location="cpu", weights_only=False)["score"], p))
            except Exception: scored.append((-np.inf, p))
        for _, p in sorted(scored, key=lambda x: -x[0])[keep_topk:]:
            p.unlink(missing_ok=True)


def train_run(build_fn, run_dir, fold, phases, weight_decay, *,
              teacher=None, kd_cfg=None, seed=None, tag="", ckpt_every=None,
              eval_test=True, verbose=True, per_image=True,
              snapshot_epochs=(), stop_after=None, final_ckpt="best"):
    """
    Entrena un modelo en un fold y registra TODAS las métricas de CADA época.

    Artefactos en run_dir:
      history.json  lista de registros por época (train_* y val_*) — se escribe cada época
      perimg.npz    AP50 por IMAGEN de validación en cada época (matriz épocas × imágenes);
                    es lo que permite el test PAREADO de la sección 11
      last.pth      modelo + optimizador + scheduler (reanudación por época)
      best.pth      mejor checkpoint de validación  ← fallback siempre disponible
      final.pth     pesos de la ÚLTIMA época (solo con final_ckpt="last")
      ep####.pth    los K mejores checkpoints por época (solo si CFG.checkpoint.keep_topk > 0)
      snap####.pth  checkpoints de épocas pedidas explícitamente (`snapshot_epochs`)
      done.json     resultado final (historial, mejor época, métricas de TEST si eval_test)

    Si done.json existe, no reentrena: devuelve el resultado guardado.

    `stop_after` corta el bucle en esa época SIN alterar el scheduler (que sigue
    definido sobre el total de épocas de la fase), de modo que la trayectoria es la
    misma que la de la corrida completa: es lo que usa el reentrenamiento de
    supervivientes para reproducir la época N exacta.

    `final_ckpt` decide qué pesos representan a la corrida:
      "best"  el mejor checkpoint de validación (best.pth). Es lo que usan los estudiantes
              de la validación cruzada.
      "last"  los de la última época (final.pth), sin mirar la validación. Es lo que usan
              los profesores (receta fija: su video de validación no interviene en nada) y
              el modelo final, que se entrena con todos los videos y no tiene validación.

    Cada época se siembra con `seed + 1000·fold + época`, así que el orden de los
    batches y la augmentation dependen solo de (semilla, fold, época) y NO de cuántas
    épocas se corrieron antes: correr de un tirón, reanudar tras un corte o reentrenar
    después dan la misma trayectoria (en CPU, exacta; en GPU, salvo el ruido numérico
    de los kernels no deterministas y del AMP).
    """
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    done_p, hist_p = run_dir / "done.json", run_dir / "history.json"
    last_p, best_p = run_dir / "last.pth",  run_dir / "best.pth"
    final_p = run_dir / "final.pth"
    assert final_ckpt in ("best", "last")
    pim_p  = run_dir / "perimg.npz"
    ckpt_every  = ckpt_every or CFG["checkpoint"]["every_epochs"]
    keep_topk   = CFG["checkpoint"]["keep_topk"]
    snapshot_epochs = set(int(e) for e in snapshot_epochs)
    if done_p.exists():
        if verbose: print(f"↺ {tag} fold {fold}: ya entrenado, se cargan resultados.")
        return json.load(open(done_p))

    seed = CFG["seed"] if seed is None else seed
    es   = CFG["early_stop"]
    mon, mode, patience, min_delta = es["monitor"], es["mode"], es["patience"], es["min_delta"]
    better = (lambda a, b: a > b + min_delta) if mode == "max" else (lambda a, b: a < b - min_delta)

    set_seed(seed)
    train_loader, val_loader, test_loader = make_fold_loaders(CFG, fold, seed=seed)
    model = build_fn(CFG["num_classes"], CFG["image_size"]).to(DEVICE)

    kd, hook, extra = None, None, []
    if teacher is not None and kd_cfg:
        kd   = DistillationModule(kd_cfg, CFG["num_classes"],
                                  student_channels=model.backbone.out_channels).to(DEVICE)
        hook = FeatureHook(); hook.register(model)
        extra = list(kd.parameters())

    scaler = torch.amp.GradScaler("cuda") if (CFG["amp"] and DEVICE.type == "cuda") else None
    plan   = _epoch_plan(phases)
    total_epochs = len(plan)
    if stop_after is not None:
        total_epochs = min(total_epochs, int(stop_after))

    # ── Estado (reanudable) ────────────────────────────────────────────────
    history, start_ep = [], 0
    pim_ids, pim_rows = None, {k: [] for k in PER_IMAGE_KEYS}
    best_val = -np.inf if mode == "max" else np.inf
    best_ep, no_improve, resumed = -1, 0, None
    if last_p.exists():
        ck = torch.load(last_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        if kd is not None and ck.get("kd"): kd.load_state_dict(ck["kd"])
        if scaler is not None and ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start_ep, best_val = ck["epoch"], ck["best_val"]
        best_ep, no_improve = ck["best_epoch"], ck["no_improve"]
        resumed = ck
        if hist_p.exists():
            history = [h for h in json.load(open(hist_p)) if h["epoch"] <= start_ep]
        if pim_p.exists():                       # se trunca igual que el historial
            z = np.load(pim_p)
            pim_ids = z["image_ids"]
            for k in PER_IMAGE_KEYS:
                if k in z: pim_rows[k] = list(z[k][:start_ep])
        if verbose: print(f"↻ {tag} fold {fold}: reanudando en la época {start_ep + 1}/{total_epochs}")

    if verbose:
        print(f"\n{'─'*78}\n {tag} · fold {fold} · profesor={teacher.name if teacher else 'ninguno'} "
              f"· {total_epochs} épocas máx.\n{'─'*78}")

    optimizer = scheduler = None
    prev_phase, stop_reason, t_run = None, "fin de épocas", time.time()

    for g in range(start_ep, total_epochs):
        pi, ep_in = plan[g]
        ph = phases[pi]
        if pi != prev_phase:                      # inicio de fase: (des)congelar y reconstruir
            (freeze_backbone if ph.get("freeze_backbone") else unfreeze_all)(model)
            optimizer = _build_optimizer(model, extra, ph, weight_decay)
            scheduler = _build_scheduler(optimizer, ph, CFG["lr_min_ratio"])
            if resumed is not None and resumed.get("phase") == pi and resumed.get("optim"):
                optimizer.load_state_dict(resumed["optim"])
                scheduler.load_state_dict(resumed["sched"])
            else:
                for _ in range(ep_in): scheduler.step()
            resumed, prev_phase = None, pi

        # Semilla POR ÉPOCA: el orden de los batches y la augmentation dependen solo de
        # (semilla, fold, época), nunca de cuántas épocas se corrieron antes. Así la
        # trayectoria es la misma se corra de un tirón, se reanude tras un corte o se
        # reentrene después para recuperar los pesos de un superviviente.
        ep_seed = int(seed) + 1000 * (int(fold) if isinstance(fold, int) else CFG["n_folds"]) + (g + 1)
        set_seed(ep_seed)
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(ep_seed)

        t0 = time.time()
        tr  = train_one_epoch(model, optimizer, train_loader, scaler, kd, teacher, hook,
                              clip=CFG["gradient_clip"])
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        if per_image:
            val, pim = evaluate(model_predict_fn(model), val_loader, per_image=True)
        else:
            val, pim = evaluate(model_predict_fn(model), val_loader), None

        rec = {"epoch": g + 1, "phase": ph["name"], "lr": lr_now,
               "time_s": round(time.time() - t0, 1)}
        rec.update({f"train_{k}": v for k, v in tr.items()})
        rec.update({f"val_{k}": v for k, v in val.items()})
        history.append(rec)
        json.dump(history, open(hist_p, "w"))     # persistido en CADA época

        if pim is not None:                        # métricas por imagen de CADA época
            pim_ids = pim["image_ids"] if pim_ids is None else pim_ids
            for k in PER_IMAGE_KEYS:
                pim_rows[k].append(pim[k])
            np.savez_compressed(pim_p, image_ids=pim_ids,
                                **{k: np.asarray(v, np.float32) for k, v in pim_rows.items()})

        improved = better(val[mon], best_val)
        if improved:
            best_val, best_ep, no_improve = val[mon], g + 1, 0
            if CFG["checkpoint"]["save_best"] and final_ckpt == "best":
                torch.save({"epoch": g + 1, "model_state_dict": model.state_dict(),
                            "val_metrics": val, "fold": fold, "tag": tag}, best_p)
        else:
            no_improve += 1

        _save_topk(run_dir, g + 1, model, val[mon], keep_topk)
        if (g + 1) in snapshot_epochs:             # época pedida explícitamente
            torch.save({"epoch": g + 1, "model_state_dict": model.state_dict(),
                        "val_metrics": val, "fold": fold, "tag": tag},
                       run_dir / f"snap{g+1:04d}.pth")

        if verbose:
            print(f"  [{ph['name']} {ep_in+1:>3}] ép.{g+1:>3}/{total_epochs} "
                  f"loss={tr.get('total_loss', 0):.4f} kd={tr.get('distill_loss', 0):.4f} | "
                  f"val {mon}={val[mon]:.4f} mask_AP={val['mask_AP']:.4f} F1={val['f1']:.3f} "
                  f"({rec['time_s']:.0f}s) {'★' if improved else ''}")

        if (g + 1) % ckpt_every == 0 or g == total_epochs - 1:
            torch.save({"epoch": g + 1, "phase": pi, "model": model.state_dict(),
                        "optim": optimizer.state_dict(), "sched": scheduler.state_dict(),
                        "scaler": scaler.state_dict() if scaler else None,
                        "kd": kd.state_dict() if kd else None,
                        "best_val": best_val, "best_epoch": best_ep, "no_improve": no_improve},
                       last_p)

        if es["enabled"] and no_improve >= patience:
            stop_reason = f"early stopping ({patience} épocas sin mejorar {mon})"
            if verbose: print(f"  ⏹  {stop_reason}; mejor época = {best_ep} ({mon}={best_val:.4f})")
            break

    # ── Pesos que representan a la corrida → evaluación en TEST (solo si eval_test) ──
    if final_ckpt == "last":
        torch.save({"epoch": len(history), "model_state_dict": model.state_dict(),
                    "val_metrics": {k[4:]: v for k, v in history[-1].items() if k.startswith("val_")}
                                   if history else {},
                    "fold": fold, "tag": tag}, final_p)
    elif es["restore_best"] and best_p.exists():
        model.load_state_dict(torch.load(best_p, map_location=DEVICE,
                                         weights_only=False)["model_state_dict"])
    test = evaluate(model_predict_fn(model), test_loader) if eval_test else {}

    result = {
        "tag": tag, "fold": fold, "seed": seed,
        "teacher": teacher.name if teacher is not None else None,
        "epochs_run": len(history), "epochs_max": total_epochs,
        "best_epoch": best_ep, "best_val": float(best_val) if np.isfinite(best_val) else None,
        "monitor": mon, "stop_reason": stop_reason,
        "params": count_params(model)[0], "minutes": round((time.time() - t_run) / 60, 1),
        "phases": phases, "weight_decay": weight_decay,
        "n_val_images": int(len(pim_ids)) if pim_ids is not None else None,
        "keep_topk": keep_topk, "snapshots": sorted(snapshot_epochs),
        "final_ckpt": final_ckpt, "weights_file": "final.pth" if final_ckpt == "last" else "best.pth",
        "kd": kd_cfg, "history": history, "test": test,
    }
    json.dump(result, open(done_p, "w"), indent=2, default=str)
    if hook: hook.remove()
    if last_p.exists(): last_p.unlink()            # ya no hace falta: libera disco
    del model, optimizer, scheduler, kd
    gc.collect(); torch.cuda.empty_cache()
    if verbose:
        if test:
            print(f"✓ {tag} fold {fold}: mejor época {best_ep}/{len(history)} · "
                  f"TEST mask_AP50={test['mask_AP50']:.4f} mask_AP={test['mask_AP']:.4f} "
                  f"({result['minutes']:.0f} min)")
        else:
            print(f"✓ {tag} fold {fold}: {len(history)} épocas · "
                  + (f"pesos de la última época" if final_ckpt == "last"
                     else f"mejor época {best_ep} (val {mon}={best_val:.4f})")
                  + f" · test sin tocar ({result['minutes']:.0f} min)")
    return result


def load_run_model(build_fn, run_dir, ckpt="best.pth"):
    """Reconstruye un modelo y carga un checkpoint (por defecto el mejor de validación)."""
    m  = build_fn(CFG["num_classes"], CFG["image_size"])
    p  = Path(ckpt)
    if not p.is_absolute() and not p.exists():
        p = Path(run_dir) / ckpt
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    if ck.get("fp16"):
        sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.to(DEVICE).eval()


def load_perimg(run_dir):
    """Matrices (épocas × imágenes) de AP50 por imagen de una corrida."""
    p = Path(run_dir) / "perimg.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {"image_ids": z["image_ids"], **{k: z[k] for k in PER_IMAGE_KEYS if k in z}}


TEACHER_RUNS = {}          # (nombre, grupo | "all") → resultado del fine-tuning



def teacher_fold_key(fold):
    """Qué afinado del profesor corresponde a un grupo: el suyo (teacher_per_fold) o el
    único afinado sobre todo el pool ("all", que es también el del modelo final)."""
    return fold if (CFG["teacher_per_fold"] or fold == "all") else "all"


def teacher_ckpt_mode(fold):
    """Pesos del profesor: los de la última época, salvo que se pida "best" para los
    profesores por grupo. El afinado con todo el pool ("all") no tiene validación real,
    así que siempre usa la última época."""
    return "last" if (CFG["teacher_checkpoint"] == "last" or teacher_fold_key(fold) == "all") else "best"


def teacher_ckpt_name(fold):
    return "final.pth" if teacher_ckpt_mode(fold) == "last" else "best.pth"


def teacher_run_dir(name, fold):
    return f"{CFG['output_dir']}/runs/teachers/{name}/{teacher_fold_key(fold)}"


def finetune_teacher(name, fold, tag=None):
    """Afina UN profesor con la receta común (CFG['teacher_phases']).
    El test no se evalúa aquí: ningún profesor toca el test durante la selección."""
    key = teacher_fold_key(fold)
    res = train_run(lambda nc, s, _n=name: build_teacher(_n, nc, s),
                    run_dir=teacher_run_dir(name, fold), fold=key,
                    phases=CFG["teacher_phases"],
                    weight_decay=CFG["teacher_weight_decay"],
                    teacher=None, kd_cfg=None, seed=CFG["seed"],
                    per_image=False, eval_test=False,
                    final_ckpt=teacher_ckpt_mode(fold),
                    tag=tag or f"profesor-{name}")
    TEACHER_RUNS[(name, key)] = res
    return res


def finetune_teachers():
    """Afina todos los profesores de la validación cruzada.
    teacher_per_fold=True : uno por grupo, entrenado con los otros n-1 videos; el video de
                            validación del estudiante no lo ve nunca.
    teacher_per_fold=False: uno solo sobre todo el pool (ya vio el video de validación)."""
    folds = list(range(CFG["n_folds"])) if CFG["teacher_per_fold"] else ["all"]
    total = len(CFG["teacher_names"]) * len(folds)
    print(f"Afinando {total} profesores ({len(CFG['teacher_names'])} arquitecturas × "
          f"{len(folds)} {'grupos' if CFG['teacher_per_fold'] else 'corrida sobre el pool completo'})\n")
    i = 0
    for name in CFG["teacher_names"]:
        for k in folds:
            i += 1
            finetune_teacher(name, k, tag=f"[{i}/{total}] profesor-{name}")
    json.dump({f"{n}|{k}": {kk: v for kk, v in r.items() if kk != "history"}
               for (n, k), r in TEACHER_RUNS.items()},
              open(f"{CFG['output_dir']}/teacher_runs.json", "w"), indent=2, default=str)


def teacher_val_score(name, metric=None):
    """Media entre grupos de la métrica de validación del profesor en sus pesos finales.
    Se usa para ordenar profesores (p. ej. elegir los miembros del ensamble) SIN mirar el test."""
    metric = metric or CFG["selection"]["metric"]
    vals = [r["history"][-1][f"val_{metric}"] for (n, k), r in TEACHER_RUNS.items()
            if n == name and k != "all" and r.get("history")]
    return float(np.mean(vals)) if vals else float("nan")


_TEACHER_CACHE = {}

def get_teacher(name, fold, cache=True):
    """TeacherWrapper del profesor `name` para el grupo dado ("all" = afinado con todo el
    pool, para el modelo final). Se mantiene como máximo uno en memoria."""
    key = (name, teacher_fold_key(fold))
    if cache and key in _TEACHER_CACHE:
        return _TEACHER_CACHE[key]
    if cache:
        _TEACHER_CACHE.clear(); gc.collect(); torch.cuda.empty_cache()

    if name == "ensemble":
        base = sorted(CFG["teacher_names"], key=lambda n: -np.nan_to_num(teacher_val_score(n), nan=-1.0))[:3]
        T = EnsembleTeacher([get_teacher(b, fold, cache=False) for b in base], name="ensemble")
    else:
        if not (Path(teacher_run_dir(name, fold)) / "done.json").exists():
            finetune_teacher(name, fold)                 # p. ej. el afinado "all" del modelo final
        model = load_run_model(lambda nc, s, _n=name: build_teacher(_n, nc, s),
                               teacher_run_dir(name, fold), ckpt=teacher_ckpt_name(fold))
        _, backbone, pretrain, _papel = TEACHER_ZOO[name]
        T = TorchvisionTeacher(name, model, family=backbone, pretrain=pretrain)
    if cache:
        _TEACHER_CACHE[key] = T
    return T


def teacher_results_table():
    """Rendimiento de cada profesor EN VALIDACIÓN (su video excluido), con los pesos que
    usa para destilar. Devuelve (resumen media ± DE, tabla profesor × video)."""
    metric = CFG["selection"]["metric"]
    filas, por_video = [], {}
    for name in CFG["teacher_names"]:
        rs = {k: r for (n, k), r in TEACHER_RUNS.items() if n == name and k != "all" and r.get("history")}
        if not rs:
            continue
        ult = {k: r["history"][-1] for k, r in rs.items()}
        f  = lambda m: np.array([ult[k][f"val_{m}"] for k in sorted(ult)], float)
        ms = lambda v: f"{v.mean():.4f}" + (f" ± {v.std(ddof=1):.4f}" if len(v) > 1 else "")
        r0 = next(iter(rs.values()))
        filas.append({"Profesor": name, "Pre-entrenado en": TEACHER_ZOO[name][2],
                      "Grupos": len(rs),
                      "mask AP (val)": ms(f("mask_AP")), "mask AP50 (val)": ms(f("mask_AP50")),
                      "bbox AP50 (val)": ms(f("bbox_AP50")), "F1 (val)": ms(f("f1")),
                      "_orden": f(metric).mean(),
                      "Épocas": r0["epochs_run"], "Parámetros (M)": round(r0["params"] / 1e6, 1)})
        por_video[name] = {FOLD_VIDEOS[k]: ult[k][f"val_{metric}"] for k in sorted(ult)}
    if not filas:
        return pd.DataFrame(), pd.DataFrame()
    res = pd.DataFrame(filas).sort_values("_orden", ascending=False).drop(columns="_orden")
    pv  = pd.DataFrame(por_video).T
    pv["media"] = pv.mean(axis=1)
    return res, pv.sort_values("media", ascending=False).round(4)


STUDENT_RUNS = {}          # (estudiante, profesor | "sin_kd", grupo) → resultado


def student_run_dir(student, teacher, fold):
    return f"{CFG['output_dir']}/runs/students/{student}/{teacher}/fold{fold}"


def kd_setup(tname, fold):
    """(profesor, configuración de destilación) para una fuente: un profesor del zoo o el
    control sin destilación (None, None → solo la pérdida de la tarea)."""
    if tname == CONTROL:
        return None, None
    T = get_teacher(tname, fold)
    kd_cfg = dict(CFG["kd"])
    if not T.supports_features:
        kd_cfg["feat"] = None                       # profesor sin FPN comparable → solo KD de salida
    return T, kd_cfg


def run_experiment():
    """Bucle principal (solo validación): fuente (profesor o control) → grupo → estudiante.
    Se recorre por profesor por fuera para tener como máximo UN profesor en memoria.
    De cada corrida (arquitectura × grupo) se guardan las métricas de validación de CADA
    época (history.json), el mejor checkpoint de validación (best.pth) y last.pth para
    reanudar. El test no se toca: solo lo verá el modelo final."""
    total, i = N_RUNS, 0
    t0 = time.time()
    for tname in KD_SOURCES:
        for k in range(CFG["n_folds"]):
            T, kd_cfg = kd_setup(tname, k)
            for sname in STUDENT_NAMES:
                i += 1
                res = train_run(STUDENTS[sname],
                                run_dir=student_run_dir(sname, tname, k), fold=k,
                                phases=CFG["student_phases"],
                                weight_decay=CFG["student_weight_decay"],
                                teacher=T, kd_cfg=kd_cfg, seed=CFG["seed"],
                                eval_test=False,    # ← el test NO se toca en la selección
                                per_image=False,
                                tag=f"[{i}/{total}] {sname}←{tname} (val: {FOLD_VIDEOS[k]})")
                STUDENT_RUNS[(sname, tname, k)] = res
                done = i / total
                print(f"    progreso: {i}/{total} ({100*done:.1f} %) · "
                      f"transcurrido {(time.time()-t0)/3600:.1f} h · "
                      f"restante ≈ {((time.time()-t0)/max(done,1e-9) - (time.time()-t0))/3600:.1f} h")
        _TEACHER_CACHE.clear(); gc.collect(); torch.cuda.empty_cache()
    json.dump({f"{s}|{t}|{k}": {kk: v for kk, v in r.items() if kk != "history"}
               for (s, t, k), r in STUDENT_RUNS.items()},
              open(f"{CFG['output_dir']}/student_runs.json", "w"), indent=2, default=str)
    print(f"\n✓ Experimento completo: {total} corridas en {(time.time()-t0)/3600:.1f} h")
