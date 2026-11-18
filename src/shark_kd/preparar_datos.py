# ════════════════════════════════════════════════════════════════════════════
#  PASO: preparar los datos
#  Localiza las descargas de Roboflow, construye (o reutiliza) el dataset maestro y arma los 7 grupos.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

POOL_DIRS, TEST_DIRS = coco_dirs(CFG["raw_dirs"]), coco_dirs(CFG["holdout"]["dirs"])
print("Pool:", POOL_DIRS)
print("Test:", TEST_DIRS)
assert POOL_DIRS and TEST_DIRS, ("No se encontró _annotations.coco.json en las carpetas del pool o "
                                 "del test; revisa la celda de descarga.")
assert not set(POOL_DIRS) & set(TEST_DIRS), "Una misma carpeta está en el pool y en el test."

imgs, inst, origen = Counter(), Counter(), defaultdict(set)
for d in POOL_DIRS + TEST_DIRS:
    data = json.load(open(Path(d) / "_annotations.coco.json"))
    vid = {}
    for im in data["images"]:
        v = video_id_from_filename(im["file_name"])
        vid[im["id"]] = v
        imgs[v] += 1
        origen[v].add("TEST" if d in TEST_DIRS else "pool")
    for a in data["annotations"]:
        inst[vid[a["image_id"]]] += 1

n_pool = sum(n for v, n in imgs.items() if origen[v] == {"pool"})
RAW_VIDEOS_DF = pd.DataFrame([{
    "video": v, "conjunto": "+".join(sorted(origen[v])), "imágenes": n,
    "% del pool": round(100 * n / n_pool, 1) if origen[v] == {"pool"} else "—",
    "instancias": inst[v], "inst/imagen": round(inst[v] / n, 1),
} for v, n in imgs.most_common()])
print(f"\nPool: {n_pool} imágenes en bruto (antes de excluir los videos con menos de "
      f"{CFG['cv_min_images']} imágenes)\n")
print(RAW_VIDEOS_DF.to_string(index=False))

mezclados = [v for v, o in origen.items() if len(o) > 1]
assert not mezclados, f"Videos que están en el pool Y en el test (fuga): {mezclados}"

# ───────────────────────────── construir las particiones ─────────────────────────────
CFG["raw_dirs"], CFG["holdout"]["dirs"] = POOL_DIRS, TEST_DIRS
CFG["master_dir"] = build_master_dataset(CFG["raw_dirs"], CFG["master_dir"], CFG["holdout"]["dirs"])
FOLDS, FOLD_VIDEOS, HOLDOUT_IDS, EXCLUDED_IDS = make_partitions(
    CFG["master_dir"], CFG["n_folds"], CFG["cv_min_images"])
POOL_IDS = [i for f in FOLDS for i in f]

# Comprobaciones de fuga: ninguna imagen ni ningún video en dos particiones
_data = json.load(open(Path(CFG["master_dir"]) / "_annotations.coco.json"))
_video_of = {im["id"]: im["video"] for im in _data["images"]}
_sets = [set(f) for f in FOLDS] + [set(HOLDOUT_IDS), set(EXCLUDED_IDS)]
assert sum(len(s) for s in _sets) == len(set().union(*_sets)) == len(_data["images"]), \
    "Hay imágenes repetidas o sin asignar entre grupos, test y excluidas."
assert all(len({_video_of[i] for i in f}) == 1 for f in FOLDS), "Un grupo mezcla videos."
_vid_test = {_video_of[i] for i in HOLDOUT_IDS}
assert not _vid_test & set(FOLD_VIDEOS), f"Video en el pool y en el test: {_vid_test & set(FOLD_VIDEOS)}"

# Tabla de grupos (para el documento) y registro en disco
CV_TABLE = cv_groups_table(CFG["master_dir"], FOLDS, FOLD_VIDEOS, HOLDOUT_IDS, EXCLUDED_IDS)
try:
    from IPython.display import display, Markdown
    display(Markdown(f"### Grupos de validación cruzada ({CFG['n_folds']} videos, uno por grupo) y test"))
    display(CV_TABLE.style.hide(axis="index"))
except Exception:
    print(CV_TABLE.to_string(index=False))
CV_TABLE.to_csv(f"{CFG['output_dir']}/tabla_grupos_cv.csv", index=False)

# Si ya hay corridas en outputs/ hechas con OTRAS particiones, mezclar resultados sería un error
_part = {"fold_videos": FOLD_VIDEOS, "folds": FOLDS, "holdout": HOLDOUT_IDS, "excluded": EXCLUDED_IDS}
_ppath = Path(CFG["output_dir"]) / "particiones.json"
if _ppath.exists() and json.load(open(_ppath)) != json.loads(json.dumps(_part)):
    if (Path(CFG["output_dir"]) / "runs").exists():
        raise RuntimeError(
            f"Las particiones cambiaron respecto a las guardadas en {_ppath}, y en "
            f"{CFG['output_dir']}/runs hay corridas hechas con las anteriores. Borra o renombra "
            f"{CFG['output_dir']}/ antes de continuar (sección de limpieza).")
json.dump(_part, open(_ppath, "w"))

_tr, _va = fold_split(FOLDS, 0)
print(f"\nEjemplo (grupo 0, validación = {FOLD_VIDEOS[0]}): train={len(_tr)}  val={len(_va)}  |  "
      f"test={len(HOLDOUT_IDS)} imágenes de {sorted(_vid_test)}")
if EXCLUDED_IDS:
    print(f"Excluidas del experimento: {len(EXCLUDED_IDS)} imágenes sueltas "
          f"({sorted({_video_of[i] for i in EXCLUDED_IDS})})")

# Casi-duplicados entre el pool y el test (no debería haber: son videos distintos)
if CFG["dup_check"]["enabled"]:
    _dups = near_duplicates(CFG["master_dir"], POOL_IDS, HOLDOUT_IDS, CFG["dup_check"]["max_hamming"])
    if _dups:
        print(f"\n⚠️  {len(_dups)} pares pool↔test casi idénticos (dHash ≤ {CFG['dup_check']['max_hamming']} bits). "
              f"Revísalos a ojo: en escenas de agua abierta con poca textura puede haber falsos positivos.")
        for a, b, d in sorted(_dups, key=lambda x: x[2])[:10]:
            print(f"    {d} bits  {a}  ↔  {b}")
    else:
        print("\n✓ Sin casi-duplicados entre el pool y el test.")

# COCO maestro cargado UNA sola vez y compartido por todos los folds
MASTER_COCO = COCO(str(Path(CFG["master_dir"]) / "_annotations.coco.json"))
