# -*- coding: utf-8 -*-
"""Generado desde notebooks/06_ablacion_componentes.ipynb — mismo contenido, para ejecutar en un servidor:
    python -u scripts/06_ablacion_componentes.py > 06_ablacion_componentes.log 2>&1
"""
import matplotlib
matplotlib.use("Agg")


# ────────────────────────────────────────────────────────────────────────────────────────
# # 06 · Ablación de componentes — los dos modelos que pasaron al test
# 
# Este notebook toma los dos modelos finales del experimento (el modelo final y el modelo liviano) y les **quita un componente cada vez**: la normalización, las conexiones residuales, capas, los módulos propios y la destilación. Cada versión recortada se entrena igual que la original y se compara con ella.
# 
# **Qué responde:** qué componentes sostienen el resultado, cuáles no hacen diferencia y si alguna versión más simple rinde igual o mejor.
# 
# **Cómo se hace**
# 
# 1. Se leen de `outputs/` la selección y la validación de los dos modelos completos (no se reentrenan).
# 2. Para cada modelo se construyen variantes a las que les falta **un solo componente**; todo lo demás es idéntico.
# 3. Cada variante se entrena con **la misma receta**: mismo profesor por grupo, misma semilla, mismas épocas, mismos 7 grupos (un video por grupo).
# 4. Se compara con el modelo completo **video a video**: diferencia media, intervalo de confianza del 95 % y en cuántos videos gana el completo (la medida de consistencia).
# 
# **Reglas del protocolo que se mantienen**
# 
# - Todo se evalúa en **validación** (cada video con un modelo que no lo vio). El video de test **no se usa**.
# - El modelo final de la tesis **no cambia** por lo que salga aquí. Es un análisis posterior y se reporta tal como resulte: una ablación no garantiza que la versión completa sea la mejor.
# 
# **Costo:** cada variante son 7 entrenamientos completos, reanudables, en `outputs/ablacion_componentes/runs/`. La lista se recorta en `ABL["variantes"]`.
# ────────────────────────────────────────────────────────────────────────────────────────

import os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # ← GPU a usar (antes de cargar torch)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") # entrenamiento determinista
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import shark_kd

shark_kd.preparar(globals(), "ablacion")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Modelos y componentes que se quitan
# 
# | Componente que se quita | ResNet-18 (modelo final) | ParcialNet-T (modelo liviano) | Qué se espera aprender |
# |---|---|---|---|
# | **Normalización** (`sin_norm`) | todas las GroupNorm del cuerpo → nada | todas las GroupNorm del cuerpo → nada | si la red entrena desde cero sin normalizar |
# | **Conexiones residuales** (`sin_residual`) | los bloques dejan de sumar su entrada | los bloques dejan de sumar su entrada | cuánto dependen de los atajos |
# | **Capas** (`menos_capas`) | bloques [2,2,2,2] → [1,1,1,1] | bloques [1,2,4,2] → [1,1,2,1] | si hace falta toda la profundidad |
# | **Contexto alargado** (`sin_contexto`) | — (no lo tiene) | sin los dos módulos `StripContext` | si el módulo propio aporta |
# | **Reducción *space-to-depth*** (`sin_spd`) | — (no la tiene) | `SPDDown` → conv 3×3 de paso 2 | si la reducción sin pérdida aporta |
# | **Destilación** (`sin_profesor`) | ya entrenado en el experimento | ya entrenado en el experimento | el control: mismo estudiante sin profesor |
# 
# Notas de diseño:
# 
# - En cada variante cambia **solo el cuerpo** de la red. FPN, RPN y cabezas son idénticas, igual que los datos, la semilla y las épocas.
# - Sin normalización, una red puede volverse inestable o no aprender. Si eso ocurre **es el resultado** de la ablación: la tabla lo registra (lotes con pérdida no finita y AP cercano a cero) en vez de ocultarlo.
# - Sin conexiones residuales, ParcialNet-T no puede usar su inicialización en cero del último 1×1 (la red no dejaría pasar señal); en esa variante se usa la inicialización normal.
# - `sin_profesor` no cuesta nada: son las corridas de control del experimento principal.
# ────────────────────────────────────────────────────────────────────────────────────────

ABL = {
    "dir":               f"{CFG['output_dir']}/ablacion_componentes",
    "modelos":           None,     # None = [modelo final, modelo liviano]; o una lista explícita
    "permitir_entrenar": True,     # False = solo analiza lo que ya esté entrenado
    "variantes":         None,     # None = todas; o una lista, p. ej. ["sin_norm", "sin_residual"]
}
ABL_DIR = Path(ABL["dir"]); FIG_ABL = ABL_DIR / "figuras"; FIG_ABL.mkdir(parents=True, exist_ok=True)
METRIC  = CFG["selection"]["metric"]
N_F     = CFG["n_folds"]
assert SEL, "No hay selección: ejecuta antes los pasos 03 a 05."
TAB     = SEL["table"].set_index("combo")

MODELOS = list(ABL["modelos"] or [c for c in [SEL["winner"], SEL.get("light")] if c])
ROL     = {c: "modelo" for c in MODELOS}
if SEL["winner"] in ROL: ROL[SEL["winner"]] = "modelo final"
if SEL.get("light") in ROL: ROL[SEL["light"]] = "modelo liviano"

def parts(combo):
    s, t = combo.split("←"); return s, t
def epoch_of(combo):
    return int(TAB.loc[combo, "epoch"])
def save_abl(df, name, index=False):
    df.to_csv(ABL_DIR / name, index=index); return df
def show(df, title=None, index=False):
    try:
        from IPython.display import display, Markdown
        if title: display(Markdown(f"**{title}**"))
        display(df if index else df.style.hide(axis="index"))
    except Exception:
        if title: print(f"\n{title}")
        print(df.to_string(index=index))
def savefig(fig, name):
    fig.savefig(FIG_ABL / name, dpi=160, bbox_inches="tight"); plt.show(); plt.close(fig)
def pm(v, d=4):
    v = np.asarray(v, float); return f"{v.mean():.{d}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{d}f}"
def fmt_ci(lo, hi, d=3):
    return f"[{lo:+.{d}f}, {hi:+.{d}f}]"

if ABL["variantes"] is not None:
    VARIANTES = {s: {k: v for k, v in d.items() if k in ABL["variantes"]} for s, d in VARIANTES.items()}

# Comprobación: con todos sus componentes, las versiones desmontables SON las redes originales
assert CFG["student_scratch"], "Esta ablación supone estudiantes entrenados desde cero (GroupNorm)."
for s, b in COMPLETA.items():
    if s in STUDENT_ZOO:
        assert n_params(b) == n_params(STUDENT_ZOO[s]), f"la versión desmontable no reproduce {s}"

_rows = []
for c in MODELOS:
    s, t = parts(c)
    if not VARIANTES.get(s):
        print(f"⚠️  {c}: no hay variantes definidas para '{s}' → no entra en el estudio"); continue
    b0 = n_body(COMPLETA[s])
    _rows.append({"Modelo": c, "Rol": ROL[c], "Variante": "completa", "Qué se quita": "—",
                  "Cuerpo (M)": round(b0 / 1e6, 2), "Cuerpo (%)": 100.0,
                  "Capas de normalización": n_norms(COMPLETA[s]), "Modelo completo (M)": round(n_params(COMPLETA[s]) / 1e6, 2),
                  "Entrena": "no (ya entrenado)"})
    for k, (desc, b) in VARIANTES[s].items():
        _rows.append({"Modelo": c, "Rol": ROL[c], "Variante": k, "Qué se quita": desc,
                      "Cuerpo (M)": round(n_body(b) / 1e6, 2), "Cuerpo (%)": round(100 * n_body(b) / b0, 1),
                      "Capas de normalización": n_norms(b), "Modelo completo (M)": round(n_params(b) / 1e6, 2),
                      "Entrena": f"sí ({N_F} grupos)"})
    if t != CONTROL and f"{s}←{CONTROL}" in TAB.index:
        _rows.append({"Modelo": c, "Rol": ROL[c], "Variante": "sin_profesor", "Qué se quita": "la destilación (control)",
                      "Cuerpo (M)": round(b0 / 1e6, 2), "Cuerpo (%)": 100.0,
                      "Capas de normalización": n_norms(COMPLETA[s]), "Modelo completo (M)": round(n_params(COMPLETA[s]) / 1e6, 2),
                      "Entrena": "no (ya entrenado)"})
PLAN_DF = save_abl(pd.DataFrame(_rows), "variantes.csv")
show(PLAN_DF, "Versiones que se comparan")
_n = int(PLAN_DF.Entrena.str.startswith("sí").sum())
print(f"Corridas necesarias: {_n * N_F} ({_n} variantes × {N_F} grupos).")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Entrenamiento de las variantes
# 
# Misma receta que el experimento: desde cero, mismas fases y épocas, misma semilla, mismo profesor del grupo (el que no vio el video de validación) y misma destilación. Se guarda la validación de cada época; el test no se evalúa.
# 
# Las corridas terminadas se saltan solas (`↺ ya entrenado`): la celda se puede interrumpir y relanzar.
# 
# 
# **Qué profesor enseña.** En el grupo *k* enseña el profesor afinado **sin** el video *k* (`outputs/runs/teachers/<profesor>/<k>/`), el mismo que se usó en la validación cruzada del experimento. El profesor reentrenado con los 7 videos (`.../all/`) solo sirve para el modelo final y aquí **no interviene**: usarlo sería una fuga, porque ya vio el video de validación. La celda lo comprueba antes de entrenar y detiene la ejecución si falta algún profesor por grupo, en lugar de reentrenarlo.
# ────────────────────────────────────────────────────────────────────────────────────────

def var_run_dir(s, variante, t, k):
    return f"{ABL['dir']}/runs/{s}__{variante}/{t}/fold{k}"

def check_teachers():
    """Comprueba que cada variante aprenderá del profesor CORRECTO: el del grupo k, afinado
    con los otros videos y que nunca vio el video de validación k. El profesor afinado con
    los 7 videos (carpeta .../all) es solo para el modelo final y aquí no se usa."""
    assert CFG["teacher_per_fold"], ("teacher_per_fold=False: el profesor habría visto el video de "
                                     "validación. Esta ablación exige profesores por grupo.")
    rows = []
    for t in dict.fromkeys(parts(c)[1] for c in MODELOS if VARIANTES.get(parts(c)[0])):
        if t == CONTROL: continue
        for k in range(N_F):
            d = Path(teacher_run_dir(t, k)); ck = d / teacher_ckpt_name(k)
            assert d.name == str(k) and d.name != "all", f"ruta inesperada del profesor: {d}"
            assert ck.exists() and (d / "done.json").exists(), (
                f"Falta el profesor {t} del grupo {k} ({ck}). No se reentrena aquí: revisa outputs/.")
            fold_guardado = json.load(open(d / "done.json")).get("fold")
            assert str(fold_guardado) == str(k), f"{d}: el profesor guardado es del grupo {fold_guardado}, no del {k}"
            tr, va = fold_split(FOLDS, k)
            assert not set(tr) & set(va)
            rows.append({"Profesor": t, "Grupo": k, "Video de validación (NO visto por el profesor)": FOLD_VIDEOS[k],
                         "Imágenes con que se afinó": len(tr), "Pesos": str(ck)})
    df = pd.DataFrame(rows)
    if len(df):
        save_abl(df, "profesores_usados.csv")
        show(df, "Profesor que enseña en cada grupo")
        print("✓ Cada variante aprende del profesor de su grupo, que no vio el video de validación.")
    return df

PROF_DF = check_teachers()


def run_component_ablation():
    plan = [(c, v) for c in MODELOS for v in VARIANTES.get(parts(c)[0], {})]
    total, i, t0 = len(plan) * N_F, 0, time.time()
    for c in MODELOS:
        s, t = parts(c)
        if not VARIANTES.get(s): continue
        for k in range(N_F):
            T, kd = kd_setup(t, k)                      # profesor del grupo k (ya afinado) o control
            for v, (desc, build) in VARIANTES[s].items():
                i += 1
                train_run(build, run_dir=var_run_dir(s, v, t, k), fold=k,
                          phases=CFG["student_phases"], weight_decay=CFG["student_weight_decay"],
                          teacher=T, kd_cfg=kd, seed=CFG["seed"], eval_test=False, per_image=False,
                          tag=f"ABLACIÓN [{i}/{total}] {s} {v}←{t} (val: {FOLD_VIDEOS[k]})")
                print(f"    progreso: {i}/{total} · transcurrido {(time.time() - t0) / 3600:.1f} h")
        _TEACHER_CACHE.clear(); gc.collect(); torch.cuda.empty_cache()

if ABL["permitir_entrenar"]:
    run_component_ablation()
else:
    print("permitir_entrenar = False: se analiza solo lo que ya esté entrenado.")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Resultado: ¿qué pasa al quitar cada componente?
# 
# Para cada variante se aplica la misma regla que al modelo completo: su época es la de **mejor media** entre los 7 videos y su resultado es el vector de 7 valores (uno por video) en esa época.
# 
# **Tabla principal.** Δ = completa − variante, video a video.
# 
# - Δ positivo con intervalo que **excluye el cero** → el componente **aporta**: sin él la red rinde peor.
# - Intervalo que **incluye el cero** → **no concluyente**: con 7 videos no se distingue de la completa.
# - Δ negativo con intervalo que excluye el cero → la red rinde **mejor sin ese componente**.
# 
# **Consistencia.** *Gana la completa* dice en cuántos de los 7 videos el modelo completo supera a la variante: 7/7 es un efecto consistente; 4/7 con una diferencia media grande suele venir de uno o dos videos. La tabla por video permite verlo.
# 
# **Estabilidad.** *Lotes no finitos* cuenta los pasos de entrenamiento en los que la pérdida dio infinito o NaN (sumados en los 7 grupos). Un número alto, o un AP cercano a cero, significa que esa variante **no logró entrenar**: es el resultado esperable de quitar una pieza estructural y se reporta así.
# ────────────────────────────────────────────────────────────────────────────────────────

EXTRA = ["mask_AP", "bbox_AP50", "recall", "precision"]

def variant_result(s, variante, t):
    """(época de mejor media, vector por video, {métrica: vector}, lotes no finitos) de una variante."""
    hist, bad = {}, 0
    for k in range(N_F):
        p = Path(var_run_dir(s, variante, t, k)) / "done.json"
        if not p.exists(): return None
        hs = json.load(open(p)).get("history", [])
        hist[k] = {h["epoch"]: h for h in hs}
        bad += int(sum(h.get("train_n_nonfinite", 0) or 0 for h in hs))
    tab = pd.DataFrame({k: {ep: (h.get(f"val_{METRIC}") or 0.0) for ep, h in hk.items()} for k, hk in hist.items()}).dropna(axis=0)
    if tab.empty: return None
    E = int(tab.mean(axis=1).idxmax())
    extra = {m: np.array([hist[k][E].get(f"val_{m}", np.nan) for k in range(N_F)], float) for m in EXTRA}
    return E, tab.loc[E].to_numpy(float), extra, bad

def combo_extra(c, m):
    g = ST_EP[(ST_EP.combo == c) & (ST_EP.epoch == epoch_of(c))].set_index("fold")[f"val_{m}"]
    return g.reindex(range(N_F)).to_numpy(float)

def lectura(st):
    return ("el componente aporta" if st["diff_lo"] > 0 else
            ("rinde mejor sin él" if st["diff_hi"] < 0 else "no concluyente"))

RES, _rows, _pv = {}, [], []          # RES[modelo] = [(clave, descripción, vector)]
for c in MODELOS:
    s, t = parts(c)
    if not VARIANTES.get(s): continue
    full = np.asarray(SEL["vectors"][c], float); b0 = n_body(COMPLETA[s])
    RES[c] = [("completa", "arquitectura completa", full)]
    _rows.append({"Modelo": c, "Variante": "completa", "Qué se quita": "—", "Cuerpo (%)": 100.0, "Época": epoch_of(c),
                  METRIC: pm(full), **{m: round(float(np.nanmean(combo_extra(c, m))), 4) for m in EXTRA},
                  "Δ completa − variante": "—", "IC 95 %": "—", "Gana la completa": "—", "p Wilcoxon": "—",
                  "Lotes no finitos": "—", "Lectura": "referencia"})
    for v, (desc, build) in VARIANTES[s].items():
        r = variant_result(s, v, t)
        if r is None:
            print(f"  {c} · {v}: faltan grupos por entrenar → no entra en la tabla"); continue
        E, vec, extra, bad = r
        RES[c].append((v, desc, vec)); st = paired_comparison(full, vec)
        _rows.append({"Modelo": c, "Variante": v, "Qué se quita": desc,
                      "Cuerpo (%)": round(100 * n_body(build) / b0, 1), "Época": E, METRIC: pm(vec),
                      **{m: round(float(np.nanmean(extra[m])), 4) for m in EXTRA},
                      "Δ completa − variante": round(st["diff_mean"], 4), "IC 95 %": fmt_ci(st["diff_lo"], st["diff_hi"]),
                      "Gana la completa": f"{st['gana']}/{N_F}", "p Wilcoxon": round(st["p_wilcoxon"], 4),
                      "Lotes no finitos": bad, "Lectura": lectura(st)})
    cc = f"{s}←{CONTROL}"
    if t != CONTROL and cc in TAB.index:                    # control del experimento: sin destilación
        vec = np.asarray(SEL["vectors"][cc], float); st = paired_comparison(full, vec)
        RES[c].append(("sin_profesor", "sin destilación (control)", vec))
        _rows.append({"Modelo": c, "Variante": "sin_profesor", "Qué se quita": "la destilación (control del experimento)",
                      "Cuerpo (%)": 100.0, "Época": epoch_of(cc), METRIC: pm(vec),
                      **{m: round(float(np.nanmean(combo_extra(cc, m))), 4) for m in EXTRA},
                      "Δ completa − variante": round(st["diff_mean"], 4), "IC 95 %": fmt_ci(st["diff_lo"], st["diff_hi"]),
                      "Gana la completa": f"{st['gana']}/{N_F}", "p Wilcoxon": round(st["p_wilcoxon"], 4),
                      "Lotes no finitos": "—", "Lectura": lectura(st)})
    for k, desc, vec in RES[c]:
        _pv.append({"Modelo": c, "Variante": k, **{v: round(x, 4) for v, x in zip(FOLD_VIDEOS, vec)},
                    "media": round(float(vec.mean()), 4)})

COMP_DF  = save_abl(pd.DataFrame(_rows), "ablacion_componentes.csv")
VIDEO_DF = save_abl(pd.DataFrame(_pv), "ablacion_componentes_por_video.csv")
_cons = []
for c in RES:
    show(COMP_DF[COMP_DF.Modelo == c].drop(columns="Modelo"),
         f"{c} ({ROL[c]}) — {METRIC} de validación, media ± DE entre {N_F} videos · Δ = completa − variante")
    show(VIDEO_DF[VIDEO_DF.Modelo == c].drop(columns="Modelo"), f"{c} — {METRIC} por video")
    if len(RES[c]) >= 3:
        M = pd.DataFrame(np.stack([v for _, _, v in RES[c]]), index=[k for k, _, _ in RES[c]], columns=FOLD_VIDEOS)
        fr = friedman_analysis(M); best = M.idxmax(axis=0).tolist()
        _cons.append({"Modelo": c, "Versiones comparadas": len(M),
                      "Videos donde gana la completa": f"{best.count('completa')}/{N_F}",
                      "Rango medio de la completa": round(float(fr["mean_rank"]["completa"]), 2),
                      "Mejor versión por media": M.mean(axis=1).idxmax(),
                      "Friedman p": round(fr["p"], 4), "W de Kendall": round(fr["W"], 2)})
CONS_DF = save_abl(pd.DataFrame(_cons), "ablacion_componentes_consistencia.csv")
if len(CONS_DF):
    show(CONS_DF, "Consistencia entre videos")
    print("  Rango medio: 1 = la mejor en todos los videos. W de Kendall: 0 = cada video ordena las versiones de "
          "forma distinta · 1 = todos las ordenan igual.")
print(f"  Con {N_F} pares, el p de Wilcoxon no puede bajar de {2 / 2 ** N_F:.4f}: lo informativo es Δ y su intervalo.")

# ── Figuras ──
_con = [c for c in RES if len(RES[c]) > 1]
if _con:
    fig, axes = plt.subplots(1, len(_con), figsize=(6.6 * len(_con), 0.55 * max(len(RES[c]) for c in _con) + 2.0), squeeze=False)
    for ax, c in zip(axes[0], _con):
        for i, (k, desc, v) in enumerate(RES[c]):
            ax.barh(i, v.mean(), xerr=v.std(ddof=1), capsize=3, alpha=.85,
                    color="#D55E00" if k == "completa" else ("#666666" if k == "sin_profesor" else "#0072B2"))
            ax.scatter(v, [i] * len(v), s=10, color="black", alpha=.5, zorder=3)
        ax.set_yticks(range(len(RES[c]))); ax.set_yticklabels([d for _, d, _ in RES[c]], fontsize=7.5)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
        ax.set_xlabel(f"{METRIC} (validación) · barra = media ± DE · puntos = videos")
        ax.set_title(f"{c} ({ROL[c]})", fontsize=10)
    savefig(fig, "ablacion_componentes.png")

    fig, axes = plt.subplots(1, len(_con), figsize=(6.6 * len(_con), 0.55 * max(len(RES[c]) for c in _con) + 2.0), squeeze=False)
    for ax, c in zip(axes[0], _con):
        full = RES[c][0][2]; labs = []
        for i, (k, desc, vec) in enumerate(RES[c][1:]):
            st = paired_comparison(full, vec)
            col = "#009E73" if st["diff_lo"] > 0 else ("#D55E00" if st["diff_hi"] < 0 else "#666666")
            ax.errorbar([st["diff_mean"]], [i], xerr=[[st["diff_mean"] - st["diff_lo"]], [st["diff_hi"] - st["diff_mean"]]],
                        fmt="o", color=col, capsize=4, lw=2)
            ax.scatter(full - vec, [i] * N_F, s=12, color="black", alpha=.4); labs.append(desc)
        ax.axvline(0, color="black", lw=.8); ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=7.5)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
        ax.set_xlabel(f"Δ {METRIC} = completa − variante · IC 95 % · puntos = videos\n(a la derecha de 0: quitar el componente empeora)")
        ax.set_title(c, fontsize=10)
    savefig(fig, "ablacion_componentes_diferencias.png")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Cómo leer el resultado y qué limitaciones declarar
# 
# **Lectura**
# 
# - **"El componente aporta"** (Δ positivo, intervalo sin el cero, gana en casi todos los videos): la pieza está justificada por los datos.
# - **"No concluyente"**: la redacción correcta es "quitar X no produjo una diferencia detectable con 7 videos". No equivale a decir que la pieza sobra: hay que mirar el tamaño de Δ y de su intervalo.
# - **"Rinde mejor sin él"**: es un resultado válido. Se reporta como hallazgo y como trabajo futuro; el modelo final de la tesis no se cambia a posteriori.
# - **La variante no entrena** (AP cercano a cero o muchos lotes no finitos): el componente es estructural. Suele pasar al quitar la normalización o las conexiones residuales en redes entrenadas desde cero.
# 
# **Limitaciones**
# 
# - **Siete videos.** Cada comparación tiene 7 pares; los intervalos son anchos y diferencias de pocos puntos no se pueden confirmar ni descartar.
# - **Una semilla.** Parte de la diferencia puede deberse a la variación entre repeticiones del mismo entrenamiento, que aquí no se mide.
# - **Un componente cada vez.** No se prueban combinaciones (por ejemplo, sin normalización y con menos capas a la vez), así que no se miden interacciones.
# - **Misma receta para todas.** Las variantes usan los hiperparámetros ajustados para la arquitectura completa; una variante podría rendir algo mejor con una tasa de aprendizaje propia. Es la convención habitual en ablación, pero favorece a la completa.
# - **Época elegida en la misma validación**, para cada variante por separado, igual que en el experimento. Los valores absolutos son algo optimistas.
# - **Solo validación.** Las variantes no se evalúan en el video de test, ya usado para el modelo final.
# - **Análisis posterior.** Las variantes se definieron después de conocer los resultados del experimento principal.
# - **Solo cambia el cuerpo de la red.** FPN, RPN y cabezas son iguales en todas las variantes.
# ────────────────────────────────────────────────────────────────────────────────────────

_rows = []
for c in RES:
    sub = COMP_DF[(COMP_DF.Modelo == c) & (COMP_DF.Variante != "completa")]
    if not len(sub): continue
    d = sub["Δ completa − variante"].astype(float)
    r = {"Modelo": c, "Rol": ROL[c], f"Completa: {METRIC}": pm(RES[c][0][2]),
         "Componentes que aportan (IC sin el cero)": f"{(sub.Lectura == 'el componente aporta').sum()} de {len(sub)}",
         "No concluyentes": int((sub.Lectura == "no concluyente").sum()),
         "Rinde mejor sin él": int((sub.Lectura == "rinde mejor sin él").sum()),
         "Componente más importante": f"{sub.loc[d.idxmax(), 'Variante']}: Δ = {d.max():+.4f} {sub.loc[d.idxmax(), 'IC 95 %']}",
         "Componente menos importante": f"{sub.loc[d.idxmin(), 'Variante']}: Δ = {d.min():+.4f} {sub.loc[d.idxmin(), 'IC 95 %']}"}
    if len(CONS_DF) and c in set(CONS_DF.Modelo):
        cr = CONS_DF.set_index("Modelo").loc[c]
        r["Videos donde gana la completa"] = cr["Videos donde gana la completa"]
        r["Mejor versión por media"] = cr["Mejor versión por media"]
    _rows.append(r)
RESUMEN_DF = save_abl(pd.DataFrame(_rows), "resumen_ablacion_componentes.csv")
if len(RESUMEN_DF): show(RESUMEN_DF.set_index("Modelo").T, "Resumen", index=True)

json.dump({"modelos": list(RES), "roles": ROL, "metrica": METRIC, "n_videos": N_F,
           "variantes": {s: {k: d for k, (d, _) in v.items()} for s, v in VARIANTES.items()},
           "generado": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(ABL_DIR / "manifest_ablacion_componentes.json", "w"), indent=2, default=str, ensure_ascii=False)
print(f"\nTodo guardado en {ABL_DIR}/")
for p in sorted(ABL_DIR.glob("*.csv")): print("  ", p.name)
for p in sorted(FIG_ABL.glob("*.png")): print("   figuras/" + p.name)
