# -*- coding: utf-8 -*-
"""Generado desde notebooks/05_modelo_final_y_test.ipynb — mismo contenido, para ejecutar en un servidor:
    python -u scripts/05_modelo_final_y_test.py > 05_modelo_final_y_test.log 2>&1
"""
import matplotlib
matplotlib.use("Agg")


# ────────────────────────────────────────────────────────────────────────────────────────
# # 05 · Modelo final y evaluación única en test
# 
# 1. Reentrena desde cero, con los 7 videos y hasta la época fijada en validación, los modelos elegidos en el paso 04 y sus referencias (el mismo estudiante sin destilación y el profesor).
# 2. Elige el **threshold operativo** de cada modelo con las predicciones de validación.
# 3. Evalúa en el video de **test**, con intervalos por *bootstrap* de bloques y diferencias pareadas.
# 4. Exporta el modelo final y genera las figuras.
# 
# Al empezar se recalcula la selección desde `outputs/` (misma regla, solo validación) y se comprueba que hay corridas completas.
# ────────────────────────────────────────────────────────────────────────────────────────

import os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # ← GPU a usar (antes de cargar torch)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") # entrenamiento determinista
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import shark_kd

shark_kd.preparar(globals(), "final")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Modelo final
# 
# La arquitectura elegida en validación se **reentrena con los 7 videos juntos**, hasta su época representativa *E* y con el mismo scheduler. Su profesor se afina también con los 7 videos. Es la práctica habitual: la validación cruzada sirve para elegir, y el modelo que se entrega usa todos los datos disponibles.
# 
# Se entrenan además las **referencias** declaradas en `CFG["final"]["references"]`: el mismo estudiante sin destilación (en su propia época *E*) y el profesor del ganador. No participan en ninguna decisión; sirven para poner el resultado de test en contexto.
# 
# Con `"ligero"` se entrena también el **modelo liviano**: entre las arquitecturas que no se distinguen del pivote, la de menos parámetros (si sobreviven varias configuraciones de esa arquitectura, la de mejor media en validación). Responde a otra pregunta que el modelo final: cuánto rendimiento se conserva con la red más pequeña que la validación no permite descartar. "No se distingue" no significa "equivalente": su diferencia con el pivote y el intervalo están en la tabla de selección.
# 
# En esta etapa no hay validación con la que elegir nada: se guardan los pesos de la última época.
# ────────────────────────────────────────────────────────────────────────────────────────

FINAL, REFS = build_final_models() if SEL else (None, [])

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Threshold operativo (elegido en validación)
# 
# El AP no depende del threshold; precisión, recall, F1 y mIoU sí. Se elige el que maximiza F1 con predicciones **fuera de muestra** de la validación cruzada: cada video se predice con el modelo que se entrenó sin él, y se suman los aciertos y errores de los 7 videos. El test no interviene.
# ────────────────────────────────────────────────────────────────────────────────────────

SWEEP, BEST_THRESH = {}, {}
if FINAL:
    print(f"Threshold operativo elegido en VALIDACIÓN (suma de los {CFG['n_folds']} videos, cada uno "
          f"predicho por el modelo que no lo vio):")
    for e in [FINAL] + REFS:
        if e["student"] is not None:
            fn = lambda k, _e=e: load_run_model(STUDENTS[_e["student"]],
                                                student_run_dir(_e["student"], _e["teacher"], k))
        elif CFG["teacher_per_fold"]:
            fn = lambda k, _e=e: load_run_model(
                lambda nc, s, _n=_e["teacher"]: build_teacher(_n, nc, s),
                teacher_run_dir(_e["teacher"], k), ckpt=teacher_ckpt_name(k))
        else:
            continue          # sin profesor por grupo no hay predicciones fuera de muestra del profesor
        SWEEP[e["combo"]], BEST_THRESH[e["combo"]] = oof_threshold_sweep(fn, e["combo"])
    for e in [FINAL] + REFS:
        e["threshold"] = BEST_THRESH.get(e["combo"], CFG["nms"]["prf_thresh"])
    json.dump({"sweep": SWEEP, "best_thresh": BEST_THRESH},
              open(f"{CFG['output_dir']}/threshold_sweep.json", "w"), indent=2)
    print("\n(El estudiante usa los checkpoints best.pth de la validación cruzada: la época puede "
          "diferir un poco de la del modelo final, pero ningún dato de test interviene.)")

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Evaluación única en test
# 
# El modelo final y las referencias se evalúan en el video de test. Se reporta:
# 
# * todas las métricas de AP y, al threshold elegido en validación, precisión, recall, F1 y mIoU;
# * el **intervalo de confianza del 95 %** del AP50 (bootstrap por bloques de frames consecutivos);
# * la **diferencia** entre el modelo final y cada referencia, con su intervalo (bootstrap pareado: los mismos remuestreos para ambos modelos);
# * parámetros, latencia y GFLOPs.
# 
# Estos números no cambian ninguna decisión. Si el resultado de test es peor que el de validación, se reporta así.
# ────────────────────────────────────────────────────────────────────────────────────────

if FINAL:
    TEST_DF, TEST_DIFF_DF, TEST_BOOT = test_evaluation()
    TEST_TABLE = test_table(TEST_DF)
    TEST_TABLE.to_csv(f"{CFG['output_dir']}/tabla_test.csv", index=False)
    try:
        from IPython.display import display, Markdown
        display(Markdown("### Resultado en test (evaluación única)"))
        display(TEST_TABLE.style.hide(axis="index"))
        if len(TEST_DIFF_DF):
            display(Markdown("### Diferencias en test frente a las referencias"))
            display(TEST_DIFF_DF.style.hide(axis="index"))
    except Exception:
        print(TEST_TABLE.to_string(index=False))
    _v = SEL["table"].set_index("combo").loc[FINAL["combo"]]
    print(f"\nValidación cruzada del modelo final: {SEL['metric']} = {_v['mean']:.4f} ± {_v['std']:.4f} "
          f"(media ± DE entre {CFG['n_folds']} videos) · test: {TEST_DF.loc[0, SEL['metric']]:.4f}")
else:
    TEST_DF = TEST_DIFF_DF = TEST_TABLE = pd.DataFrame(); TEST_BOOT = {}

# ────────────────────────────────────────────────────────────────────────────────────────
# ## Exportación del modelo final
# 
# `outputs/final/` queda con los pesos, un manifiesto con la configuración completa, las particiones (qué imágenes hay en cada grupo y en el test), la selección, el threshold y las métricas de validación y de test, y el historial de validación de la arquitectura.
# ────────────────────────────────────────────────────────────────────────────────────────

EXPORT_DIR = export_final()

# ────────────────────────────────────────────────────────────────────────────────────────
# # Visualización
# 
# Tabla resumen, mapa arquitectura × video, rangos medios de Friedman, forest plot **pareado** frente al pivote (con un punto por video), ganancia de la destilación frente al control, barras y boxplots en validación, perfil por video, correlación profesor→estudiante, barrido del threshold, resultado de test con su intervalo y todas las curvas por época.
# ────────────────────────────────────────────────────────────────────────────────────────

# ───────────────── Estilo: fondo blanco, paleta apta para daltonismo ─────────────────
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#444444", "axes.labelcolor": "#222222", "text.color": "#222222",
    "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "figure.dpi": 110,
})
PALETTE_C = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#666666"]
T_COLOR   = {t: PALETTE_C[i % len(PALETTE_C)] for i, t in enumerate(TEACHER_NAMES)}
T_COLOR[CONTROL] = "#222222"                                   # control sin destilación: negro
S_MARK    = {s: m for s, m in zip(STUDENT_NAMES, ["o", "s", "^", "D"])}
S_LINE    = {s: l for s, l in zip(STUDENT_NAMES, ["-", "--", ":", "-."])}
FIGDIR    = Path(CFG["output_dir"]) / "figuras"; FIGDIR.mkdir(parents=True, exist_ok=True)
METRIC    = CFG["selection"]["metric"]
COMBOS    = list(ARCH_DF.combo) if len(ARCH_DF) else []
EPOCH_OF  = {r.combo: int(r.epoch) for _, r in ARCH_DF.iterrows()} if len(ARCH_DF) else {}
C_PIV, C_KEEP, C_WORSE = "#D55E00", "#009E73", "#888888"

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_title(title, fontsize=11); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

def save(fig, name):
    fig.savefig(FIGDIR / f"{name}.png", bbox_inches="tight")

def parts(combo):
    s, t = combo.split("←"); return s, t

def val_vals(combo, metric=METRIC):
    """Vector de n_folds valores de VALIDACIÓN (uno por video) de la arquitectura en su época E."""
    ep = EPOCH_OF.get(combo)
    g = ST_EP[(ST_EP.combo == combo) & (ST_EP.epoch == ep)].sort_values("fold")
    return g[f"val_{metric}"].to_numpy(float)

def student_grid(n, w=7.2, h=4.0, sharey=False):
    """Una gráfica por estudiante, en filas de 2 como máximo. Devuelve (fig, lista de ejes)."""
    ncols = min(2, n); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), sharey=sharey, squeeze=False)
    axes = list(axes.flatten())
    for a in axes[n:]: a.axis("off")
    return fig, axes[:n]

def short(v, n=14):
    return v if len(v) <= n else v[: n - 1] + "…"


# ═══════════ 1. Curvas por época (media ± DE entre videos) con la época E marcada ═══════════
def plot_epoch_curve(col, ax=None, student=None, title=None, mark_epoch=True):
    students = [student] if student else STUDENT_NAMES
    made = False
    fig, axes = (None, [ax]) if ax is not None else student_grid(len(students))
    for a, s in zip(axes, students):
        style_ax(a, title or f"{STUDENT_LABEL.get(s, s)} — {col}", "Época", col)
        for t in KD_SOURCES:
            g = ST_EP[(ST_EP.model == s) & (ST_EP.teacher == t)]
            if not len(g) or col not in g: continue
            agg = g.groupby("epoch")[col].agg(["mean", "std"]).reset_index()
            if not len(agg) or agg["mean"].isna().all(): continue
            made = True
            a.plot(agg.epoch, agg["mean"], color=T_COLOR[t], lw=1.7, label=t,
                   ls="--" if t == CONTROL else "-")
            a.fill_between(agg.epoch, agg["mean"] - agg["std"].fillna(0),
                           agg["mean"] + agg["std"].fillna(0), color=T_COLOR[t], alpha=0.10)
            ep = EPOCH_OF.get(f"{s}←{t}")
            if mark_epoch and ep is not None and col.startswith("val_") and (agg.epoch == ep).any():
                a.scatter([ep], [agg.loc[agg.epoch == ep, "mean"].values[0]],
                          color=T_COLOR[t], marker="*", s=140, edgecolors="black", zorder=5)
        a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        a.legend(fontsize=7, ncol=3)
    if fig is not None:
        if not made: plt.close(fig); return False
        fig.suptitle(f"{col} — media ± DE entre {CFG['n_folds']} videos (★ = época representativa)", fontsize=12)
        plt.tight_layout(); save(fig, f"curva_{col}"); plt.show()
    return made


def plot_all_epoch_curves():
    if not len(ST_EP): print("Sin historial todavía."); return
    train_cols = [c for c in ST_EP.columns if c.startswith("train_")
                  and ST_EP[c].dtype != object and c not in ("train_n_batches",)]
    val_cols   = [f"val_{k}" for k in METRIC_KEYS if f"val_{k}" in ST_EP.columns] + ["lr"]
    print(f"\n{'═'*70}\n  Curvas de ENTRENAMIENTO ({len(train_cols)} series)\n{'═'*70}")
    for c in train_cols: plot_epoch_curve(c)
    print(f"\n{'═'*70}\n  Curvas de VALIDACIÓN ({len(val_cols)} series)\n{'═'*70}")
    for c in val_cols:   plot_epoch_curve(c)


# ═══════════ 2. Arquitecturas en validación: barras + un punto por video ═══════════
def plot_arch_bars(metric=METRIC):
    combos = [c for c in COMBOS if len(val_vals(c, metric))]
    if not combos: return
    fig, axes = student_grid(len(STUDENT_NAMES), 7.2, 4.2, sharey=True)
    for a, s in zip(axes, STUDENT_NAMES):
        cs = sorted([c for c in combos if parts(c)[0] == s], key=lambda c: -val_vals(c, metric).mean())
        if not cs: a.axis("off"); continue
        means = [val_vals(c, metric).mean() for c in cs]
        stds  = [val_vals(c, metric).std(ddof=1) if len(val_vals(c, metric)) > 1 else 0 for c in cs]
        labels = [f"{parts(c)[1]}\n(ép.{EPOCH_OF.get(c, '?')})" for c in cs]
        style_ax(a, STUDENT_LABEL.get(s, s), "", metric)
        bars = a.bar(range(len(cs)), means, yerr=stds, capsize=4,
                     color=[T_COLOR[parts(c)[1]] for c in cs], edgecolor="#333", alpha=0.85)
        for i, c in enumerate(cs):
            v = val_vals(c, metric); a.scatter([i] * len(v), v, color="white", edgecolors="black", s=16, zorder=5)
            if parts(c)[1] == CONTROL: bars[i].set_hatch("//")
            if c == SEL["pivot"]: bars[i].set_edgecolor(C_PIV); bars[i].set_linewidth(2.5)
        a.set_xticks(range(len(cs))); a.set_xticklabels(labels, fontsize=8)
    fig.suptitle(f"{metric} en VALIDACIÓN (época representativa) — media ± DE; puntos = videos; "
                 f"rayado = sin destilación", fontsize=12)
    plt.tight_layout(); save(fig, f"barras_val_{metric}"); plt.show()


def plot_arch_box(metric=METRIC):
    combos = [c for c in COMBOS if len(val_vals(c, metric))]
    if not combos: return
    fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(combos)), 4.6))
    style_ax(ax, f"{metric} en validación — distribución entre videos", "", metric)
    bp = ax.boxplot([val_vals(c, metric) for c in combos], patch_artist=True,
                    widths=0.65, medianprops=dict(color="black"))
    for b, c in zip(bp["boxes"], combos):
        b.set_facecolor(T_COLOR[parts(c)[1]]); b.set_alpha(0.55)
        if c == SEL["pivot"]: b.set_edgecolor(C_PIV); b.set_linewidth(2.2)
        elif c in SEL["kept"]: b.set_edgecolor(C_KEEP); b.set_linewidth(1.6)
    ax.set_xticks(range(1, len(combos) + 1)); ax.set_xticklabels(combos, rotation=40, ha="right")
    plt.tight_layout(); save(fig, f"box_val_{metric}"); plt.show()


# ═══════════ 3. Arquitectura × video (el desbalance y los videos difíciles, a la vista) ═══════════
def plot_arch_video_heatmap():
    M = SEL["matrix"].loc[COMBOS]
    fig, ax = plt.subplots(figsize=(1.25 * M.shape[1] + 3.5, 0.42 * M.shape[0] + 2))
    im = ax.imshow(M.to_numpy(float), cmap="viridis", aspect="auto")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([f"{short(v)}\n(n={len(FOLDS[k])})" for k, v in enumerate(FOLD_VIDEOS)], fontsize=8)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(
        [c + ("  ◀ pivote" if c == SEL["pivot"] else "") for c in M.index], fontsize=8)
    lo, hi = np.nanmin(M.to_numpy(float)), np.nanmax(M.to_numpy(float))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v < (lo + hi) / 2 else "black")
    ax.set_title(f"{METRIC} de validación por arquitectura y video (época representativa)", fontsize=11)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout(); save(fig, "heatmap_arquitectura_x_video"); plt.show()


# ═══════════ 4. Rangos medios de Friedman ═══════════
def plot_mean_ranks():
    fr = SEL["friedman"]; t = ARCH_DF.sort_values("mean_rank")
    fig, ax = plt.subplots(figsize=(8.5, 0.4 * len(t) + 2))
    style_ax(ax, f"Rango medio entre los {fr['N']} videos (1 = la mejor en todos) — "
                 f"Friedman p = {fr['p']:.4f}, W = {fr['W']:.2f}", "Rango medio", "")
    cols = [C_PIV if r.es_pivote else (C_KEEP if r.sobrevive else C_WORSE) for _, r in t.iterrows()]
    ax.barh(range(len(t)), t.mean_rank, color=cols, edgecolor="#333", alpha=0.85)
    ax.set_yticks(range(len(t))); ax.set_yticklabels(t.combo, fontsize=8); ax.invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_PIV, C_KEEP, C_WORSE)]
    ax.legend(handles, ["pivote", "no se distingue del pivote", "peor (p < α)"], fontsize=8, loc="lower right")
    plt.tight_layout(); save(fig, "rangos_medios"); plt.show()


# ═══════════ 5. Forest plot PAREADO: diferencia frente al pivote, video a video ═══════════
def plot_forest():
    tab = ARCH_DF[~ARCH_DF.es_pivote].sort_values("diff_mean", ascending=False)
    if not len(tab): return
    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(tab) + 2.4))
    style_ax(ax, f"Diferencia pareada frente al pivote ({SEL['pivot']}) — {METRIC} de validación",
             f"Δ = pivote − arquitectura (positivo = el pivote es mejor) · barra = IC 95 % · puntos = videos", "")
    piv = SEL["vectors"][SEL["pivot"]]
    for i, (_, r) in enumerate(tab.iterrows()):
        col = C_KEEP if r.sobrevive else C_PIV
        d = piv - SEL["vectors"][r.combo]
        ax.scatter(d, np.full(len(d), i) + 0.18, s=10, color="#999999", zorder=2)
        ax.errorbar(r.diff_mean, i, xerr=[[r.diff_mean - r.diff_lo], [r.diff_hi - r.diff_mean]],
                    fmt=S_MARK.get(r.student, "o"), color=col, capsize=3, ms=7, zorder=3)
        ax.text(0.995, i, f"gana {int(r.gana)}/{CFG['n_folds']} · p={r.p_holm:.3f}",
                transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=col)
    ax.axvline(0, color="#444", ls="--", lw=1.2)
    x0, x1 = ax.get_xlim(); ax.set_xlim(x0, x1 + 0.28 * (x1 - x0))      # espacio para las etiquetas
    ax.set_yticks(range(len(tab))); ax.set_yticklabels([f"{c} (ép.{e})" for c, e in zip(tab.combo, tab.epoch)], fontsize=8)
    ax.invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
               [(C_KEEP, "no se distingue del pivote"), (C_PIV, "peor (p < α)")]]
    ax.legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False)
    plt.tight_layout(); save(fig, "forest_pivote"); plt.show()


# ═══════════ 6. Ganancia de la destilación frente al control ═══════════
def plot_kd_gain():
    if not CFG["include_control"] or not len(KD_GAIN_DF): return
    fig, axes = student_grid(len(STUDENT_NAMES), 6.6, 4.2, sharey=True)
    for a, s in zip(axes, STUDENT_NAMES):
        base = SEL["vectors"].get(f"{s}←{CONTROL}")
        ts = [t for t in TEACHER_NAMES if f"{s}←{t}" in SEL["vectors"]]
        if base is None or not ts: a.axis("off"); continue
        style_ax(a, f"{STUDENT_LABEL.get(s, s)}", "", f"Δ {METRIC} (con profesor − sin profesor)")
        for i, t in enumerate(ts):
            st = paired_comparison(SEL["vectors"][f"{s}←{t}"], base)
            d = SEL["vectors"][f"{s}←{t}"] - base
            a.scatter(np.full(len(d), i) + 0.15, d, s=12, color="#999999", zorder=2)
            a.errorbar(i, st["diff_mean"], yerr=[[st["diff_mean"] - st["diff_lo"]], [st["diff_hi"] - st["diff_mean"]]],
                       fmt="o", color=T_COLOR[t], capsize=4, ms=8, zorder=3)
        a.axhline(0, color="#444", ls="--", lw=1.2)
        a.set_xticks(range(len(ts))); a.set_xticklabels(ts, fontsize=8)
    fig.suptitle("Ganancia de la destilación frente al mismo estudiante sin profesor "
                 "(media e IC 95 %; puntos = videos)", fontsize=12)
    plt.tight_layout(); save(fig, "ganancia_destilacion"); plt.show()


# ═══════════ 7. ¿Mejor profesor ⇒ mejor estudiante? (ambos en validación) ═══════════
def plot_teacher_vs_student():
    tmean = {t: teacher_val_score(t, METRIC) for t in CFG["teacher_names"]}
    tmean = {t: v for t, v in tmean.items() if np.isfinite(v)}
    if len(tmean) < 3: print("Se necesitan ≥3 profesores para la correlación."); return
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    style_ax(ax, "¿Mejor profesor ⇒ mejor estudiante?", f"{METRIC} del profesor (validación, media entre videos)",
             f"{METRIC} del estudiante (validación, época E)")
    for s in STUDENT_NAMES:
        xs, ys, names = [], [], []
        for t in tmean:
            v = val_vals(f"{s}←{t}")
            if len(v): xs.append(tmean[t]); ys.append(v.mean()); names.append(t)
        if len(xs) < 3: continue
        xs, ys = np.array(xs), np.array(ys); rho, p = stats.spearmanr(xs, ys)
        ax.scatter(xs, ys, s=70, marker=S_MARK.get(s, "o"), label=f"{STUDENT_LABEL.get(s, s)} (ρ={rho:+.2f}, p={p:.3f})")
        if np.ptp(xs) > 0:
            m, b = np.polyfit(xs, ys, 1); xr = np.linspace(xs.min(), xs.max(), 10); ax.plot(xr, m * xr + b, ls=":", lw=1.3)
        for t, x, y in zip(names, xs, ys): ax.annotate(t, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.legend(fontsize=8); plt.tight_layout(); save(fig, "profesor_vs_estudiante"); plt.show()


# ═══════════ 8. Perfil por video ═══════════
def plot_fold_profile():
    if not COMBOS: return
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    style_ax(ax, f"{METRIC} de validación por video (época representativa) — ¿hay videos difíciles?", "", METRIC)
    for c in COMBOS:
        s, t = parts(c); v = val_vals(c)
        ax.plot(range(len(v)), v, color=T_COLOR[t], ls=S_LINE.get(s, "-"), marker=S_MARK.get(s, "o"),
                ms=4, lw=1.2, alpha=0.8, label=c)
    med = SEL["matrix"].loc[COMBOS].mean(axis=0).to_numpy()
    ax.plot(range(len(med)), med, color="black", lw=2.6, label="media de todas")
    ax.set_xticks(range(len(FOLD_VIDEOS)))
    ax.set_xticklabels([f"{short(v)}\n(n={len(FOLDS[k])})" for k, v in enumerate(FOLD_VIDEOS)], fontsize=8)
    ax.legend(fontsize=6.5, ncol=4)
    plt.tight_layout(); save(fig, "perfil_por_video"); plt.show()


# ═══════════ 9. Tabla resumen ═══════════
def summary_table_fig():
    rows = []
    for _, r in ARCH_DF.iterrows():
        rol = "PIVOTE" if r.es_pivote else ("no se distingue" if r.sobrevive else "peor")
        rows.append([r.combo + (" ★" if r.modelo_final else ""), int(r.epoch), rol,
                     f"{r['mean']:.4f} ± {r['std']:.3f}", f"{r.mean_rank:.2f}",
                     "—" if r.es_pivote else f"{r.diff_mean:+.4f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]",
                     "—" if r.es_pivote else f"{r.p_holm:.3f}"])
    fig, ax = plt.subplots(figsize=(12.5, 0.42 * len(rows) + 1.6)); ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=["Arquitectura", "Época", "Selección", f"val {METRIC}",
                                             "Rango medio", "Δ vs pivote [IC 95 %]", "p Holm"],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.6)
    for (rr, cc), cell in tbl.get_celld().items():
        if rr == 0: cell.set_facecolor("#0072B2"); cell.set_text_props(color="white", fontweight="bold")
        else:
            rol = rows[rr - 1][2]
            cell.set_facecolor("#ffe9d6" if rol == "PIVOTE" else ("#e6f5ef" if rol == "no se distingue"
                               else ("#f5f6f7" if rr % 2 == 0 else "white")))
        cell.set_edgecolor("#cccccc")
    ax.set_title(f"Resumen de la selección — validación, media ± DE sobre {CFG['n_folds']} videos "
                 f"(★ = modelo final; prueba: {CFG['selection']['test']})", fontsize=12, pad=14)
    plt.tight_layout(); save(fig, "tabla_resumen"); plt.show()


# ═══════════ 10. Threshold operativo (validación fuera de muestra) ═══════════
def plot_threshold_sweep(res_by_model):
    if not res_by_model: return
    keys = [("precision", "Precisión"), ("recall", "Recall"), ("f1", "F1"), ("mean_iou", "mIoU (TP)")]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, (k, t) in zip(axes, keys):
        style_ax(ax, t, "score threshold", k)
        for i, (name, res) in enumerate(res_by_model.items()):
            ts = sorted(float(x) for x in res)
            ax.plot(ts, [res[str(x)][k] for x in ts], marker="o", lw=1.7,
                    color=PALETTE_C[i % len(PALETTE_C)], label=name)
        ax.legend(fontsize=8)
    fig.suptitle(f"Barrido del threshold en validación (predicciones fuera de muestra, "
                 f"{CFG['n_folds']} videos sumados)", fontsize=12)
    plt.tight_layout(); save(fig, "threshold_sweep"); plt.show()


# ═══════════ 11. Resultado en test con su intervalo ═══════════
def plot_test():
    if not len(TEST_DF): return
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.7 * len(TEST_DF) + 2.4), sharey=True)
    for ax, k in zip(axes, ["mask_AP50", "bbox_AP50"]):
        style_ax(ax, f"{k} en test (IC 95 %, bootstrap por bloques)", k, "")
        for i, (_, r) in enumerate(TEST_DF.iterrows()):
            col = C_PIV if i == 0 else "#0072B2"
            ax.errorbar(r[k], i, xerr=[[r[k] - r[f"{k}_lo"]], [r[f"{k}_hi"] - r[k]]], fmt="o",
                        color=col, capsize=4, ms=8)
            ax.text(r[f"{k}_hi"], i + 0.18, f" {r[k]:.3f}", fontsize=8, color=col)
        ax.set_yticks(range(len(TEST_DF)))
        ax.set_yticklabels([f"{r.combo}\n({r.rol.split(':')[0]})" for _, r in TEST_DF.iterrows()], fontsize=8)
        ax.invert_yaxis()
    plt.tight_layout(); save(fig, "test_final"); plt.show()


# ─────────────────────────── Ejecutar todo ───────────────────────────
if COMBOS:
    summary_table_fig(); plot_arch_video_heatmap(); plot_mean_ranks(); plot_forest(); plot_kd_gain()
    for m in ["mask_AP50", "mask_AP", "mask_AP75", "bbox_AP", "bbox_AP50", "mean_iou", "f1"]:
        plot_arch_bars(m); plot_arch_box(m)
    plot_fold_profile(); plot_teacher_vs_student()
    plot_threshold_sweep(SWEEP); plot_test()
    plot_all_epoch_curves()
    print(f"\nFiguras guardadas en {FIGDIR}")
else:
    print("Todavía no hay resultados de estudiantes: corre la sección del experimento.")

# ────────────────────────────────────────────────────────────────────────────────────────
# # Test en video (tracker IoU + comparación lado a lado)
# 
# Usa el modelo final y sus referencias, cada uno con el threshold elegido en validación.
# ────────────────────────────────────────────────────────────────────────────────────────

PALETTE_BGR = [(255, 56, 56), (56, 255, 100), (56, 100, 255), (255, 200, 56), (200, 56, 255)]


class SharkTracker:
    """Tracker simple por IoU: asigna un ID consistente a cada tiburón entre
    frames consecutivos para mantener el color estable."""
    def __init__(self, iou_thresh=0.3, max_lost=10):
        self.iou_thresh, self.max_lost = iou_thresh, max_lost
        self.tracks, self.next_id = {}, 0

    def _iou(self, b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1]); a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        u = a1 + a2 - inter
        return inter / u if u > 0 else 0

    def update(self, boxes):
        if len(boxes) == 0:
            for tid in list(self.tracks):
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost: del self.tracks[tid]
            return []
        tids, assigned, used = list(self.tracks), {}, set()
        if tids:
            iou_m = np.array([[self._iou(boxes[i], self.tracks[t]["box"]) for t in tids]
                              for i in range(len(boxes))])
            while iou_m.size:
                bi, ti = np.unravel_index(np.argmax(iou_m), iou_m.shape)
                if iou_m[bi, ti] < self.iou_thresh: break
                t = tids[ti]
                if bi not in assigned and t not in used:
                    assigned[bi] = t; used.add(t)
                iou_m[bi, :] = -1; iou_m[:, ti] = -1
        for t in tids:
            if t in used:
                bi = [k for k, v in assigned.items() if v == t][0]
                self.tracks[t]["box"], self.tracks[t]["lost"] = boxes[bi], 0
            else:
                self.tracks[t]["lost"] += 1
                if self.tracks[t]["lost"] > self.max_lost: del self.tracks[t]
        out = []
        for i, box in enumerate(boxes):
            if i in assigned:
                out.append(assigned[i])
            else:
                nid = self.next_id; self.next_id += 1
                self.tracks[nid] = {"box": box, "lost": 0,
                                    "color": PALETTE_BGR[nid % len(PALETTE_BGR)]}
                out.append(nid)
        return out

    def get_color(self, tid):
        return self.tracks[tid]["color"] if tid in self.tracks else (200, 200, 200)


@torch.no_grad()
def predict_frame(model, frame_bgr, image_size=640, score_thresh=0.5, ios_thresh="cfg"):
    """Predicción sobre un frame BGR, con la MISMA supresión de fragmentos que en evaluación."""
    if ios_thresh == "cfg": ios_thresh = CFG["nms"]["ios_thresh"]
    pil    = TF.resize(Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)),
                       [image_size, image_size])
    tensor = TF.to_tensor(pil)                 # [0,1]; el modelo normaliza internamente
    o      = model([tensor.to(DEVICE)])[0]
    pred   = {"boxes": o["boxes"], "scores": o["scores"],
              "labels": o["labels"], "masks": o["masks"][:, 0]}
    pred   = suppress_fragments(pred, ios_thresh)
    keep   = pred["scores"] >= score_thresh
    return {k: v[keep].cpu().numpy() for k, v in pred.items()}


def draw_predictions(frame_bgr, preds, tracker, image_size=640, model_label=""):
    vis = frame_bgr.copy(); oh, ow = frame_bgr.shape[:2]
    sx, sy = ow / image_size, oh / image_size
    boxes_orig = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in preds["boxes"]]
    track_ids  = tracker.update(boxes_orig)
    for i, (box, score, mask) in enumerate(zip(preds["boxes"], preds["scores"], preds["masks"])):
        tid = track_ids[i] if i < len(track_ids) else i
        c   = tracker.get_color(tid)
        mfull = cv2.resize((mask > 0.5).astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST)
        ov = vis.copy(); ov[mfull == 1] = c
        vis = cv2.addWeighted(ov, 0.45, vis, 0.55, 0)
        cnts, _ = cv2.findContours(mfull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, c, 2)
        x1, y1, x2, y2 = int(box[0]*sx), int(box[1]*sy), int(box[2]*sx), int(box[3]*sy)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        lbl = f"#{tid} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), c, -1)
        cv2.putText(vis, lbl, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    label = f"{model_label} | {len(preds['boxes'])} sharks"
    cv2.rectangle(vis, (0, 0), (len(label) * 11, 32), (0, 0, 0), -1)
    cv2.putText(vis, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def process_video(video_path, output_path, models, image_size=640, side_by_side=True):
    """models: lista de (etiqueta, modelo, score_thresh). Reporta FPS de cada uno."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    trackers = [SharkTracker() for _ in models]; times = [[] for _ in models]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    if side_by_side:
        writer = cv2.VideoWriter(output_path, fourcc, fps, (W * len(models), H))
    else:
        writers = [cv2.VideoWriter(output_path.replace(".mp4", f"_{l}.mp4"), fourcc, fps, (W, H))
                   for l, _, _ in models]
    n = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        panels = []
        for i, (lbl, model, thr) in enumerate(models):
            t0 = time.time()
            preds = predict_frame(model, frame, image_size, thr)
            times[i].append(time.time() - t0)
            panels.append(draw_predictions(frame, preds, trackers[i], image_size, lbl))
        if side_by_side: writer.write(np.concatenate(panels, axis=1))
        else:
            for w, p in zip(writers, panels): w.write(p)
        n += 1
        if n % 30 == 0:
            print("  frame %d | " % n + " | ".join(
                f"{l} {1/np.mean(t):.1f} FPS" for (l, _, _), t in zip(models, times)))
    cap.release()
    if side_by_side: writer.release()
    else:
        for w in writers: w.release()
    print(f"Frames: {n}")
    for (l, _, _), t in zip(models, times):
        print(f"  {l:<26} {1/np.mean(t):6.1f} FPS  ({1000*np.mean(t):.1f} ms/frame)")


VIDEO_INPUT  = "0_extra_test.MP4"    # ← video de TEST original (no forma parte del pool)
VIDEO_OUTPUT = f"{CFG['output_dir']}/comparacion_video.mp4"

# Modelo final y sus referencias, cada uno con el threshold elegido en validación
modelos = []
for e in ([FINAL] + REFS if FINAL else []):
    if Path(e["ckpt"]).exists():
        etiqueta = {"MODELO FINAL": "FINAL "}.get(e["rol"], "ref ") + e["combo"].replace("←", "<-")
        modelos.append((etiqueta, load_final(e), e.get("threshold", CFG["nms"]["prf_thresh"])))

if not modelos:
    print("Todavía no hay modelo final: corre la sección 12.")
elif Path(VIDEO_INPUT).exists():
    process_video(VIDEO_INPUT, VIDEO_OUTPUT, modelos,
                  image_size=CFG["image_size"], side_by_side=True)
else:
    print(f"No se encontró {VIDEO_INPUT}; ajusta VIDEO_INPUT para generar el video comparativo.")
