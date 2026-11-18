# ════════════════════════════════════════════════════════════════════════════
#  Selección estadística
#  Consolidación de métricas, pruebas pareadas (Friedman, Holm, Wilcoxon, t) y tablas de la validación.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

def consolidate_metrics(output_dir=None):
    """Recorre outputs/runs/**/done.json y arma una tabla con una fila por
    (modelo, profesor, grupo, ÉPOCA) con train_* y val_*.
    Se lee de disco, así que funciona aunque el kernel se haya reiniciado.
    Solo entran las corridas de la validación cruzada (students/ y teachers/ por grupo);
    las del modelo final (final/ y teachers/<t>/all) no tienen validación real."""
    out = Path(output_dir or CFG["output_dir"])
    ep_rows = []
    for done in sorted((out / "runs").rglob("done.json")):
        r = json.load(open(done))
        parts = done.parent.relative_to(out / "runs").parts     # students/<s>/<t>/foldK | teachers/<t>/(K|all)
        if parts[0] == "students":
            role, model, teacher = "student", parts[1], parts[2]
        elif parts[0] == "teachers" and parts[-1] != "all":
            role, model, teacher = "teacher", parts[1], None
        else:
            continue                                            # final/ y profesores "all"
        base = {"role": role, "model": model, "teacher": teacher, "fold": int(r["fold"]),
                "video": FOLD_VIDEOS[int(r["fold"])],
                "combo": f"{model}←{teacher}" if teacher else model}
        for h in r.get("history", []):
            ep_rows.append({**base, **h})
    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_csv(out / "metricas_por_epoca.csv", index=False)
    return ep_df


from math import comb


def holm(pvals):
    """Corrección de Holm-Bonferroni; devuelve los p ajustados en el mismo orden."""
    p = np.asarray(pvals, float); n = len(p)
    if n == 0: return []
    order, adj, run = np.argsort(p), np.empty(n), 0.0
    for rank, idx in enumerate(order):
        run = max(run, (n - rank) * p[idx]); adj[idx] = min(run, 1.0)
    return adj.tolist()


TESTS = {   # nombre → (columna, descripción)
    "friedman_holm": ("p_friedman",    "rangos por video (Friedman) vs pivote, aprox. normal"),
    "wilcoxon":      ("p_wilcoxon",    "Wilcoxon de rangos con signo, pareada por video"),
    "ttest_paired":  ("p_ttest",       "t pareada sobre las diferencias por video"),
    "mannwhitney":   ("p_mannwhitney", "U de Mann-Whitney (dos muestras, NO pareada)"),
}


def min_attainable_p(test, n):
    """p mínimo (dos colas) que puede dar una prueba exacta con n videos; None si no tiene piso."""
    if test == "wilcoxon":    return 2.0 / 2 ** n
    if test == "mannwhitney": return 2.0 / comb(2 * n, n)
    return None


def paired_comparison(a, b):
    """Compara dos arquitecturas evaluadas en LOS MISMOS videos (a[k] y b[k] son el mismo
    video). Devuelve la diferencia a − b con su variación y tres pruebas:
      · Wilcoxon de rangos con signo (pareada, no paramétrica)
      · t pareada (paramétrica; asume diferencias aprox. normales)
      · U de Mann-Whitney (NO pareada: ignora que los videos son los mismos; se conserva
        solo como referencia del protocolo anterior)
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b; n = len(d)
    mean = float(d.mean()); sd = float(d.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    out = {"diff_mean": mean, "diff_sd": sd, "diff_lo": mean - half, "diff_hi": mean + half,
           "diff_min": float(d.min()), "diff_max": float(d.max()),
           "gana": int((d > 0).sum()), "pierde": int((d < 0).sum()), "empata": int((d == 0).sum()),
           "dz": float(mean / sd) if sd > 0 else (0.0 if mean == 0 else float(np.sign(mean) * np.inf))}
    nz = d[d != 0]
    try:
        out["p_wilcoxon"] = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
    except ValueError:
        out["p_wilcoxon"] = 1.0
    if sd > 0:
        out["p_ttest"] = float(stats.ttest_rel(a, b).pvalue)
    else:
        out["p_ttest"] = 1.0 if mean == 0 else 0.0
    try:
        out["p_mannwhitney"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        out["p_mannwhitney"] = 1.0
    return out


def friedman_analysis(M):
    """
    Prueba de Friedman sobre la matriz arquitecturas × videos (Demšar, 2006).
    Dentro de cada video se ordenan las arquitecturas (rango 1 = la mejor): así la
    dificultad propia de cada video desaparece y solo cuenta el ORDEN. Devuelve los rangos,
    el rango medio, el estadístico χ² de Friedman, la corrección F de Iman-Davenport, la W de
    Kendall (acuerdo entre videos, 0–1) y el error estándar de una diferencia de rangos medios.
    """
    k, N = M.shape
    ranks = M.rank(axis=0, ascending=False, method="average")
    out = {"k": k, "N": N, "ranks": ranks, "mean_rank": ranks.mean(axis=1),
           "se": float(np.sqrt(k * (k + 1) / (6.0 * N))),
           "chi2": float("nan"), "p": float("nan"), "F": float("nan"), "p_F": float("nan"),
           "W": float("nan")}
    if k >= 3 and N >= 2:
        try:
            chi2, p = stats.friedmanchisquare(*[M.iloc[i].to_numpy(float) for i in range(k)])
            out.update(chi2=float(chi2), p=float(p), W=float(chi2 / (N * (k - 1))))
            den = N * (k - 1) - chi2
            if den > 0:
                FF = (N - 1) * chi2 / den
                out.update(F=float(FF), p_F=float(stats.f.sf(FF, k - 1, (k - 1) * (N - 1))))
        except ValueError:
            pass
    return out


def architecture_epoch(df, combo, metric=None, rule=None):
    """
    Fija la ÉPOCA representativa de una arquitectura:
      best_mean   : la época cuya MEDIA entre los videos es máxima (regla del protocolo).
      best_single : la época del mejor grupo aislado (más sensible a un video favorable).
    Solo se consideran épocas completadas en TODOS los grupos de esa arquitectura.
    Devuelve (época, tabla épocas × grupos de la métrica).
    """
    metric = metric or CFG["selection"]["metric"]; rule = rule or CFG["selection"]["epoch_rule"]
    g = df[df.combo == combo]
    tab = g.pivot_table(index="epoch", columns="fold", values=f"val_{metric}").dropna(axis=0)
    if tab.empty:
        return None, tab
    if rule == "best_mean":
        ep = int(tab.mean(axis=1).idxmax())
    else:
        ep = int(tab.stack().idxmax()[0])
    return ep, tab


_PARAMS = {}
def student_params(student):
    if student not in _PARAMS:
        m = STUDENTS[student](CFG["num_classes"], CFG["image_size"])
        _PARAMS[student] = count_params(m)[0]; del m; gc.collect()
    return _PARAMS[student]


def select_architectures(df=None, verbose=True):
    """
    SELECCIÓN entre arquitecturas, solo con VALIDACIÓN:
      1. Época E de cada arquitectura (regla `epoch_rule`) → vector de n_folds valores,
         uno por video; media ± desviación estándar.
      2. Pivote = arquitectura con la mejor media.
      3. Como todas se evaluaron en LOS MISMOS videos, la comparación es pareada:
         Friedman global + cada arquitectura contra el pivote (rangos de Friedman,
         Wilcoxon, t pareada y, como referencia, Mann-Whitney), con corrección de Holm.
      4. Para cada arquitectura se reporta la DIFERENCIA con el pivote y su variación
         (media, DE, IC 95 %, mínimo, máximo y en cuántos videos gana el pivote).
      5. "No se distingue del pivote" = p ajustado ≥ α en la prueba elegida (`test`).
         No distinguirse NO significa ser equivalente: con pocos videos la prueba tiene
         poca potencia; lo informativo es el tamaño de la diferencia y su intervalo.
      6. Modelo final (`final_rule`): el pivote, o la más liviana entre las indistinguibles.
    """
    df   = ST_EP if df is None else df
    sel  = CFG["selection"]; metric, alpha, n_f = sel["metric"], sel["alpha"], CFG["n_folds"]
    rows, vecs, tabs, incompletas = [], {}, {}, []
    for combo in sorted(df.combo.unique()):
        ep, tab = architecture_epoch(df, combo, metric, sel["epoch_rule"])
        if ep is None or list(tab.columns) != list(range(n_f)):
            incompletas.append(combo); continue
        v = tab.loc[ep].to_numpy(float)
        vecs[combo], tabs[combo] = v, tab
        s, t = combo.split("←")
        at_ep = df[(df.combo == combo) & (df.epoch == ep)]
        extra = {f"val_{k}": float(at_ep[f"val_{k}"].mean()) for k in METRIC_KEYS
                 if f"val_{k}" in at_ep}
        rows.append({"combo": combo, "student": s, "teacher": t, "epoch": ep,
                     "n_folds": len(v), "mean": float(v.mean()),
                     "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                     "min": float(v.min()), "max": float(v.max()), **extra})
    if incompletas:
        print(f"⚠️  Arquitecturas sin los {n_f} grupos completos (no entran en la comparación): {incompletas}")
    if not rows:
        print("No hay arquitecturas con todos los grupos completos todavía."); return {}, pd.DataFrame()
    res = pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)
    pivot = res.iloc[0]["combo"]

    M  = pd.DataFrame({c: vecs[c] for c in res.combo}).T          # arquitecturas × grupos
    M.columns = FOLD_VIDEOS
    fr = friedman_analysis(M)
    res["mean_rank"] = res.combo.map(fr["mean_rank"])

    cols = ["diff_mean", "diff_sd", "diff_lo", "diff_hi", "diff_min", "diff_max",
            "gana", "pierde", "empata", "dz", "p_wilcoxon", "p_ttest", "p_mannwhitney", "p_friedman"]
    for c in cols: res[c] = np.nan
    otros = []
    for i, r in res.iterrows():
        if r["combo"] == pivot: continue
        st = paired_comparison(vecs[pivot], vecs[r["combo"]])
        z  = (fr["mean_rank"][r["combo"]] - fr["mean_rank"][pivot]) / fr["se"]
        st["p_friedman"] = float(2 * stats.norm.sf(abs(z)))
        for c in cols: res.loc[i, c] = st[c]
        otros.append(i)
    for col in ["p_wilcoxon", "p_ttest", "p_mannwhitney", "p_friedman"]:
        res[col + "_holm"] = np.nan
        if otros:
            res.loc[otros, col + "_holm"] = holm(res.loc[otros, col].tolist())
    pcol = TESTS[sel["test"]][0]
    res["p"], res["p_holm"] = res[pcol], res[pcol + "_holm"]
    res["delta_vs_pivot"] = -res["diff_mean"].fillna(0.0)          # negativo = peor que el pivote
    res["es_pivote"]  = res.combo == pivot
    res["sobrevive"]  = res.es_pivote | (res.p_holm >= alpha)     # no se distingue del pivote
    res["params"]     = res.student.map(student_params)

    kept = list(res[res.sobrevive].combo)
    if sel["final_rule"] == "parsimony":
        cand = res[res.sobrevive].sort_values(["params", "mean"], ascending=[True, False])
        winner = cand.iloc[0]["combo"]
    else:
        winner = pivot
    res["modelo_final"] = res.combo == winner
    # Modelo LIVIANO: entre las que no se distinguen del pivote, la arquitectura con menos
    # parámetros; si varias configuraciones de esa arquitectura sobreviven, la de mejor media.
    # Es un segundo modelo que se reporta junto al final; no lo reemplaza.
    cand_l = res[res.sobrevive].sort_values(["params", "mean"], ascending=[True, False])
    light = cand_l.iloc[0]["combo"]
    if light == winner or cand_l.iloc[0]["params"] >= res.loc[res.combo == winner, "params"].iloc[0]:
        light = None                      # el final ya es el más liviano: no hay segundo modelo
    res["modelo_liviano"] = res.combo == light

    if verbose:
        m_cmp = len(otros)
        print(f"{'═'*112}\n  SELECCIÓN entre arquitecturas — {metric} de VALIDACIÓN, época por "
              f"'{sel['epoch_rule']}', {n_f} videos\n{'═'*112}")
        print(f"  Friedman global ({fr['k']} arquitecturas × {fr['N']} videos): χ² = {fr['chi2']:.2f}, "
              f"p = {fr['p']:.4f} · Iman-Davenport F = {fr['F']:.2f}, p = {fr['p_F']:.4f} · "
              f"W de Kendall = {fr['W']:.2f}")
        print(f"  Pivote: {pivot}  (época {int(res.iloc[0]['epoch'])}, media {res.iloc[0]['mean']:.4f} "
              f"± {res.iloc[0]['std']:.4f}, rango medio {res.iloc[0]['mean_rank']:.2f})")
        print(f"  Prueba que decide: {sel['test']} — {TESTS[sel['test']][1]} · {m_cmp} comparaciones · "
              f"Holm · α = {alpha}\n")
        print(f"  {'Arquitectura':<18} {'ép.':>4} {'media':>7} {'± DE':>7} {'rango':>6} "
              f"{'Δ piv−arq':>10} {'IC 95 % de Δ':>19} {'gana':>5} "
              f"{'p Fried.':>8} {'p Wilc.':>8} {'p t':>8} {'p MW':>8}  (Holm)  veredicto")
        print(f"  {'-'*128}")
        for _, r in res.iterrows():
            if r.es_pivote:
                print(f"  {r.combo:<18} {int(r.epoch):>4} {r['mean']:>7.4f} {r['std']:>7.4f} "
                      f"{r.mean_rank:>6.2f} {'—':>10} {'—':>19} {'—':>5} {'—':>8} {'—':>8} {'—':>8} {'—':>8}"
                      f"          PIVOTE" + ("  ← MODELO FINAL" if r.modelo_final else ""))
                continue
            ver = "no se distingue" if r.sobrevive else "PEOR (p < α)"
            print(f"  {r.combo:<18} {int(r.epoch):>4} {r['mean']:>7.4f} {r['std']:>7.4f} "
                  f"{r.mean_rank:>6.2f} {r.diff_mean:>+10.4f} "
                  f"{'[' + format(r.diff_lo, '+.3f') + ', ' + format(r.diff_hi, '+.3f') + ']':>19} "
                  f"{int(r.gana):>3}/{n_f} {r.p_friedman_holm:>8.4f} {r.p_wilcoxon_holm:>8.4f} "
                  f"{r.p_ttest_holm:>8.4f} {r.p_mannwhitney_holm:>8.4f}          {ver}"
                  + ("  ← MODELO FINAL" if r.modelo_final else ""))
        print(f"\n  → No se distinguen del pivote {len(kept) - 1} de {m_cmp} arquitecturas "
              f"(prueba: {sel['test']}).")
        print(f"  → Modelo final (regla '{sel['final_rule']}'): {winner}")
        if light:
            rl = res[res.combo == light].iloc[0]; rw = res[res.combo == winner].iloc[0]
            print(f"  → Modelo liviano (menos parámetros entre los que no se distinguen): {light}  "
                  f"({rl['params']/1e6:.1f} M frente a {rw['params']/1e6:.1f} M del final; "
                  f"media {rl['mean']:.4f}, Δ = {rl['diff_mean']:+.4f} "
                  f"[{rl['diff_lo']:+.3f}, {rl['diff_hi']:+.3f}])")
        else:
            print("  → Modelo liviano: el modelo final ya es el de menos parámetros entre los que "
                  "no se distinguen.")

        # Lo que cada prueba PUEDE detectar con este número de videos
        print(f"\n  Resolución de las pruebas con {n_f} videos y {m_cmp} comparaciones "
              f"(umbral de Holm más exigente: α/{m_cmp} = {alpha / max(m_cmp, 1):.4f}):")
        for t in TESTS:
            pm = min_attainable_p(t, n_f)
            if pm is None:
                print(f"    {t:<14} sin piso discreto (depende de la magnitud de las diferencias)")
            else:
                ok = pm < alpha / max(m_cmp, 1)
                print(f"    {t:<14} p mínimo posible = {pm:.4f} → "
                      + ("puede detectar diferencias" if ok else
                         "NO puede dar significancia tras Holm: que 'no distinga' no informa nada"))
        print("\n  Cómo leer la tabla:")
        print("   · Δ = pivote − arquitectura, video a video (los mismos videos para todas).")
        print("   · 'No se distingue' NO equivale a 'es igual': con pocos videos la prueba tiene poca")
        print("     potencia. Un IC de Δ ancho que incluye diferencias grandes significa 'no se sabe'.")
        print("   · Los valores de los grupos comparten buena parte del entrenamiento, así que no son")
        print("     independientes: la prueba es un criterio de selección, no una prueba estricta.")

    res.to_csv(f"{CFG['output_dir']}/seleccion_arquitecturas.csv", index=False)
    return {"metric": metric, "alpha": alpha, "pivot": pivot, "winner": winner, "table": res,
            "vectors": vecs, "epoch_tables": tabs, "matrix": M, "friedman": fr,
            "kept": kept, "light": light}, res


def arch_video_table(sel=None):
    """TABLA 1 — arquitectura × video: el valor de validación de cada arquitectura en cada
    video (en su época E), con media, desviación, rango medio y época."""
    sel = sel or SEL
    t = sel["table"].set_index("combo")
    df = sel["matrix"].copy()
    df["media"] = df[FOLD_VIDEOS].mean(axis=1)
    df["DE"]    = df[FOLD_VIDEOS].std(axis=1, ddof=1)
    df["rango medio"] = sel["friedman"]["mean_rank"]
    df["época"] = t["epoch"].astype(int)
    df = df.sort_values("media", ascending=False)
    fila_n = pd.Series({v: len(FOLDS[k]) for k, v in enumerate(FOLD_VIDEOS)}, name="(imágenes del video)")
    return df, fila_n


def differences_table(sel=None):
    """TABLA 2 — diferencia de cada arquitectura frente al pivote, video a video:
    tamaño de la diferencia, su variación y las cuatro pruebas (p ajustado por Holm)."""
    sel = sel or SEL
    t = sel["table"]; n = CFG["n_folds"]
    filas = []
    for _, r in t[~t.es_pivote].iterrows():
        filas.append({
            "Arquitectura": r.combo,
            "Δ medio (pivote − arq.)": round(r.diff_mean, 4),
            "DE de Δ": round(r.diff_sd, 4),
            "IC 95 % de Δ": f"[{r.diff_lo:+.4f}, {r.diff_hi:+.4f}]",
            "Δ mín": round(r.diff_min, 4), "Δ máx": round(r.diff_max, 4),
            "Videos donde gana el pivote": f"{int(r.gana)}/{n}",
            "d_z": round(r.dz, 2) if np.isfinite(r.dz) else r.dz,
            "p Friedman (Holm)": round(r.p_friedman_holm, 4),
            "p Wilcoxon (Holm)": round(r.p_wilcoxon_holm, 4),
            "p t pareada (Holm)": round(r.p_ttest_holm, 4),
            "p Mann-Whitney (Holm)": round(r.p_mannwhitney_holm, 4),
            "Veredicto": "no se distingue del pivote" if r.sobrevive else "peor que el pivote",
        })
    return pd.DataFrame(filas)


def kd_gain_table(sel=None):
    """TABLA 3 — ¿aporta la destilación? Para cada estudiante y profesor, diferencia
    (con profesor − sin profesor) video a video. Cada arquitectura en su propia época E."""
    sel = sel or SEL
    vecs, n = sel["vectors"], CFG["n_folds"]
    filas = []
    for s in STUDENT_NAMES:
        base = vecs.get(f"{s}←{CONTROL}")
        if base is None: continue
        pend = []
        for tname in TEACHER_NAMES:
            v = vecs.get(f"{s}←{tname}")
            if v is None: continue
            st = paired_comparison(v, base)
            pend.append((tname, v, st))
        adj_w = holm([st["p_wilcoxon"] for _, _, st in pend])
        adj_t = holm([st["p_ttest"] for _, _, st in pend])
        for (tname, v, st), pw, pt in zip(pend, adj_w, adj_t):
            filas.append({
                "Estudiante": s, "Profesor": tname,
                "Sin destilación": round(float(base.mean()), 4),
                "Con destilación": round(float(v.mean()), 4),
                "Ganancia media": round(st["diff_mean"], 4),
                "DE de la ganancia": round(st["diff_sd"], 4),
                "IC 95 %": f"[{st['diff_lo']:+.4f}, {st['diff_hi']:+.4f}]",
                "Videos donde mejora": f"{st['gana']}/{n}",
                "p Wilcoxon (Holm)": round(pw, 4), "p t pareada (Holm)": round(pt, 4),
                "Lectura": ("mejora" if st["diff_lo"] > 0 else
                            "empeora" if st["diff_hi"] < 0 else "no concluyente"),
            })
    return pd.DataFrame(filas)


def grid_table(sel=None):
    """TABLA 4 — estudiante × profesor: media ± DE de validación (vista de conjunto)."""
    sel = sel or SEL
    t = sel["table"]
    g = t.assign(v=[f"{m:.4f} ± {s:.4f}" for m, s in zip(t["mean"], t["std"])])
    out = g.pivot(index="student", columns="teacher", values="v")
    return out[[c for c in KD_SOURCES if c in out.columns]]


def kept_metrics_table(sel=None) -> pd.DataFrame:
    """TABLA 5 — TODAS las métricas de validación (media ± DE entre videos) del pivote y de
    las arquitecturas que no se distinguen de él, en su época representativa."""
    sel = sel or SEL
    filas = []
    for combo in sel["kept"]:
        r = sel["table"][sel["table"].combo == combo].iloc[0]
        g = ST_EP[(ST_EP.combo == combo) & (ST_EP.epoch == r["epoch"])]
        fila = {"Arquitectura": combo,
                "Rol": ("PIVOTE" if r.es_pivote else "no se distingue") + (" · MODELO FINAL" if r.modelo_final else ""),
                "Época": int(r["epoch"]), "Videos": len(g),
                "Parámetros (M)": round(r.params / 1e6, 1)}
        for k in METRIC_KEYS:
            v = g[f"val_{k}"].to_numpy(float)
            fila[k] = f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0:.4f}"
        filas.append(fila)
    return pd.DataFrame(filas)
