# -*- coding: utf-8 -*-
"""Comprueba que el código del repositorio reproduce los resultados guardados en outputs/.

    python scripts/comprobar_outputs.py            # selección (rápido, sin GPU)
    python scripts/comprobar_outputs.py --test     # además reevalúa en test los pesos guardados

No entrena nada. Compara:
  1. la selección recalculada desde las corridas con outputs/seleccion_arquitecturas.csv;
  2. (--test) el mask AP50 en test de cada modelo reentrenado con outputs/metricas_test.csv.
"""
import os, sys, shutil
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import matplotlib; matplotlib.use("Agg")
import shark_kd

wd = shark_kd.carpeta_de_trabajo()
sel_csv, test_csv = wd / "outputs" / "seleccion_arquitecturas.csv", wd / "outputs" / "metricas_test.csv"
assert sel_csv.exists(), f"No existe {sel_csv}: no hay resultados guardados que comprobar."
import pandas as pd
guardada = pd.read_csv(sel_csv)                       # se lee ANTES de recalcular (el recálculo la reescribe)
respaldo = sel_csv.with_suffix(".csv.guardada"); shutil.copy(sel_csv, respaldo)
test_guardado = pd.read_csv(test_csv).set_index("combo") if test_csv.exists() else None

shark_kd.preparar(globals(), "final")
ok = True

# 1) Selección
nueva = SEL["table"]
m = guardada.merge(nueva, on="combo", suffixes=("_g", "_n"))
d_media = float((m["mean_g"] - m["mean_n"]).abs().max()); d_epoca = int((m["epoch_g"] - m["epoch_n"]).abs().max())
fin_g = guardada.loc[guardada.modelo_final.astype(bool), "combo"].tolist()
liv_g = guardada.loc[guardada.modelo_liviano.astype(bool), "combo"].tolist() if "modelo_liviano" in guardada else []
print("\n── 1. Selección ──")
print(f"  arquitecturas guardadas / recalculadas / comunes: {len(guardada)} / {len(nueva)} / {len(m)}")
print(f"  mayor diferencia en la media: {d_media:.2e} · en la época: {d_epoca}")
print(f"  modelo final  : guardado {fin_g} · recalculado {[SEL['winner']]}")
print(f"  modelo liviano: guardado {liv_g} · recalculado {[SEL.get('light')] if SEL.get('light') else []}")
c1 = (len(m) == len(guardada) == len(nueva) and d_media < 1e-9 and d_epoca == 0 and fin_g == [SEL["winner"]]
      and ("modelo_liviano" not in guardada or liv_g == ([SEL.get("light")] if SEL.get("light") else [])))
print("  ✓ la selección coincide" if c1 else "  ✗ LA SELECCIÓN NO COINCIDE"); ok &= c1
respaldo.unlink()

# 2) Test (opcional)
if "--test" in sys.argv:
    print("\n── 2. Test con los pesos guardados ──")
    if test_guardado is None:
        print("  no existe outputs/metricas_test.csv → se omite")
    else:
        loader = make_test_loader(); ids = list(loader.dataset.ids)
        for combo, fila in test_guardado.iterrows():
            if "←" in combo:
                s, t = combo.split("←"); E = int(SEL["table"].set_index("combo").loc[combo, "epoch"])
                rdir = Path(final_run_dir(s, t, E))
                if not (rdir / "final.pth").exists():
                    print(f"  {combo}: faltan los pesos ({rdir}) → se omite"); continue
                e = train_final(s, t, E, tag=f"comprobación {combo}")       # ya entrenado: solo registra la corrida
            else:
                t = combo.replace("profesor ", "")
                ck = Path(teacher_run_dir(t, "all")) / teacher_ckpt_name("all")
                if not ck.exists():
                    print(f"  {combo}: faltan los pesos ({ck}) → se omite"); continue
                e = {"student": None, "teacher": t, "combo": combo, "run_dir": teacher_run_dir(t, "all"), "ckpt": str(ck)}
            modelo = load_final(e)
            met = evaluate(model_predict_fn(modelo), loader)
            d = met["mask_AP50"] - float(fila["mask_AP50"]); bien = abs(d) < 0.005; ok &= bien
            print(f"  {'✓' if bien else '✗'} {combo:<24} mask AP50 {met['mask_AP50']:.4f} · guardado {float(fila['mask_AP50']):.4f} · diferencia {d:+.4f}")
            del modelo; gc.collect(); torch.cuda.empty_cache()
        print("  (diferencias en la cuarta cifra son normales: la inferencia en GPU no es exactamente determinista)")

print("\n" + ("TODO COINCIDE con los resultados guardados." if ok else "HAY DIFERENCIAS: revisa antes de publicar."))
sys.exit(0 if ok else 1)
