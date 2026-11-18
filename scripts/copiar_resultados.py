# -*- coding: utf-8 -*-
"""Copia a results/ las tablas y figuras finales de outputs/ (lo que sí se versiona).

    python scripts/copiar_resultados.py

No copia pesos (.pth), corridas ni datos."""
import os, shutil, sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
wd = Path(os.environ.get("SHARK_KD_WORKDIR", RAIZ)).resolve()
out, res = wd / "outputs", RAIZ / "results"
assert out.exists(), f"No existe {out}"
n = 0
def copiar(origen, destino):
    global n
    destino.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(origen, destino); n += 1

for p in sorted(out.glob("*.csv")) + sorted(out.glob("*.json")):
    if p.name not in {"teacher_runs.json", "student_runs.json"}:
        copiar(p, res / "experimento" / p.name)
for p in sorted((out / "figuras").glob("*.png")) if (out / "figuras").exists() else []:
    copiar(p, res / "experimento" / "figuras" / p.name)
if (out / "final" / "manifest.json").exists():
    copiar(out / "final" / "manifest.json", res / "experimento" / "modelo_final_manifest.json")
abl = out / "ablacion_componentes"
if abl.exists():
    for p in sorted(abl.glob("*.csv")) + sorted(abl.glob("*.json")):
        copiar(p, res / "ablacion_componentes" / p.name)
    for p in sorted((abl / "figuras").glob("*.png")) if (abl / "figuras").exists() else []:
        copiar(p, res / "ablacion_componentes" / "figuras" / p.name)
print(f"{n} archivos copiados a {res}")
