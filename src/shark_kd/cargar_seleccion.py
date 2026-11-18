# ════════════════════════════════════════════════════════════════════════════
#  PASO: recalcular la selección
#  Lee las corridas de outputs/ y repite la selección (solo validación), sin imprimir las tablas.
#
#  Este archivo se ejecuta en el espacio de nombres del notebook o script que lo
#  carga (ver shark_kd.preparar): por eso usa CFG, DEVICE, FOLDS… sin importarlos.
# ════════════════════════════════════════════════════════════════════════════

EPOCHS_DF = consolidate_metrics()
ST_EP = EPOCHS_DF[EPOCHS_DF.role == "student"].copy() if len(EPOCHS_DF) else EPOCHS_DF
SEL, ARCH_DF = select_architectures(verbose=False)
assert SEL, "No hay corridas completas en outputs/: ejecuta antes el entrenamiento (paso 03)."
KD_GAIN_DF = kd_gain_table()          # la usan las figuras del paso 05
print(f"Selección (validación): modelo final = {SEL['winner']} · modelo liviano = {SEL.get('light')}")
