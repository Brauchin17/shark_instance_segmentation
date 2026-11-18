# Ajustes locales (opcional). Copia este archivo a configs/local.py y edítalo.
# Se ejecuta justo después de definir CFG, así que puede cambiar cualquier opción
# sin tocar el código versionado. configs/local.py NO se sube al repositorio.
#
# Cambia solo lo que afecta a tu máquina. Modificar hiperparámetros del experimento
# (épocas, tasas de aprendizaje, semilla, número de grupos) produce OTRO experimento
# y los resultados dejan de ser comparables con los de la tesis.

CFG["batch_size"]  = 4       # reducir si la GPU se queda sin memoria
CFG["num_workers"] = 4       # procesos de carga de datos
# CFG["amp"] = False         # desactivar precisión mixta
