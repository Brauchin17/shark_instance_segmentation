# Protocolo experimental y limitaciones

## 1. Datos y prevención de fugas

- Los frames se extraen de cada video y conservan el nombre `{video}_{NNNN}`. Ese prefijo es la única fuente para saber a qué video pertenece cada imagen.
- **La unidad de partición es el video, no la imagen.** Frames consecutivos del mismo video son casi idénticos: repartirlos entre entrenamiento y validación inflaría los resultados.
- **Validación cruzada dejando un video fuera:** 7 videos → 7 grupos. En el grupo *k* se entrena con 6 videos y se valida con el restante.
- **Test aparte:** un octavo video, anotado en un proyecto distinto, que no entra en ningún grupo.
- **Profesores por grupo:** el profesor que enseña en el grupo *k* se afinó sin el video *k*. Un profesor afinado con todos los videos habría transmitido al estudiante información del video de validación.
- **Controles automáticos (paso 02):** cada grupo contiene un único video; ningún video está en dos grupos; el test no comparte imágenes con el pool; se buscan casi-duplicados entre pool y test.

Tamaño de los grupos (imágenes): Hammerheads-on-reef 100 · JRG_1750 83 · 0001EE 37 · P8170529 29 · P8170530 25 · P8170434 18 · P8170493 17. Los grupos son desiguales porque los videos lo son; se prefirió conservar el video como unidad antes que igualar tamaños.

## 2. Entrenamiento

- **Profesores:** Mask R-CNN preentrenados, afinados en dos fases (cabezas, luego red completa). Enseñan con los pesos de su última época.
- **Estudiantes:** desde cero, con GroupNorm, 100 épocas, una sola semilla.
- **Destilación:** características de la FPN (PKD) más salidas (máscaras suaves y probabilidades de clase), con las pérdidas equilibradas por media móvil.
- **Control:** cada estudiante se entrena también sin profesor, con la misma receta.

## 3. Selección (solo validación)

- Cada arquitectura (estudiante ← profesor) se describe con un vector de 7 valores de mask AP50, uno por video, en su época de mejor media.
- Como todas se evalúan en los mismos videos, las comparaciones son **pareadas**: prueba de Friedman y comparación de cada arquitectura con la de mejor media (pivote), corregida por Holm.
- Se reporta la **diferencia con su intervalo de confianza**, además del valor p. Que una prueba no detecte diferencia no demuestra equivalencia: con 7 videos la potencia es baja.
- **Modelo final:** la arquitectura de mejor media.
- **Modelo liviano:** entre las que no se distinguen del pivote, la de menos parámetros.

## 4. Modelo final y test

- Los modelos elegidos se reentrenan desde cero con los 7 videos, hasta la época fijada en validación. Su profesor se afina también con los 7 videos.
- El **threshold operativo** se elige con las predicciones de validación fuera de muestra, no con el test.
- El test se evalúa una vez. Los intervalos se calculan por *bootstrap* de bloques de 7 frames consecutivos (2000 remuestreos), porque los frames de un video no son independientes. Las diferencias entre modelos usan los mismos remuestreos (pareado).

## 5. Ablación de componentes

- A cada uno de los dos modelos se le quita un componente cada vez: normalización, conexiones residuales, capas, y en ParcialNet-T también el contexto alargado y la reducción *space-to-depth*. La destilación se cubre con el control.
- Cada variante se entrena con la misma receta en los 7 grupos y con el profesor de cada grupo; se compara con la arquitectura completa video a video.
- Solo usa validación.

## 6. Limitaciones

- **Siete videos.** Cada comparación tiene 7 pares. Los intervalos son anchos y las diferencias de pocos puntos no se pueden confirmar ni descartar.
- **Un solo video de test.** El resultado describe ese video; no hay medida de variación entre videos de prueba.
- **Una semilla.** No se mide la variación entre repeticiones del mismo entrenamiento.
- **Época elegida en la misma validación.** Los valores de validación son algo optimistas; la estimación de rendimiento es la del test.
- **Grupos desiguales.** El video más grande aporta 100 imágenes y el más pequeño 17; al promediar por video todos pesan igual.
- **Análisis posteriores.** El modelo liviano y la ablación se añadieron después de la primera evaluación en test. Se eligen y evalúan solo con validación, y no modifican el modelo final.
- **Ablación con la receta de la arquitectura completa.** Las variantes no tienen hiperparámetros propios, lo que puede favorecer a la versión completa.
- **Mediciones de latencia.** Dependen del número de detecciones y del estado de la GPU; no se midieron de forma controlada y no deben compararse entre modelos.
- **Estudiantes sin preentrenamiento.** La distancia con el profesor puede deberse en parte a ello; no se evaluó.
