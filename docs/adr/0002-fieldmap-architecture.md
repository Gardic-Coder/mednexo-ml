# ADR 0002 — Arquitectura del extractor schema-aware de campos

- **Estado:** aceptado
- **Fecha:** 2026-12-04
- **Issues:** #60 (paraguas), #79 (spike), #80 (entrenamiento), #82 (export)
- **Decide:** la familia de modelo y el objetivo de entrenamiento del extractor.
- **No decide:** integración en producto, catálogo ni contrato de plantillas (#17).

## 1. Contexto

El extractor recibe texto libre (OCR, ASR o teclado) y una plantilla JSON
arbitraria, y devuelve por campo un valor que **debe ser substring del texto**.
Los campos ausentes quedan vacíos.

Restricciones duras:

| Restricción | Valor |
|---|---|
| Tamaño del artefacto int8 | ≤ 200 MB |
| Latencia por nota en CPU de gama media | p95 < 300 ms |
| Entrenamiento | Colab free (T4, sesiones cortas) |
| Datos | sintéticos (#67), sin PII real |
| Generalización | plantillas y campos no vistos en entrenamiento |
| Seguridad | cero valores inventados; los dígitos no se alteran |

Estas restricciones descartan por sí solas un LLM generativo y una cabeza BIO
de etiquetas fijas: la primera no cabe ni en tamaño ni en latencia, y la segunda
no puede extraer campos que no existían al entrenar.

## 2. Opciones evaluadas

| Opción | Cómo condiciona el campo | Pasadas por nota |
|---|---|---|
| **A. Bi-encoder estilo GLiNER** | descripción del campo como *query* | 1 de texto + 1 de etiquetas (cacheable) |
| **B. Cross-encoder tipo SQuAD** | `prompt + texto` concatenados | 1 por campo (10–22) |
| C. Token classification BIO | etiqueta fija por campo | 1 |
| D. LLM generativo con JSON | instrucciones en el prompt | 1, pero de cientos de MB |

C y D se descartan por diseño, no por métricas: C no generaliza a campos nuevos
y D incumple tamaño, latencia y la garantía de no alucinar.

## 3. Evidencia

Corrida en Colab free (Tesla T4, 15 GB), encoder `PlanTL-GOB-ES/bsc-bio-ehr-es`
(124,7 M parámetros), dataset `synth-v0` generado en la propia sesión con
`--seed 67` (hash del shard `8a7dc044…` idéntico al publicado).

| Candidato | Train | Épocas | F1 | value exact | span exact | empty prec. | p95 | int8 |
|---|---|---|---|---|---|---|---|---|
| Bi-encoder | 700 | 2 | 0,072 | 0,072 | 0,072 | 0,00 | 97 ms | 119,5 MB |
| Bi-encoder | 700 | 6 | 0,215 | 0,215 | 0,215 | 0,00 | 92 ms | 119,5 MB |
| Cross-encoder | 400 | 2 | — | — | — | 0,90 | **2.167 ms** | 118,9 MB |

Lectura honesta de los números:

1. **La latencia decide.** El cross-encoder tarda 2,2 s de mediana y 5,8 s de p95:
   entre 7 y 20 veces el presupuesto. No es un problema de ajuste fino, es una
   pasada completa del encoder por cada campo. Queda descartado como candidato a
   producción.
2. **El bi-encoder aprende, pero está infraentrenado.** F1 pasa de 0,07 a 0,21
   al triplicar las épocas con los mismos 700 documentos. La curva no se ha
   saturado: el spike no demuestra el gate de 0,85, solo que no hay un bloqueo
   estructural.
3. **El F1 del cross-encoder no es interpretable** en esta corrida: el umbral se
   aplicó sobre el producto de dos *softmax* (≈10⁻⁵), así que casi no emitió
   predicciones. El bug está corregido en el código (umbrales 10⁻⁶–10⁻³), pero no
   se repitió la corrida por falta de GPU. Su descarte se basa en latencia, no en
   precisión.
4. **`empty_precision = 0`** en el bi-encoder: el peso de positivos (50) empuja a
   predecir siempre. Es un problema de receta y calibración, no de arquitectura,
   y se traslada a #80.
5. **Tamaño:** 119,5 MB int8 estimados, dentro del límite de 200 MB. El encoder
   español tiene un vocabulario de 50 k tokens; un mDeBERTa multilingüe (250 k)
   habría gastado casi todo el presupuesto solo en embeddings.

## 4. Decisión

Se adopta la **opción A: bi-encoder estilo GLiNER** con encoder
`PlanTL-GOB-ES/bsc-bio-ehr-es`.

- El texto se codifica **una vez** por nota.
- Las descripciones de campo se codifican aparte y se **cachean por plantilla**.
- La puntuación es un producto escalar entre la representación del span y la del
  campo, con anchura máxima configurable.
- El campo vacío se aprende como "ningún span supera el umbral", con negativos
  explícitos y calibración de umbral en `valid`.

Motivos, por orden de peso:

1. Es la única familia que puede cumplir 300 ms con 10–22 campos.
2. Cabe en 200 MB int8 con un encoder clínico español.
3. Su precisión mejora con entrenamiento y no muestra bloqueos estructurales.
4. Reutiliza el pipeline de #67 y el arnés de #63 sin cambios de contrato.

## 5. Consecuencias

### Para #80 (entrenamiento)

- Dataset completo: 1.400 documentos de `train`, 300 de `valid`.
- ≥ 8 épocas con early stopping por F1 de campo; LR del encoder 1e-4 (el spike
  usó 3e-5 y quedó corto).
- `pos_weight` ≈ 50 y **calibración de umbral** en `valid`; sin calibración el
  modelo no deja campos vacíos.
- Negativos: todos los campos `empty` de cada plantilla, no solo los del
  documento.
- Aumentación de descripciones solo en `train` (ya implementada en #78).
- Métrica de seguimiento: F1 por campo y `empty_precision` por época.

### Para #82 (export)

- Verificar que el ONNX incluye los pesos (el export del spike reportó 212 KB,
  señal de pesos en archivo externo o export incompleto).
- Medir latencia **en CPU** con int8; el número del spike es en T4 y no vale como
  evidencia del gate.

### Para #83 (evaluación)

- El golden debe separar plantillas vistas y no vistas.
- Si tras la receta de #80 el F1 en `valid` sigue por debajo de 0,70, se revisa la
  decisión (fallback: cross-encoder con campos agrupados por lote, o destilación
  desde el maestro de #84).

### Límites conocidos

- `max_width = 10` tokens puede truncar valores largos (planes, indicaciones).
  Medir la distribución de longitudes y subir a 16 si hace falta.
- El spike no prueba el gate de precisión; solo elige la familia y descarta la
  alternativa lenta.

## 6. Alternativas descartadas

- **Cross-encoder QA por campo:** 2,2–5,8 s por nota. Solo sirve como techo de
  precisión en el golden, no como modelo de producción.
- **BIO fijo:** no extrae campos que no existían en entrenamiento; contradice el
  requisito central.
- **LLM generativo:** tamaño, latencia y riesgo de alucinación incompatibles con
  el gate y con la regla de "el valor es un substring".
