# Capacidades Offline del Modelo Móvil (`intfloat/multilingual-e5-small`) y Guía de Integración en Producción

> **Copia de integración:** este documento se replica en
> `Proyecto-Clinico/docs/rag/guia-integracion-offline.md` para los agentes del
> producto. Si cambias el contrato, actualiza ambas copias.

Este documento es el **contrato técnico y guía de integración** para llevar a producción (app móvil Flutter Android/iOS y/o servicios ligeros) las **8 capacidades clínicas offline** construidas sobre un **único modelo de embeddings** (`intfloat/multilingual-e5-small`) y la base local `rag_ligero.db` (**0 MB adicionales en el paquete DLC**).

Está redactado para que un desarrollador o un agente de código que trabaje en el repositorio de producto (`Proyecto-Clinico`) pueda portar e integrar cada funcionalidad con exactitud, replicando los umbrales, prefijos, reglas de seguridad y mitigaciones ya validadas en benchmarks reales.

---

## 1. Arquitectura Compartida ("1 modelo, 8 capacidades")

### 1.1 Especificación del modelo y artefactos (`v0.1.0`)

| Componente | Especificación | Notas de producción |
|---|---|---|
| **Modelo** | `intfloat/multilingual-e5-small` | 384 dimensiones, `float32`, vectores **L2-normalizados** (similitud coseno = producto punto `A · B`). |
| **Runtime móvil recomendado** | ONNX Runtime **INT8** (~118 MB) | En Python CPU FP32 pesa ~470 MB (~850–956 MB RSS total). En Flutter móvil, exportar a ONNX INT8 reduce ~4× peso y ~2–3× latencia, validando paridad coseno (`mean >= 0.99`, `min >= 0.95`) con `verify_vector_parity()`. |
| **Base SQLite DLC** | `rag_ligero.db` (71.93 MB sin comprimir / **36.35 MB** `.tar.gz`) | Contiene `5,849` chunks clínicos curados + `14,503` códigos CIE-10 + índices FTS5 (`chunks_fts`, `cie10_fts`). |
| **Integridad y firma** | `manifest.json` + firma **Ed25519** + `SHA256SUMS` | La app DEBE verificar firma Ed25519, `min_app`, `platforms` (nunca PWA) y `SHA-256` antes de abrir `rag_ligero.db` (ver `verify_release()` en `src/mednexo_ml/rag/pack.py`). |

### 1.2 Reglas críticas de `multilingual-e5-small` (NO omitir)

1. **Contrato obligatorio de prefijos E5**:
   - Todo texto indexado (documentos del RAG, descripciones CIE-10, notas históricas del paciente, notas del médico) se vectoriza con el prefijo **`"passage: "`**.
   - Toda consulta del usuario, oración dictada o ancla de sección/plantilla se vectoriza con el prefijo **`"query: "`**.
   - *Advertencia*: omitir o invertir estos prefijos degrada severamente el Recall y descalibra todos los umbrales.
2. **Rango dinámico comprimido del coseno en `e5-small`**:
   - A diferencia de `BAAI/bge-m3` (rango `0.40–0.75`), `intfloat/multilingual-e5-small` comprime las similitudes en español médico entre **`0.81` y `0.93`**.
   - Dos textos médicos sin relación suelen puntuar `0.81–0.85`. Por eso los umbrales de seguridad y abstención se calibran entre **`0.84` y `0.88`**, combinados con **márgenes relativos** (`top1 - top2` o `score - mediana`).
3. **Instancia Singleton + Matrices en RAM + Caché LRU**:
   - Cargar el modelo **una sola vez** en un `Isolate` dedicado en Flutter.
   - Cargar en RAM al arranque las matrices `Float32List` de `chunks` (`5,849 × 384 ≈ 9 MB`) y `cie10` (`14,213 × 384 ≈ 21 MB`). Evitar leer BLOBs de SQLite en cada consulta (reduce la consulta vectorial de ~200 ms a ~3–5 ms).
   - Envolver el `Embedder` con una **caché LRU en memoria** (ej. 512–1024 entradas, ver `CachedEmbedder` en `src/mednexo_ml/rag/embed.py`): durante ediciones sucesivas de la misma nota, la latencia del turno completo cae **~11×** (`905 ms` → `103 ms` en CPU Python).

---

## 2. Resumen Ejecutivo de las 8 Capacidades (Métricas Verificadas en CPU Offline)

| # | Capacidad | Issue | Módulo de referencia (`src/mednexo_ml/rag/`) | Calidad medida | Latencia CPU FP32 (p50) | Umbral / Regla clave |
|---|---|---|---|---|---:|---|
| **1** | **RAG Clínico Híbrido (RRF)** | `#225` | `pack.py` (`SqliteRagIndex`) | Gate **PASS** · Cit `100 %` · Abst `100 %` · PII `0` · R@5 `75 %`* | `188.6 ms` | `dense=0.65`, `fts=0.35`, `rrf_k=60`, abstención `dense_score < 0.86` |
| **2** | **Mapeo Semántico de Campos + Vitales** | `#239` | `field_mapper.py` | Acc **`96.15 %`** · F1 **`96.63 %`** · Vitales **`24/24 (100 %)`** | `270.2 ms` | `top2_mean`, `threshold=0.85–0.88`, `min_margin=0.005` |
| **3** | **Sugerencias CIE-10 en Nota** | `#241` | `cie10_suggest.py` | R@1/3/5 **`100 %`** · **0 FP en negaciones** | `68.1 ms` | Batch encode + `_NEGATION_RE` + penalización capítulos + `min_score=0.84` |
| **4** | **Cruce de Historial del Paciente** | `#242` | `clinical_features.py` (`PatientHistoryIndex`) | R@3 **`100 %`** · R@1 `75 %` · **Falsas alarmas `0 %`** | `72.3 ms` | `min_score=0.84` **Y** `score - mediana >= 0.015` |
| **5** | **Búsqueda Global en Notas** | `#157` | `clinical_features.py` (`DoctorNotesSearchIndex`) | Semántico R@1 **`100 %`** vs. SQL `LIKE` `16.7 %` | `132.8 ms` | `min_score=0.75–0.78` sobre índice cifrado local |
| **6** | **Alertas de Alergias / Contraindicaciones** | Seguridad | `clinical_features.py` (`check_allergy_contraindications`) | Prec **`100 %`** · Rec **`100 %`** · F1 **`100 %`** (`0 FP`) | **`< 2 ms`** | Reglas deterministas + negaciones + fallback semántico (`0.89`) |
| **7** | **Recomendación de Plantilla** | `#243` | `clinical_features.py` (`TemplateRecommender`) | Top-1 Acc **`100 %`** (10/10 en 5 especialidades) | `179.5 ms` | `top2_mean` sobre 3 anclas/plantilla, `min_score=0.78` |
| **8** | **Libreta Inteligente (Resaltado UI)** | `#215` | `clinical_features.py` (`annotate_smart_notebook`) | Acc **`96.15 %`** · Ruido `needs_review` **`100 %`** · Vitales `100 %` | `339.9 ms` | Mapeo + colores por sección + flag `needs_review` si `POR_UBICAR` |

*\*Nota sobre `#225`*: el `25 %` restante en el golden set (`pediatria` y `farmacologia`) recuperó documentos oficiales válidos del propio corpus (`9275326002_spa` AIEPI y `a95076_spa` Lista Modelo OMS) que no estaban listados como equivalentes en `expected_doc_ids`.

---

## 3. Guía Detallada de Implementación por Capacidad

### Capacidad 1: RAG Clínico Híbrido Offline (RRF: Coseno + FTS5 BM25) (`#225`)

- **Referencia**: `SqliteRagIndex` y `query_sqlite_rag_hybrid()` en `src/mednexo_ml/rag/pack.py`; evaluación en `src/mednexo_ml/rag/evaluate.py`.
- **Esquema SQLite en `rag_ligero.db`**:
  - Tabla `chunks(chunk_id, doc_id, source_file, page_start, page_end, section, specialty, pathology_json, content_type, entities_json, summary, text, embedding BLOB)`.
  - Tabla virtual `chunks_fts` (FTS5 con `tokenize = 'unicode61 remove_diacritics 2'`).
- **Flujo exacto en producción**:
  1. Vectorizar la consulta con prefijo `"query: " + query_text` y normalizar en L2.
  2. **Rama densa**: multiplicar matriz en RAM `chunks_matrix @ q_vec` y tomar los `pool_k = max(20, top_k * 4)` mejores índices.
  3. **Rama léxica FTS5**: extraer tokens alfanuméricos de `>= 3` caracteres excluyendo stopwords en español (`con, del, las, los, para, por, que, una...`), construir consulta `"tok1" OR "tok2" ...` (máx. 8 tokens) y ejecutar:
     ```sql
     SELECT chunk_id FROM chunks_fts
     WHERE chunks_fts MATCH ?
     ORDER BY bm25(chunks_fts)
     LIMIT ?;
     ```
  4. **Fusión RRF**:
     $$\text{rrf}(d) = \frac{0.65}{60 + \text{rank}_{\text{dense}}(d)} + \frac{0.35}{60 + \text{rank}_{\text{fts}}(d)}$$
  5. Ordenar por `rrf` descendente (desempate por coseno denso) y devolver `top_k` con cita exacta (`source_file`, `page_start`, `page_end`, `section`).
- **Guardrail crítico (Abstención)**:
  - **Conservar siempre el `score` coseno real** (`chunks_matrix[idx] @ q_vec`) en cada resultado devuelto, NO sustituirlo por `rrf_score`.
  - Si `hits[0].score < 0.86`, la app DEBE **abstenerse** (*"No se encontró evidencia suficiente en las guías clínicas locales"*) para evitar respuestas fuera de dominio.

---

### Capacidad 2: Mapeo Semántico de Campos Clínicos + Regex de Signos Vitales (`#239`)

- **Referencia**: `src/mednexo_ml/rag/field_mapper.py` y plantilla de anclas `configs/field_anchors_v1.yaml`.
- **Secciones soportadas**: `MOTIVO_CONSULTA`, `ANTECEDENTES`, `EXAMEN_FISICO`, `IMPRESION_DIAGNOSTICA`, `PLAN_TRATAMIENTO` y fallback seguro `POR_UBICAR`.
- **Preparación offline (una sola vez)**:
  - Vectorizar las 8 anclas por sección (40 vectores × 384 float32 ≈ 60 KB en JSON/binario dentro de los assets de la app) con prefijo `"query: "`.
- **Flujo en tiempo real al terminar dictado/escaneo**:
  1. **Segmentación** (`segment_clinical_text`): dividir por saltos de línea, punto final **sin cortar decimales** (`(?<!\d)\.(?!\d)`) ni abreviaturas (`Dr., Dra., aprox., vs.`), y conectores clínicos (`Al examen físico`, `Antecedentes:`, `Impresión diagnóstica:`, `Se indica`).
  2. **Vectorización en lote (batch)**: codificar todos los segmentos en una sola llamada con prefijo `"query: "`.
  3. **Scoring `top2_mean`**: para cada sección, promediar las 2 mayores similitudes coseno contra sus anclas (más estable que `max` o centroide simple).
  4. **Regla de seguridad (`POR_UBICAR`)**: si `best_score < 0.85` (estricto: `0.88`) **o** `(best_score - second_score) < 0.005`, enviar a `POR_UBICAR`.
  5. **Extracción fina con Regex**: ejecutar `extract_vitals_regex()` **solo** sobre el texto asignado a `EXAMEN_FISICO` para extraer `ta_sistolica`, `ta_diastolica`, `fc_lpm`, `fr_rpm`, `temp_c`, `spo2_pct`, `peso_kg`, `talla_cm`, `glicemia_mg_dl`.

---

### Capacidad 3: Sugerencias de Terminología CIE-10 con Filtro de Negaciones (`#241`)

- **Referencia**: `Cie10Suggester` en `src/mednexo_ml/rag/cie10_suggest.py`.
- **Índice en memoria**: cargar `SELECT code, description, level, source, embedding FROM cie10 WHERE level >= 2 AND code NOT LIKE '%-%'` (14,213 códigos hoja/subcategoría; ~21 MB en RAM).
- **Optimización de flujo (encadenamiento)**:
  - **No ejecutar sobre la nota cruda completa**. Ejecutar únicamente sobre los bloques ya mapeados a `IMPRESION_DIAGNOSTICA` + `ANTECEDENTES` (evita ruido de signos vitales y posología, y acelera ~3×).
- **Flujo exacto**:
  1. **Extracción de spans** (`extract_candidate_spans`):
     - Dividir por delimitadores sin romper decimales ni signos vitales (`_CLAUSE_SPLIT_RE`).
     - **Descartar cláusulas no diagnósticas** (`mg, ml, lpm, mmHg, solicitar, administrar...`).
     - **Descartar cláusulas negadas** (`_NEGATION_RE`: `niega`, `no refiere`, `no presenta`, `sin antecedentes`, `sin signos de`, `descarta`, `ausencia de`, `negativo para` al inicio de la cláusula). *Nota*: `"dengue sin signos de alarma"` se conserva porque `sin signos de` no está al inicio.
     - Limpiar prefijos (`refiere`, `se plantea`, `cuadro compatible con`) y sufijos temporales (`desde hace 3 días`).
  2. **Puente coloquial ligero** (`_COLLOQUIAL_EXPANSIONS`, <3 KB): enriquecer expresiones coloquiales antes de vectorizar (ej. `"presión alta"` → `"presión alta (hipertensión arterial esencial primaria)"`, `"infección de orina"` → `"... (infección de vías urinarias sitio no especificado)"`, `"covid-19"` → `"... (COVID-19 virus identificado)"`).
  3. **Batch encoding**: vectorizar todos los spans detectados en **una sola llamada** con prefijo `"query: "`.
  4. **Penalización contextual de capítulos especiales** (vital para `Recall@1 = 100 %`):
     - Si la nota NO menciona embarazo/parto → restar `-0.06` a capítulo `O`.
     - Si NO menciona neonato/perinatal → restar `-0.06` a capítulo `P`.
     - Si NO menciona accidente/trauma/fractura → restar `-0.07` a `V, W, X, Y` y `-0.04` a `S, T`.
     - Si NO menciona tamizaje/vacuna/chequeo → restar `-0.05` a capítulo `Z`.
  5. **Refuerzo léxico FTS5**: sumar `+0.015` a códigos que hagan match en `cie10_fts`.
  6. **Umbral de sugerencia**: mostrar sugerencia en UI solo si `top1.score >= 0.84`.
- **Gotcha de formato CIE-10**: en `cie-10.csv` los códigos de 4 caracteres de la OMS vienen sin punto (ej. `N390`, `K801`), mientras los post-2019 añadidos llevan punto (`U07.1`). Normalizar al mostrar en UI si se desea formato `N39.0`.

---

### Capacidad 4: Cruce Semántico del Historial del Paciente (`#242`)

- **Referencia**: `PatientHistoryIndex` en `src/mednexo_ml/rag/clinical_features.py`.
- **Almacenamiento local (privacidad)**: cada vez que el médico guarda una evolución del paciente `P`, calcular y guardar su vector (`passage: <resumen>. <texto>`, 1.5 KB) en la base local **cifrada** del dispositivo (SQLCipher), nunca en telemetría.
- **Flujo al abrir/redactar nueva evolución**:
  1. Vectorizar la evolución actual con prefijo `"query: "`.
  2. Calcular coseno contra las notas previas de ese mismo paciente y calcular `mediana = median(scores)` (cuando haya `>= 3` notas).
  3. **Regla anti falsas alarmas (calibrada)**: mostrar antecedente solo si:
     - `score >= 0.84` **Y**
     - `(score - mediana) >= 0.015` (el margen relativo sobre la mediana eliminó 2/2 falsas alarmas en consultas no relacionadas como esguince de tobillo o tapón de cerumen).
- **Recomendación de UX**: renderizar como **panel lateral pasivo** (*"Antecedentes posiblemente relacionados"*), nunca como alerta roja bloqueante.

---

### Capacidad 5: Búsqueda Global Inteligente en Notas del Médico (`#157`)

- **Referencia**: `DoctorNotesSearchIndex` en `src/mednexo_ml/rag/clinical_features.py`.
- **Flujo**:
  - Indexar cada nota guardada con `"passage: <especialidad> | <texto>"` en almacenamiento local cifrado.
  - Al escribir en el buscador global de la app, vectorizar `"query: <búsqueda>"`, calcular producto punto contra la matriz de notas del médico y devolver top-K con `score >= 0.75`.
  - **Opcional recomendado**: combinar con `LIKE`/FTS5 sobre nombres de medicamentos o fechas exactas para cubrir búsquedas mixtas (ej. `"amoxicilina octubre"`).
- **Por qué vale la pena**: en el benchmark local logró **100 % Recall@1** frente a **16.7 %** del `LIKE` tradicional cuando el médico busca por síntomas o conceptos en lugar de palabras literales.

---

### Capacidad 6: Detección de Alertas de Alergias y Contraindicaciones en el Plan

- **Referencia**: `check_allergy_contraindications()` en `src/mednexo_ml/rag/clinical_features.py`.
- **Arquitectura de seguridad en 2 capas (determinista primero, semántica como respaldo)**:
  1. **Extracción segura de alergias desde `ANTECEDENTES`**:
     - Dividir por cláusulas (`[.;\n]+`) y **ignorar inmediatamente** cualquier cláusula que cumpla `_ALLERGY_NEGATION_RE` (`niega alergias`, `sin alergias`, `no refiere alergia...`).
     - Extraer sustancias con `_ALLERGY_EXTRACT_RE`, admitiendo adjetivos clínicos intermedios (`alergia documentada/conocida/severa/grave/previa a ...`).
  2. **Capa 1 — Familias farmacológicas deterministas (`severity: "high"`, `< 2 ms`)**:
     - Mapear triggers a familias de reactividad cruzada (`betalactamicos_penicilina`, `aines`, `sulfonamidas`, `macrolidos`, `fluoroquinolonas`, `cefalosporinas`, `yodo_contraste`) y verificar coincidencia por palabra completa (`\b...\b`) en `PLAN_TRATAMIENTO` sin acentos.
     - Incluir también coincidencia directa por nombre exacto de sustancia si no pertenece a una familia predefinida.
  3. **Capa 2 — Respaldo semántico (`severity: "warning"`)**:
     - Solo si una alergia declarada no coincidió con ninguna familia ni por nombre exacto, comparar su embedding (`query: `) contra las cláusulas del plan (`threshold = 0.89`).
- **UX**: las alertas `severity: "high"` sí ameritan banner visible de confirmación antes de guardar/imprimir la receta.

---

### Capacidad 7: Recomendación Automática de Plantilla por Especialidad (`#243`)

- **Referencia**: `TemplateRecommender` en `src/mednexo_ml/rag/clinical_features.py`.
- **Flujo**:
  - Cada plantilla del catálogo del médico define 3–4 frases ancla cortas (vectorizadas una sola vez con prefijo `"query: "`).
  - Al recibir las primeras 1–2 frases dictadas (o el motivo de consulta inicial), calcular `top2_mean` por plantilla.
  - Si `top_score >= 0.78`, sugerir abrir automáticamente esa plantilla (en benchmark: **100 % Top-1 Accuracy** en Obstetricia, Trauma, Pediatría, Cardiología y Salud Mental); si es menor, mantener plantilla general o selección manual.

---

### Capacidad 8: Resaltado y Revisión Asistida en la "Libreta Inteligente" (`#215`)

- **Referencia**: `annotate_smart_notebook()` en `src/mednexo_ml/rag/clinical_features.py`.
- **Flujo**:
  - Reutiliza `map_clinical_text()` y devuelve una lista de bloques listos para renderizar en Flutter con:
    - `section`, `color_hex`, `badge` (ej. `MOTIVO_CONSULTA` → `#2563EB`, `EXAMEN_FISICO` → `#059669`, `POR_UBICAR` → `#6B7280`),
    - `confidence_level`: `"high"` (`score >= 0.87` y `margin >= 0.01`), `"medium"`, o `"low"` (`POR_UBICAR`),
    - `needs_review: true` cuando `section == "POR_UBICAR"`,
    - `inline_vitals`: diccionario de signos vitales extraídos en ese bloque si es `EXAMEN_FISICO`.
- **UX**: el médico ve de un vistazo qué clasificó la IA y solo revisa manualmente los bloques marcados con `needs_review: true` antes de confirmar el guardado en la historia clínica.

---

## 4. Patrón Recomendado de Integración en Flutter (Orquestación de un Turno)

### 4.1 Secuencia de arranque (background `Isolate`)
1. Verificar `manifest.json` (firma Ed25519 + `min_app` + `SHA-256` de `rag_ligero.db`).
2. Inicializar `OrtSession` (ONNX Runtime INT8 de `intfloat/multilingual-e5-small`) + caché LRU en memoria.
3. Cargar en RAM:
   - Anclas de secciones (`field_anchors_v1`, ~60 KB) y anclas de plantillas (`~10 KB`).
   - Matriz `chunks` (`~9 MB`) y matriz `cie10` (`~21 MB`) desde `rag_ligero.db`.

### 4.2 Flujo encadenado durante una consulta médica
```text
Dictado / Escaneo del médico
   │
   ├─► (Primeras 1-2 frases) ──► [7] TemplateRecommender (#243) → Sugiere plantilla
   │
   ├─► (Nota completa) ────────► [2+8] Field Mapper + Smart Notebook (#239, #215)
   │                                  ├─► Vitales Regex (solo sobre EXAMEN_FISICO)
   │                                  ├─► [6] Alergias/Contraindicaciones (<2 ms, ANTECEDENTES vs PLAN)
   │                                  ├─► [3] Sugerencias CIE-10 (#241, solo sobre DX + ANTECEDENTES)
   │                                  └─► [4] Cruce Historial Paciente (#242, panel lateral pasivo)
   │
   └─► (Bajo demanda del médico)
          ├─► [1] Consulta RAG Híbrido (#225) con citas exactas y abstención (<0.86)
          └─► [5] Búsqueda Global en Notas (#157)
```

### 4.3 Reglas de privacidad y verificación antes de lanzar
- **Cero PHI en red o logs**: los vectores de notas de pacientes (`#242`) y del médico (`#157`) deben almacenarse cifrados en el dispositivo y jamás enviarse en telemetría.
- **Reproducibilidad**: cualquier ajuste a umbrales, regexes o reglas en `Proyecto-Clinico` debe mantenerse alineado con las suites de este repositorio:
  - `make check` (47 tests unitarios + lint + smoke + higiene).
  - `scripts/rag/11_benchmark_e2e_offline.py` (flujo intercalado + gate `#225`).
  - `scripts/rag/12_benchmark_high_value_features.py` (evaluación de las 5 funciones de alto valor).
