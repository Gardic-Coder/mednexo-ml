# Evaluación por tarea y model cards (#63)

La vara de medir de los tres modelos refinados. Un solo comando toma un set
golden y las predicciones de varios candidatos (público, propio y maestro),
calcula métricas, aplica el gate GB1 y escribe el informe y las model cards.

Esto **no** decide producto. El informe dice si un artefacto puede publicarse
como `stable`; la sustitución en la app la decide el flujo principal
(`Proyecto-Clinico`).

## 1. Un comando

```bash
mednexo-ml eval suite \
  --suite eval/demo/suite.yaml \
  --out reports/gb1

# Falla si algún candidato no supera el gate (para CI o publicación).
mednexo-ml eval suite \
  --suite eval/demo/suite.yaml \
  --out reports/gb1 \
  --fail-on-gate
```

Salida:

```text
reports/gb1/
├── report.json          # métricas, gates y procedencia
├── report.md            # informe legible
└── model-cards/
    ├── fieldmap-propio.md
    ├── ocr-propio.md
    └── asr-propio.md
```

## 2. Formato de la suite

```yaml
suite: gb1-demo
dataset_revision: synthetic-demo-v0
baseline: publico            # se puede sobrescribir por tarea
tasks:
  fieldmap:
    golden: fieldmap/golden.jsonl
    candidates:
      publico:
        path: fieldmap/publico.jsonl
        model: { name: extractor-publico, version: "0.1", license: Apache-2.0 }
      propio:
        path: fieldmap/propio.jsonl
        model: { name: mednexo-fieldmap, version: "0.1.0", license: Apache-2.0, bytes: 18874368 }
      maestro:
        path: fieldmap/maestro.jsonl
        gate: false          # referencia: se compara, no se publica
        model: { name: profesor-sintetico, version: "0.1" }
  ocr: { ... }
  asr: { ... }
```

Reglas:

- Las rutas son relativas al archivo de la suite.
- `baseline` debe existir entre los candidatos de la tarea.
- `gate: false` marca un candidato como referencia (el maestro): aparece en la
  tabla y en su model card, pero no se le exige gate ni cuenta para
  `--fail-on-gate`.
- `model` es opcional; si falta, la model card muestra `—` en esos campos.
- `bytes` del modelo se inyecta como `model_bytes`, que es lo que mide el gate
  de OCR.

También se acepta JSON (`.json`).

## 3. Sets golden

Los sets golden están versionados, son sintéticos y **no se tocan durante el
entrenamiento**. Cada suite vive en su carpeta (`eval/<suite>/`) y cada tarea
declara la revisión del dataset en `dataset_revision`.

### Fieldmap

`golden.jsonl`:

```json
{"id": "f-001", "text": "Paciente: Ana Pérez. Motivo: cefalea intensa.", "fields": {"paciente": {"value": "Ana Pérez", "span": [10, 19]}, "motivo": {"value": "cefalea intensa", "span": [29, 44]}, "alergias": {"value": ""}}}
```

`predicciones.jsonl`:

```json
{"id": "f-001", "fields": {"paciente": {"value": "Ana Pérez", "span": [10, 19]}, "motivo": {"value": "cefalea intensa", "span": [29, 44]}}, "corrections": [{"field_id": "motivo", "before": "cefalea intensa", "after": "cefalea intensa"}], "latency_ms": 180}
```

- `value` vacío o ausente = campo no encontrado.
- `span` es `[inicio, fin)` sobre `text`; debe cumplir `text[start:end] == value`.
- `corrections` alimenta la precisión del corrector y el conteo de cambios de
  dígitos. El corrector puede cambiar formato, nunca dígitos.

### OCR

```json
{"id": "o-001", "slice": "clean", "text": "Hemoglobina 12.5 g/dL."}
```

Predicción: `{"id": "o-001", "text": "...", "latency_ms": 1100}`. Las slices
esperadas son `clean`, `photo`, `table` y `low_res`; el gate compara la slice
`clean` contra el baseline para detectar regresiones.

### ASR

```json
{"id": "a-001", "slice": "clean", "text": "Paciente con cefalea intensa."}
```

Predicción: `{"id": "a-001", "text": "...", "latency_ms": 2800, "audio_seconds": 4.0}`.
`audio_seconds` es lo que permite calcular el RTF.

## 4. Gate GB1

Los umbrales viven en `src/mednexo_ml/eval/gates.py`.

| Tarea | Métrica | Umbral |
|---|---|---|
| fieldmap | F1 por campo | ≥ 0.85 |
| fieldmap | exact-match de valor | ≥ 0.90 |
| fieldmap | exact-match de span | ≥ 0.80 |
| fieldmap | precisión en campos vacíos | ≥ 0.95 |
| fieldmap | precisión del corrector | ≥ 0.99 |
| fieldmap | cambios de dígitos | = 0 |
| fieldmap | valores inventados | = 0 |
| fieldmap | latencia p95 | < 300 ms |
| ocr | mejora relativa de CER vs público | ≥ 20 % |
| ocr | latencia p95 por página | < 1.5 s |
| ocr | tamaño del modelo | ≤ 20 MiB |
| ocr | regresión de CER en limpio | ≤ 0 |
| asr | mejora relativa de WER vs público | ≥ 15 % |
| asr | recall de términos clínicos | ≥ baseline |
| asr | regresión de WER en limpio | ≤ 0 |
| asr | RTF | ≤ 1.0 |

Un candidato sin baseline no puede demostrar mejora: esos checks salen como
omitidos y el gate no se considera superado hasta que exista el baseline.

## 5. Qué registra el informe

Cada informe guarda:

- `dataset_revision` y ruta del golden.
- `provenance`: git SHA, si el árbol estaba sucio, versión de Python, plataforma,
  versiones de paquetes, hash de la configuración y notas.
- Métricas por candidato, con cortes (`slices`) cuando aplica.
- El resultado del gate con el valor, el operador y el umbral de cada check.
- La model card derivada del mismo informe, para que no haya dos fuentes de
  verdad.

## 6. Suite de demostración

`eval/demo/` es un set sintético y determinista que ejercita el arnés en CI. No
es un golden real: los golden de verdad se versionan junto a cada modelo
(#60, #61, #62). La demo sirve para verificar que:

- los tres runners producen métricas;
- el modelo propio pasa y el público no se gatea (es baseline);
- el maestro se muestra como referencia sin gate;
- se generan `report.json`, `report.md` y las model cards.

## 7. Añadir una tarea o un modelo

1. Crear la carpeta `eval/<suite>/`.
2. Escribir el golden y las predicciones en JSONL.
3. Añadir la tarea y los candidatos a `suite.yaml`.
4. Ejecutar `mednexo-ml eval suite` y revisar `report.md`.
5. Si el candidato es publicable, usar `--fail-on-gate` en CI.

Un runner nuevo se registra en `src/mednexo_ml/eval/suite.py` (`RUNNERS`) y su
gate en `gates.py`.

## 8. Límites

- El golden es sintético: mide regresiones, no sustituye una validación con
  datos reales.
- La comparación es relativa al baseline elegido; cambiar de baseline cambia el
  gate.
- El coste y el tamaño se miden sobre el artefacto exportado, no sobre el
  framework de entrenamiento.
- La demo no sustituye a los sets golden de los modelos refinados.
