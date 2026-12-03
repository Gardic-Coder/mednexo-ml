# Datos para el extractor schema-aware (#60.1)

El extractor de #60 no aprende de anotación manual: aprende del dataset
sintético de #67, donde cada valor es un substring exacto del texto publicado.

Este documento fija **cómo se convierte ese dataset en ejemplos de
entrenamiento**, qué se descarta y cómo se evita que el modelo memorice la
plantilla en vez de entender el campo.

## 1. Fuente

`Gardic/mednexo-data/synth-v0/` (privado):

- 2.000 documentos, 10 plantillas, 158 campos.
- Splits por plantilla: `train` 1.400, `valid` 300, `test` 300.
- `test` usa `referencia` y `soap-consulta`, plantillas que no aparecen en
  `train`.

Para entrenar se descargan los shards y se apunta el comando al directorio
`shards/`.

## 2. Contrato de ejemplo

```json
{
  "id": "mednexo-synth-clinical-train-000000#dosis",
  "doc_id": "mednexo-synth-clinical-train-000000",
  "split": "train",
  "template": "receta",
  "text": "...texto publicado...",
  "field_id": "dosis",
  "label": "Dosis",
  "prompt": "Dosis — cantidad por toma. Tipo: texto.",
  "type": "text",
  "value": "12.5 mg",
  "start": 412,
  "end": 419,
  "status": "exact",
  "weight": 1.0
}
```

Reglas:

1. `text[start:end] == value` siempre; el loader falla si no se cumple.
2. `prompt` se construye **solo** con `label`, `description`, `type`, `unit` y
   `enum`. Nunca incluye `field_id` ni `role`: el modelo debe generalizar a
   campos nuevos descritos con texto, no a identificadores opacos.
3. Los campos vacíos son ejemplos negativos (`start = end = null`, `value = ""`).
   Son el 3,4 % del dataset y enseñan a no inventar.
4. `field_id` se conserva en el JSONL solo para trazabilidad y evaluación; no
   entra en el prompt.

## 3. Política de ruido

| `status` | Significado | Uso |
|---|---|---|
| `exact` | El valor está intacto en el texto | Positivo con peso 1.0 |
| `uncertain` | El ruido alteró el valor; sigue siendo substring | Positivo con peso 0.5 (configurable) |
| `empty` | El campo no aparece en el documento | Negativo con peso 1.0 |
| `missing` | Sin etiqueta fiable | Se descarta |

El peso reducido de `uncertain` evita que un valor con OCR roto enseñe al
modelo a copiar texto corrupto como si fuera el valor canónico.

## 4. Augmentación de descripciones

El dataset tiene 101 descripciones únicas para 158 campos. Sin variación, el
modelo podría memorizar la cadena exacta y fallar con plantillas nuevas.

`FieldPrompt.variants()` genera 7 variantes deterministas por campo combinando:

- la descripción canónica con el tipo;
- reformulaciones de frase («Campo «X»: …», «Se busca …», «Etiqueta: …»);
- sinónimos conservadores (`nombre completo` → `nombre y apellidos`,
  `paciente` → `persona atendida`, `medicamento` → `fármaco`).

La variante se elige con `sha256(seed, doc_id, field_id)`, así que:

- es reproducible entre máquinas y sesiones;
- cambia por documento, no por campo, evitando que una sola frase se asocie
  siempre al mismo campo;
- solo se aplica en `train`; `valid` y `test` usan la descripción canónica.

## 5. Split y fuga

`assert_no_template_leakage` falla si una plantilla aparece en más de un split.
El split se hereda del dataset; el loader no lo rebaraja.

## 6. Construcción

```bash
mednexo-ml fieldmap data \
  --shards data/synth-v0/shards \
  --out data/fieldmap-v0 \
  --splits train,valid,test \
  --seed 67
```

Salida:

```text
data/fieldmap-v0/
├── train.jsonl
├── valid.jsonl
├── test.jsonl
└── stats.json
```

`stats.json` del build v0:

| Métrica | Valor |
|---|---|
| Documentos | 2.000 |
| Ejemplos | 31.032 |
| Positivos | 29.964 |
| Negativos | 1.068 |
| Prompts únicos (aumentados) | 707 |
| Prompts base | 101 |
| Ratio de vacíos | 3,4 % |

## 7. Validaciones

- Spans dentro de rango y coincidentes con el texto.
- Campo desconocido, span inválido o estado incoherente → error explícito.
- `empty` con valor o span → error.
- Sin fuga de plantilla entre splits.
- Escritura JSONL ordenada por `id` (diff estable entre ejecuciones).

## 8. Límites

- Solo español y solo las 10 plantillas de `synth-v0`. Una plantilla de
  producto nueva se evalúa como fuera de distribución.
- Los documentos son cortos (p50 ≈ 683 caracteres); las notas largas requerirán
  ventana o truncación en #60.3.
- `uncertain` no es ruido real de un OCR concreto: es el ruido sintético de
  #67. No sustituye una validación con documentos reales.
