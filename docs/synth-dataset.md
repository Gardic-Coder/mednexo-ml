# Dataset clínico sintético (#67)

Pipeline reproducible para generar el corpus de entrenamiento del extractor
guiado por plantilla (#60). **No toca código de producto**: no hay API, app,
servidor ni distribución de catálogo en este flujo.

Todo el corpus es ficticio. Los nombres, cédulas, teléfonos y direcciones salen
de vocabularios sintéticos; no se usa ningún dato real de pacientes.

## 1. Contrato

El dataset vive en `src/mednexo_ml/synth/` y se construye con:

```bash
mednexo-ml synth build --out data/synth-v0 --count 2000 --seed 67
```

Propiedades garantizadas:

- **Determinista por semilla.** Misma semilla, plantillas y parámetros ⇒ mismos
  shards byte a byte.
- **Reanudable por shard.** `--resume` reutiliza los shards cuyo `sha256` sigue
  coincidiendo con el manifiesto.
- **Spans válidos al 100 %.** `text[start:end] == value` en todos los campos con
  span; QA bloquea la publicación si falla uno.
- **Sin valores generados.** Cada valor es un substring literal del texto.
- **Sin fuga entre splits.** Las plantillas se reparten sin solapamiento; `valid`
  y `test` usan plantillas que no aparecen en `train`.
- **Sin PII real.** Los identificadores son sintéticos y llevan checksum módulo
  11; los teléfonos usan el prefijo ficticio `0412-` y los correos
  `@example.test`.
- **Español.** QA verifica marcadores de idioma en cada documento.

## 2. Plantillas

Directorio: `src/mednexo_ml/synth/templates/*.json`.
Esquema: `src/mednexo_ml/synth/schema/template.schema.json` (JSON Schema
2020-12), validado en carga y en serialización.

Una plantilla declara secciones y campos:

```json
{
  "template_id": "soap-consulta",
  "name": "Nota SOAP de consulta",
  "version": "0.1",
  "language": "es",
  "sections": [
    {
      "section_id": "subjetivo",
      "title": "Subjetivo",
      "style": "narrative",
      "fields": [
        {
          "field_id": "motivo_consulta",
          "label": "Motivo de consulta",
          "description": "Síntoma principal referido por el paciente",
          "type": "text",
          "required": true,
          "role": "chief_complaint"
        }
      ]
    }
  ]
}
```

Campos soportados por campo: `field_id`, `label`, `description`, `type`
(`text`, `integer`, `decimal`, `date`, `datetime`, `identifier`, `enum`),
`cardinality` (`one` en v0), `required`, `enum`, `role`, `group`, `pii`, `unit`.
Por sección: `section_id`, `title`, `style` (`narrative`, `table`, `bullets`),
`fixed`, `fields`.

El catálogo de plantillas es la lista de cobertura del extractor: si un tipo de
documento no está, no se genera. Añadir una plantilla es añadir un JSON y sus
roles de valor.

Plantillas v0 (10, 158 campos): nota SOAP, evolución, ingreso, egreso,
interconsulta, laboratorio, referencia, contrarreferencia, receta y enfermería.

## 3. Registro

Cada línea de `shards/<split>-<n>.jsonl` es autocontenida:

```json
{
  "id": "mednexo-synth-clinical-test-000000",
  "dataset": "mednexo-synth-clinical",
  "dataset_version": "0.1.0",
  "split": "test",
  "template_id": "soap-consulta",
  "template_version": "0.1",
  "template": { "template_id": "soap-consulta", "sections": [] },
  "layout": "mixed",
  "noise_level": "hard",
  "noise_profile": "asr",
  "language": "es",
  "seed": "67|test|0|0",
  "text": "...",
  "text_sha256": "...",
  "fields": {
    "cedula": { "value": "HC-20459724-1", "span": [116, 129], "status": "exact" },
    "antecedentes": { "value": "", "span": null, "status": "empty" }
  },
  "empty_fields": ["antecedentes"],
  "pii_fields": ["cedula"],
  "slices": ["unseen-template", "hard-noise", "asr-noise"]
}
```

`template` es el JSON completo de la plantilla, de modo que el modelo puede
entrenarse con cualquier plantilla sin un join externo. `templates.jsonl`
contiene además el catálogo completo para inspección.

### Estados de span

| Estado | Significado | Uso recomendado |
|---|---|---|
| `exact` | El valor no fue tocado por el ruido. | Entrenamiento estricto y métricas de span. |
| `uncertain` | El ruido alteró el valor; sigue siendo substring del texto. | Entrenamiento con peso reducido o filtrado. |
| `missing` | El ruido borró el valor. | No es objetivo positivo. |
| `empty` | Campo opcional ausente en el documento. | Objetivo de “no extraer”. |

El ground truth es el texto publicado: si el ruido cambió un dígito, el valor
del registro es el dígito presente en el texto y el campo queda `uncertain`. El
corrector posterior puede normalizar formato, pero **nunca** cambiar dígitos ni
valores numéricos. Para entrenar el extractor con etiquetas limpias se filtran
`uncertain`/`missing`; el resto conserva el 100 % de spans válidos.

## 4. Splits y slices

Reparto por defecto: `train` 70 %, `valid` 15 %, `test` 15 %.
Las plantillas se ordenan por `template_id` y se parten 60/20/20: `train` no
comparte plantilla con `valid` ni con `test`.

Slices registrados en cada documento:

- `unseen-template`: `valid`/`test` con plantillas no vistas en `train`.
- `hard-noise`, `light-noise`, `medium-noise`: nivel de ruido.
- `ocr-noise`, `asr-noise`, `mixed-noise`: perfil de ruido.
- `empty-fields`: al menos un campo opcional ausente.
- `table-layout`, `narrative-layout`: layout forzado.
- `test-stress`: `test` con ruido `hard` y campos vacíos.

Distribución de ruido: `train` incorpora `clean`; `valid`/`test` priorizan
`medium`/`hard` para medir robustez.

## 5. Ruido

El ruido se aplica sobre una lista de caracteres que conserva el índice original
de cada uno. Después, cada span original se reproyecta al texto final:

- `clean`: sin cambios (identidad).
- `light`: sustituciones OCR/ASR leves, tildes.
- `medium`: más sustituciones, borrados, inserciones y números a palabras.
- `hard`: máxima tasa, omisión de palabras, `rn`/`m`, aplanado de tablas.

Perfiles: `none`, `ocr`, `asr`, `mixed`. El perfil `asr` convierte números a
palabras y añade muletillas; por eso muchos valores numéricos quedan
`uncertain`. No se inventan valores: solo se transforma el texto y se recalcula
el span.

## 6. QA

`qa.json` audita todo el dataset y bloquea la publicación si algo falla:

- spans dentro de rango y `text[start:end] == value`;
- `status` y `empty_fields` coherentes;
- campos obligatorios presentes y con cobertura;
- identificadores con checksum y teléfonos sintéticos;
- `text_sha256` correcto;
- idioma español;
- duplicados dentro de un split y entre splits;
- plantillas sin solapamiento entre splits.

Artefactos del build:

```text
data/synth-v0/
├── build.json            # parámetros + hash de plantillas
├── manifest.jsonl        # estado por shard (reanudación)
├── qa.json               # informe de QA
├── templates.jsonl       # catálogo de plantillas
├── dataset_card.md       # ficha del dataset
├── SHA256SUMS
└── shards/
    ├── train-00000.jsonl
    ├── valid-00000.jsonl
    └── test-00000.jsonl
```

## 7. Reanudar y publicar

```bash
# Reanudar sin regenerar shards ya verificados
mednexo-ml synth build --out data/synth-v0 --count 2000 --seed 67 --resume

# Publicar bajo synth-v0/ en el repo privado (SHA256SUMS al final)
cd data/synth-v0
for path in $(find . -type f ! -name SHA256SUMS | sort); do
  rel="${path#./}"
  mednexo-ml hub upload --repo Gardic/mednexo-data \
    --file "$path" --path-in-repo "synth-v0/$rel"
done
mednexo-ml hub upload --repo Gardic/mednexo-data \
  --file SHA256SUMS --path-in-repo synth-v0/SHA256SUMS
```

Reglas de publicación:

1. El repo de HF es **privado**; solo el servidor lo descarga.
2. El dataset se publica bajo `synth-v0/` dentro de `Gardic/mednexo-data`.
3. `SHA256SUMS` se sube al final para cubrir el resto de archivos.
4. La revisión se referencia por commit, no por `main`.
5. No se commitean datos ni pesos en GitHub (`hygiene` lo verifica).

## 8. Proveedor de valores

`DeterministicValueProvider` genera valores clínicamente coherentes sin red:
casos compatibles con medicación, signos vitales, laboratorio y PII ficticia.

`CallableValueProvider` es una interfaz opcional para aportar **solo valores**
(por ejemplo con un LLM). El renderizador sigue proyectando los spans y QA sigue
siendo obligatorio. Un proveedor externo nunca aporta etiquetas ni spans y no se
usa en CI.

## 9. Limitaciones

- Las plantillas v0 son un catálogo inicial, no todo el espacio clínico.
- El texto sintético imita estilo y estructura, pero no sustituye validación
  clínica ni datos reales anonimizados.
- Las métricas del dataset (cobertura, spans, duplicados) no miden calidad
  semántica; para eso está la evaluación golden de `docs/eval.md`.
- El pipeline no entrena ni evalúa; eso vive en #60 y #63.

## 10. Licencia

`Apache-2.0` para código y corpus generado. Las plantillas y el vocabulario son
ficticios.
