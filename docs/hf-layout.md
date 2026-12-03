# Hugging Face: layout, repos y tokens

Todo artefacto vive en **Hugging Face privado**. GitHub solo guarda código.

## 1. Repositorios

| Repo HF | Tipo | Contenido | Quién escribe |
|---|---|---|---|
| `Gardic/mednexo-data` | dataset | Corpus sintético, shards, manifiestos | Colab / local |
| `Gardic/mednexo-fieldmap` | model | Pesos, tokenizer, config, model card | Colab |
| `Gardic/mednexo-ocr` | model | det/rec ONNX, diccionario, config | Colab |
| `Gardic/mednexo-asr` | model | Whisper int8, tokenizer, hotwords | Colab |
| `Gardic/mednexo-runs` | dataset | `run.json`, logs, métricas, informes | Colab |
| `Gardic/mednexo-catalog` | dataset | Catálogo publicado (`catalog.json`) | CI / manual |
| `Gardic/mednexo-ml-smoke` | dataset | Prueba de humo de #59 | Cualquiera |

Todos **privados**. El repo de código `mednexo-ml` es público y no requiere token
para clonar en Colab.

## 2. Layout dentro de cada repo

### Dataset de datos

```text
mednexo-data/
├── manifest.jsonl          # estado por shard
├── shards/
│   ├── shard-000.jsonl
│   └── shard-001.jsonl
├── SHA256SUMS
└── README.md
```

### Dataset clínico sintético (#67)

Se publica bajo `synth-v0/` dentro del repo de datos:

```text
mednexo-data/
└── synth-v0/
    ├── build.json              # semilla, recuento, hash de plantillas
    ├── manifest.jsonl          # estado por shard
    ├── qa.json                 # informe de spans, PII, fugas y duplicados
    ├── templates.jsonl         # catálogo de plantillas
    ├── dataset_card.md
    ├── SHA256SUMS
    └── shards/
        ├── train-00000.jsonl
        ├── valid-00000.jsonl
        └── test-00000.jsonl
```

`SHA256SUMS` va al final para cubrir el resto de archivos.

### Modelo

```text
mednexo-ocr/
├── model.onnx              # o det.onnx + rec.onnx
├── tokenizer.json
├── config.json
├── MODEL_CARD.md
├── SHA256SUMS
└── README.md
```

### Runs

```text
mednexo-runs/
└── 2026-12-02/
    ├── fieldmap-<sha>.json
    └── ocr-<sha>.json
```

## 3. Convenciones

- `SHA256SUMS` en la raíz de cada repo, generado tras la última subida.
- La model card incluye: datos, licencia, métricas, limitaciones, revisión.
- El catálogo apunta a una **revisión** (commit), no a `main`.
- No se suben duplicados: si un shard ya existe con el mismo sha256, se salta.
- Los nombres de archivo son estables; la versión va en el catálogo, no en el nombre.

## 4. Tokens

| Uso | Permiso | Dónde vive |
|---|---|---|
| Colab / entrenamiento | **write** | Colab Secrets (`HF_TOKEN`) |
| Servidor MedNexo | **read** | Variable de entorno del contenedor |
| CI del repo ML | ninguno | No toca HF |

Reglas:

1. Nunca se pega un token en un notebook ni en un commit.
2. El token de escritura no se usa en el servidor.
3. Si se filtra: revocar en HF y rotar en Colab y servidor.
4. `.env` está en `.gitignore`; `.env.example` no contiene valores.

## 5. Subida y reanudación

```bash
# Una vez por entorno
export HF_TOKEN=...

# Crear repo privado si no existe
mednexo-ml hub upload --repo Gardic/mednexo-data --file data/manifest.jsonl \
  --path-in-repo manifest.jsonl --create-repo --private

# Descargar una revisión concreta
mednexo-ml hub download --repo Gardic/mednexo-ocr --filename model.onnx \
  --revision <sha> --repo-type model --out artifacts/ocr
```

El manifiesto local es la fuente de verdad para reanudar: si un shard está
`done`, no se vuelve a procesar. El sha256 se verifica antes de marcar `done`.

## 6. Qué nunca se sube

- PHI real o datos de pacientes.
- Capturas de pantalla de la app con datos reales.
- Tokens, claves o `.env`.
- Artefactos sin model card ni licencia.
- Pesos que no pasan el gate (se quedan como `experimental`, no se borran).
