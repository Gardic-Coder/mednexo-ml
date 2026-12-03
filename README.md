# MedNexo ML

Entrenamiento, destilación y evaluación de los modelos propios de **MedNexo**:
extracción de campos clínicos, OCR y reconocimiento de voz (ASR).

Este repositorio contiene **solo código**. No contiene datos de pacientes, ni
pesos, ni artefactos de entrenamiento. Todo eso vive en repositorios **privados**
de Hugging Face y se referencia por revisión inmutable.

- Repositorio de producto: [Gardic-Coder/Proyecto-Clinico](https://github.com/Gardic-Coder/Proyecto-Clinico)
- Tablero del MVP: <https://github.com/users/Gardic-Coder/projects/1>
- Issues del flujo B: [#59](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/59) a [#64](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/64)

---

## 1. Qué es y qué no es

| Este repositorio | Hugging Face privado |
|---|---|
| Código de corpus, shards, entrenamiento, evaluación y export | Datasets, pesos, runs, model cards, `SHA256SUMS` |
| Tests de CPU y CI sin secretos | Artefactos grandes, versionados por commit |
| Notebooks finos para Colab | Estado de ejecución y checkpoints |

Reglas duras:

1. **Nunca** se commitea PHI real, ni siquiera de prueba.
2. **Nunca** se commitean pesos (`.onnx`, `.pt`, `.safetensors`, etc.).
3. El servidor de MedNexo usa un token de HF de **solo lectura**.
4. La app descarga modelos **del servidor**, nunca directamente de HF.
5. Un tag publicado y una revisión de HF no se reescriben.

---

## 2. Cómo encaja con el producto

```text
Proyecto-Clinico (producto)              mednexo-ml (este repo)
  app Flutter + API Go                     código ML + notebooks + CI
  issues #56–#64                           tests de CPU
        │                                        │
        │ contrato: catálogo de modelos          │ escribe artefactos
        └───────────────┬────────────────────────┘
                        ▼
                Hugging Face privado
          datasets · pesos · runs · model cards
                        │
                        │ solo lectura, desde el servidor
                        ▼
                  API Go → app Flutter
```

El único contrato entre ambos repositorios es el **catálogo de modelos**:
[`docs/catalog-contract.md`](docs/catalog-contract.md) y
[`src/mednexo_ml/catalog/schema.json`](src/mednexo_ml/catalog/schema.json).
El producto no clona, compila ni testea este repositorio.

---

## 3. Mapa del repositorio

```text
mednexo-ml/
├── src/mednexo_ml/
│   ├── catalog/       # esquema y validación del catálogo
│   ├── corpus/        # generador sintético con ground truth exacto
│   ├── shards/        # manifiesto JSONL, reanudación, sha256
│   ├── hub/           # subida/descarga HF y verificación
│   ├── provenance/    # run.json: git SHA, config, versiones, métricas
│   ├── train/         # entrenamiento por tarea
│   ├── eval/          # CER, exact match, métricas por tarea
│   ├── export/        # exportación ONNX int8
│   └── cli.py         # interfaz `mednexo-ml`
├── notebooks/         # orquestación fina para Colab (sin lógica)
├── configs/           # YAML por tarea
├── docs/              # contrato, HF, Colab free, ADR
├── tests/             # suite de CPU, sin red
└── .github/workflows/ # CI: lint + test + smoke
```

**Regla de oro:** la lógica vive en `src/`; los notebooks solo llaman al CLI.
Así todo es testeable en CPU y una sesión de Colab se puede reanudar sin perder
trabajo.

---

## 4. Puesta en marcha

Requisitos: Python 3.11 o 3.12. No hace falta GPU para el smoke ni para los tests.

```bash
git clone https://github.com/Gardic-Coder/mednexo-ml.git
cd mednexo-ml
make install      # entorno virtual + dependencias de desarrollo
make check        # lint + tests + smoke local
```

Para entrenamiento real (Colab o máquina con GPU):

```bash
make install-train
```

### Comandos principales

| Comando | Qué hace |
|---|---|
| `mednexo-ml corpus generate --out data/corpus --count 40 --seed 7` | Genera reportes sintéticos con GT |
| `mednexo-ml shard build --corpus data/corpus --out data/shards --shard-size 100` | Agrupa en shards + manifiesto |
| `mednexo-ml shard status --manifest data/shards/manifest.jsonl` | Resume el estado y lo pendiente |
| `mednexo-ml shard verify --manifest ... --root data/shards` | Verifica sha256 de los `done` |
| `mednexo-ml train --task ocr --config configs/ocr/base.yaml --smoke` | Valida la plomería |
| `mednexo-ml export --out artifacts/smoke.onnx` | ONNX trivial de smoke |
| `mednexo-ml provenance --config ... --out runs/run.json` | Escribe procedencia |
| `mednexo-ml catalog validate --file catalog.json` | Valida el contrato |
| `mednexo-ml smoke --out /tmp/mednexo-ml-smoke` | Pipeline completo local |

`make check` es exactamente lo que corre el CI.

---

## 5. Flujo Colab free

El repo es público precisamente para que Colab lo clone sin credenciales. El
token de escritura de HF se guarda en **Colab Secrets**, nunca en el notebook.

1. Abrir `notebooks/00_hf_smoke.ipynb` en Colab.
2. Ejecutar una vez para validar el token y el roundtrip a HF.
3. Usar el notebook de la tarea (`20_fieldmap_train`, `31_ocr_train`, `40_asr_train`).
4. Procesar **un shard por sesión** (< 3 h en Colab free).
5. Subir el shard, actualizar el manifiesto y salir.
6. Si la sesión se corta, relanzar: el manifiesto salta lo hecho.

Detalles y límites en [`docs/colab-free.md`](docs/colab-free.md).

---

## 6. Datos y artefactos

- **Corpus sintético:** `corpus/` genera documentos deterministas con texto y
  spans de PHI ficticia. Misma semilla ⇒ mismo corpus.
- **Dataset clínico por plantilla:** `synth/` genera notas sintéticas con spans
  exactos, ruido OCR/ASR y splits sin fuga. Contrato en
  [`docs/synth-dataset.md`](docs/synth-dataset.md).
- **Ejemplos para el extractor:** `fieldmap data` convierte esos shards en
  ejemplos `(texto, descripción de campo, span)` con negativos y descripciones
  aumentadas. Contrato en
  [`docs/fieldmap-dataset.md`](docs/fieldmap-dataset.md).
- **Datos públicos:** solo si la licencia lo permite y queda registrado en la
  model card.
- **Audio:** nunca audio real de pacientes. Para validar el pipeline se usa TTS
  y audio sintético.
- **Pesos:** repos privados por tarea (`Gardic/mednexo-fieldmap`, `-ocr`,
  `-asr`), referenciados por commit, con `SHA256SUMS`.

Nombres, layout y tokens en [`docs/hf-layout.md`](docs/hf-layout.md).

---

## 7. Catálogo de modelos

El catálogo es lo que consume la API (#56) y la app (#57):

```json
{
  "schema": 1,
  "models": {
    "fieldmap": {
      "id": "mednexo-fieldmap",
      "version": "0.1.0",
      "revision": "<commit sha de HF>",
      "engine": "onnxruntime",
      "license": "Apache-2.0",
      "min_app": "0.2.0",
      "status": "experimental",
      "files": [
        {"name": "model.onnx", "url": "/v1/models/fieldmap/0.1.0/model.onnx", "sha256": "<64 hex>", "bytes": 1}
      ]
    },
    "ocr": {"...": "..."},
    "asr": {"...": "..."}
  }
}
```

Reglas:

- `revision` es un commit de HF, nunca `main`.
- `status` solo pasa a `stable` cuando #63 emite el informe del gate.
- El tag de GitHub es la versión; el commit de HF es la revisión.
- Un tag publicado no se reescribe.

Contrato completo: [`docs/catalog-contract.md`](docs/catalog-contract.md).

---

## 8. Privacidad (no negociable)

- El servidor **no almacena PII** de pacientes.
- Este repo no recibe datos reales; el corpus es sintético.
- Los repos de HF son **privados** y solo el servidor los lee con token de lectura.
- La telemetría es PII-free (ver ADR 0007 del repo de producto).
- Si un notebook imprime una muestra, debe ser sintética y estar marcada como tal.

---

## 9. Estado y hoja de ruta

| Tarea | Issue | Estado |
|---|---|---|
| Scaffold `ml/` + pipeline + HF | #59 | en curso |
| Extracción de campos | #60 | pendiente |
| OCR | #61 | pendiente |
| ASR | #62 | pendiente |
| Evaluación y model cards | #63 | hecho |
| Dataset clínico sintético | #67 | hecho |
| ADR del catálogo | #64 | pendiente |

Gate **GB0**: integrar un modelo público de punta a punta (HF → servidor → app)
antes de entrenar nada propio.
Gate **GB1** por modelo: superar el baseline público, cumplir tamaño/latencia,
licencia limpia y model card.

El arnés de evaluación, el formato de los sets golden y los umbrales del gate
están en [`docs/eval.md`](docs/eval.md).

---

## 10. Contribución

Se aplican las mismas reglas que en el repo de producto, adaptadas a Python.
Ver [`CONTRIBUTING.md`](CONTRIBUTING.md).

Los issues de flujo B se gestionan en `Proyecto-Clinico` (#59–#64) para que el
avance sea visible en el tablero del MVP. Este repo solo referencia y comenta
resultados; no duplica el backlog.

---

## Licencia

Apache-2.0. Ver [`LICENSE`](LICENSE).
