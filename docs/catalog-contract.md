# Contrato del catálogo de modelos

Este documento es el **único contrato** entre `mednexo-ml`, la API Go (#56) y la
app Flutter (#57). Cualquier cambio aquí requiere PR en ambos lados.

- Esquema ejecutable: [`src/mednexo_ml/catalog/schema.json`](../src/mednexo_ml/catalog/schema.json)
- Validador: `mednexo-ml catalog validate --file catalog.json`
- Consumidores: `GET /v1/models` y `GET /v1/models/{task}/{version}` (#56)

---

## 1. Forma del catálogo

```json
{
  "schema": 1,
  "updated_at": "2026-12-02T12:00:00Z",
  "models": {
    "ocr": {
      "id": "mednexo-ocr",
      "version": "0.1.0",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "engine": "onnxruntime",
      "license": "Apache-2.0",
      "min_app": "0.2.0",
      "status": "experimental",
      "model_card": "https://huggingface.co/Gardic/mednexo-ocr/blob/<revision>/MODEL_CARD.md",
      "files": [
        {
          "name": "det.onnx",
          "url": "/v1/models/ocr/0.1.0/det.onnx",
          "sha256": "64 caracteres hex en minúscula",
          "bytes": 12345678
        }
      ]
    },
    "asr": { "...": "..." },
    "fieldmap": { "...": "..." }
  },
  "fallbacks": {
    "ocr": "public",
    "asr": "public",
    "fieldmap": "none"
  }
}
```

### Campos obligatorios por modelo

| Campo | Tipo | Regla |
|---|---|---|
| `id` | string | Nombre estable del modelo |
| `version` | string | Semver de la versión publicada |
| `revision` | string | Commit SHA de HF, mínimo 7 chars, **nunca `main`** |
| `engine` | string | `onnxruntime` u otro runtime soportado |
| `license` | string | SPDX; debe permitir uso comercial |
| `min_app` | string | Versión mínima de la app que lo entiende |
| `status` | enum | `experimental`, `stable`, `deprecated` |
| `files` | array | Al menos un archivo con `name`, `url`, `sha256`, `bytes` |

### Reglas de integridad

1. `sha256` es el hash del archivo servido, no del archivo en HF.
2. `bytes` es el tamaño exacto; el cliente lo usa para reservar y verificar.
3. `url` es relativa al servidor de MedNexo. La app no conoce HF.
4. `revision` fija el artefacto: el servidor cachea por `(task, version, revision)`.
5. `status: stable` solo después del informe de gate de #63.
6. `deprecated` se mantiene descargable durante al menos una versión de app.

---

## 2. Resolución en la app

Orden de selección por tarea:

```text
1. modelo propio estable y compatible con la app
2. modelo propio experimental si el usuario activa el modo de prueba
3. modelo público/fallback si está permitido
4. funcionalidad desactivada con aviso claro
```

El flujo B **nunca bloquea** el MVP: si no hay modelo, la app sigue funcionando
con el flujo OAuth y las calculadoras.

---

## 3. Entrega de archivos

- `GET /v1/models` devuelve el catálogo completo (ETag + `Cache-Control`).
- `GET /v1/models/{task}/{version}` devuelve una entrada.
- `GET /v1/models/{task}/{version}/{file}` sirve el binario con:
  - `Content-Length` exacto,
  - `ETag` = sha256,
  - `Accept-Ranges: bytes`,
  - soporte de `Range` para reanudar.
- El servidor cachea en disco y valida el sha256 antes de servir.
- Un fallo de integridad invalida la entrada y se sirve la versión anterior.

---

## 4. Versionado

| Concepto | Dónde vive | Ejemplo |
|---|---|---|
| Versión de código | Tag de GitHub | `fieldmap-v0.1.0` |
| Versión de artefacto | `version` del catálogo | `0.1.0` |
| Revisión inmutable | Commit de HF | `0123abc...` |
| Compatibilidad de app | `min_app` | `0.2.0` |

Nunca se reescribe un tag ni se cambia el contenido de una revisión publicada.
Si hay que corregir, se publica `0.1.1` con nueva revisión.

---

## 5. Criterios de gate (GB1)

Antes de marcar `stable`:

| Tarea | Métrica | Umbral |
|---|---|---|
| OCR | CER vs baseline público | ≥ 20 % de mejora relativa |
| OCR | Tamaño | ≤ 20 MB |
| OCR | Latencia | < 1.5 s por página en móvil de referencia |
| ASR | WER vs baseline público | ≥ 15 % de mejora relativa |
| Fieldmap | F1 de campos | ≥ 0.85 |
| Fieldmap | Exact match | ≥ 0.90 |
| Fieldmap | Precisión del corrector | ≥ 0.99 y **cero cambios de dígitos** |
| Fieldmap | Latencia CPU | < 300 ms por nota |

El informe se publica en #63 y se enlaza desde la model card.
