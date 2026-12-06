# Colab Free (GPU T4) — Fase 4: Vectorización Dual

> **Copia de integración:** este documento se replica en
> `Proyecto-Clinico/docs/rag/pipeline-colab.md`. Si cambias el procedimiento,
> actualiza ambas copias.

La Fase 4 del pipeline RAG corre en una sesión gratuita de **Google Colab con GPU T4**
para vectorizar los chunks curados (Fase 3) y el catálogo `CIE-10` (Fase 0) en paralelo.

## 1. Modelos y salidas

| Destino | Modelo de embeddings | Artefacto de salida |
|---|---|---|
| **Servidor (VPS `pgvector`)** | `BAAI/bge-m3` | Dump/parquet de vectores + metadatos |
| **Móvil Offline (DLC Flutter)** | `intfloat/multilingual-e5-small` | `rag_ligero.db` (SQLite + tabla `CIE-10`, ≤ 150 MB comprimido) |

Ambos artefactos comparten exactamente los mismos `chunk_id` y se acompañan de un
manifiesto con hashes SHA-256, versiones de modelos y dimensiones.

## 2. Reglas de sesión

1. **Sin secretos en el notebook**: `HF_TOKEN` se lee desde **Colab Secrets**.
2. **La lógica vive en `src/mednexo_ml/`**: el notebook clona el repo, instala `.[colab]` y llama al CLI.
3. **Nada queda solo en `/content`**: los artefactos generados y su `run.json` se suben a HF privado o Google Drive antes de cerrar la sesión.
4. **Sin datos reales de pacientes**: solo literatura médica curada y catálogo `CIE-10`.
5. **Presupuesto de sesión**: ~20–30 minutos en T4 gratis (muy por debajo del límite de corte).
