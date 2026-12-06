# MedNexo ML — Pipeline de Construcción de RAG Clínico

Flujo de trabajo reproducible para construir, curar, vectorizar, empaquetar y evaluar los dos artefactos **RAG clínicos** de **MedNexo**:

- **RAG de servidor (pesado)**: embeddings `BAAI/bge-m3` listos para importar en PostgreSQL + `pgvector` (usado por PWA y app nativa en modo Plus).
- **RAG ligero offline (DLC móvil)**: embeddings `intfloat/multilingual-e5-small` + tabla `CIE-10` empaquetados en SQLite (`rag_ligero.db`, ≤ 150 MB comprimido) para Android/iOS nativo.

Este repositorio contiene **solo el flujo de trabajo para construir los RAGs**. No contiene la API Go, ni la app Flutter, ni el despliegue del VPS, ni datos de pacientes (PHI), ni los PDFs fuente pesados.

- Repositorio de producto y backlog: [Gardic-Coder/Proyecto-Clinico](https://github.com/Gardic-Coder/Proyecto-Clinico)
- Épica del pipeline RAG: [#195 — Épica 4: Pipeline de construcción de RAG clínico](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/195)
- Contrato arquitectónico: [#200 — ADR 0017: RAG clínico, licencias y DLC](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/200)

> **Integración en producto:** la documentación de integración y los fixtures
> (anclas, golden sets, `sources.yaml`) se copian en `Proyecto-Clinico`
> ([`docs/rag/`](https://github.com/Gardic-Coder/Proyecto-Clinico/tree/develop/docs/rag)
> y [`configs/rag/`](https://github.com/Gardic-Coder/Proyecto-Clinico/tree/develop/configs/rag)).
> Este repo sigue siendo el dueño del pipeline, de `rag_artifacts/` y de la
> publicación en Hugging Face.

---

## 1. Arquitectura del pipeline (Fases 0 a 5)

| Fase | Qué procesa | Dónde corre | Issue (`Proyecto-Clinico`) |
| :--- | :--- | :--- | :--- |
| **0. Validación, licencias y reparación** | PDFs digitales (`MaterialRAG/PDF/`) + `MaterialRAG/cie-10.csv` | PC local (`qpdf`, Python) | [#220](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/220), [#221](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/221) |
| **1. Extracción a Markdown** | PDFs digitales (~4,500–5,000 págs.) | PC local (`PyMuPDF4LLM`) | [#221](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/221) |
| **2. Limpieza, poda y chunking** | Markdown de Fase 1 (~400–500 tokens, `movil+servidor` vs `solo_servidor`) | PC local (Python) | [#221](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/221) |
| **3. Curación y metadatos JSON** | ~6,000–7,500 chunks de PDFs (CIE-10 se salta esta fase) | OpenRouter (Batch) | [#222](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/222) |
| **4. Vectorización dual y empaquetado** | Chunks curados + `cie-10.csv` → `bge-m3` + `e5-small` + `rag_ligero.db` | Colab gratis (GPU T4) | [#223](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/223), [#224](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/224) |
| **5. Publicación y evaluación (Gate)** | Firma, `sha256`, manifiesto, subida de artefactos y evaluación `Recall@5`/MRR | Local / HF privado / Storage | [#224](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/224), [#225](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/225) |

---

## 2. Mapa del repositorio

```text
mednexo-ml/
├── MaterialRAG/
│   ├── cie-10.csv             # Catálogo CIE-10 UTF-8 (versionado, ~1.5 MB)
│   └── PDF/                   # PDFs locales (IGNORADO en .gitignore)
├── configs/
│   └── rag.yaml               # Configuración base del pipeline RAG
├── docs/
│   ├── adr/0001-repositorio-separado.md
│   ├── colab-free.md          # Guía de sesión Colab T4 para Fase 4
│   └── mobile-offline-capabilities.md  # Contrato e integración de las 8 capacidades offline (e5-small)
├── notebooks/                 # Orquestación fina para Colab T4 (Fase 4)
├── scripts/
│   └── check_no_artifacts.py  # Guardrail de higiene en CI
├── src/mednexo_ml/
│   ├── cli.py                 # Interfaz CLI `mednexo-ml`
│   ├── config.py              # Carga de YAML y config_hash determinista
│   ├── hashing.py             # SHA-256 en streaming
│   ├── hub/                   # Cliente Hugging Face privado (publicación)
│   ├── provenance/            # run.json trazable (git SHA, config, métricas)
│   └── rag/                   # Módulos del pipeline RAG (#220–#225)
├── tests/                     # Suite rápida en CPU, sin red ni PDFs pesados
└── .github/workflows/ci.yml   # CI: lint + test + smoke + hygiene
```

---

## 3. Reglas duras

1. **Nunca** se commitean PDFs (`MaterialRAG/PDF/` está en `.gitignore` y bloqueado en CI).
2. **Nunca** se commitean bases vectoriales (`.db`, `.sqlite`, `.parquet`) ni pesos (`.onnx`, `.pt`, `.safetensors`).
3. **Nunca** entra PHI ni datos reales de pacientes en el corpus o en las pruebas.
4. **Nunca** se commitean tokens (`.env`, `OPENROUTER_API_KEY`, `HF_TOKEN`).
5. **La lógica vive en `src/mednexo_ml/`**: los notebooks de Colab solo invocan el paquete/CLI.

---

## 4. Puesta en marcha

Requisitos: Python 3.11 o 3.12, `make` y Git.

```bash
git clone https://github.com/Gardic-Coder/mednexo-ml.git
cd mednexo-ml
make install        # entorno virtual + dependencias de desarrollo (sin GPU)
make check          # lint + tests + smoke + hygiene (igual que el CI)
```

Dependencias opcionales por entorno:

```bash
make install-local  # Fases 0–3 en PC local (PyMuPDF4LLM, httpx)
make install-colab  # Fase 4 en Google Colab GPU T4 (sentence-transformers, torch)
```

---

## 5. Contribución y Licencia

Ver [`CONTRIBUTING.md`](CONTRIBUTING.md) para convenciones de ramas, commits y PRs.

Licencia: Apache-2.0 ([`LICENSE`](LICENSE)).
