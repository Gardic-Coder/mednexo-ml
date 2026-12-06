# Guía de contribución — mednexo-ml

Este repositorio sigue **las mismas reglas de trabajo** que
[`Proyecto-Clinico`](https://github.com/Gardic-Coder/Proyecto-Clinico), adaptadas
al pipeline Python de construcción de los RAGs clínicos de MedNexo.

- Repositorio de producto y backlog: <https://github.com/Gardic-Coder/Proyecto-Clinico>
- Épica del pipeline RAG: [#195](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/195) (`#220`–`#225`)

---

## 1. Alcance

Este repo contiene **únicamente el flujo de trabajo para construir los RAGs**
(registro de fuentes/licencias, extracción, limpieza, chunking, curación Batch,
vectorización dual, empaquetado/firma y evaluación). **No** contiene la app Flutter,
la API Go ni la infraestructura del VPS.

---

## 2. Entorno

```bash
make install       # entorno virtual + dependencias de desarrollo (CPU)
make check         # lint + tests + smoke + hygiene
```

- Entorno virtual en `.venv/` (ignorado por git).
- Los tests corren en CPU y **no** requieren red ni los PDFs de `MaterialRAG/PDF/`.
- `MaterialRAG/PDF/` está ignorado en `.gitignore`; los PDFs solo viven en local.

---

## 3. Flujo de ramas y commits

Rama por defecto: **`develop`**.

| Tipo | Patrón | Ejemplo |
|---|---|---|
| Feature | `feat/<issue>-<slug>` | `feat/220-rag-sources-registry` |
| Fix | `fix/<issue>-<slug>` | `fix/221-pdf-table-extraction` |
| Refactor | `refactor/<slug>` | `refactor/rag-pipeline-cleanup` |
| Docs | `docs/<slug>` | `docs/colab-t4-vectorization` |
| Test | `test/<issue>-<slug>` | `test/225-rag-eval-golden` |

Formato de commits: **Conventional Commits** (`<tipo>(<scope>): <resumen>`).

Scopes habituales: `rag`, `sources`, `extract`, `chunk`, `curate`, `embed`, `pack`,
`eval`, `hub`, `provenance`, `ci`, `docs`.

---

## 4. Pull requests

Antes de abrir el PR ejecuta `make check`.

Checklist mínimo:
- [ ] `make check` pasa en local.
- [ ] No hay PDFs, bases vectoriales, pesos ni `.env` en el diff.
- [ ] No hay PHI ni datos de pacientes.
- [ ] El PR referencia la issue correspondiente de `Proyecto-Clinico` (`#220`–`#225`).

---

## 5. Datos, artefactos y secretos

**Nunca se commitean:**
- `MaterialRAG/PDF/` ni ningún `.pdf`.
- Salidas de trabajo (`work/`, `output/`, `rag_out/`).
- Bases vectoriales y empaquetados (`.db`, `.sqlite`, `.sqlite3`, `.parquet`, `.tar.gz`, `.zst`).
- Pesos (`.onnx`, `.pt`, `.pth`, `.safetensors`, `.bin`).
- Secretos (`.env`, `OPENROUTER_API_KEY`, `HF_TOKEN`).
