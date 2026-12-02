# Guía de contribución — mednexo-ml

Este repositorio sigue **las mismas reglas de trabajo** que
[`Proyecto-Clinico`](https://github.com/Gardic-Coder/Proyecto-Clinico), adaptadas
a un proyecto Python de ML. Si algo no está aquí, se pregunta en el issue o en el
PR; si es una regla nueva, se añade a este documento en ese mismo PR.

- Repositorio de producto: <https://github.com/Gardic-Coder/Proyecto-Clinico>
- Tablero del MVP: <https://github.com/users/Gardic-Coder/projects/1>
- Backlog y olas: issue [#44](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/44)

## Índice

1. [Alcance y carriles](#1-alcance-y-carriles)
2. [Entorno](#2-entorno)
3. [Flujo de ramas](#3-flujo-de-ramas)
4. [Commits](#4-commits)
5. [Pull requests](#5-pull-requests)
6. [Review](#6-review)
7. [Issues y tablero](#7-issues-y-tablero)
8. [Datos, artefactos y secretos](#8-datos-artefactos-y-secretos)
9. [Releases y versionado](#9-releases-y-versionado)
10. [Privacidad (no negociable)](#10-privacidad-no-negociable)

---

## 1. Alcance y carriles

Este repo contiene **código de ML**: corpus sintético, shards, entrenamiento,
evaluación, exportación y notebooks. **No** contiene la app, la API ni el
catálogo servido en producción.

Cada issue y cada PR lleva **exactamente un** label de carril:

| Label | Alcance |
|---|---|
| `lane/data` | Corpus sintético, datasets públicos, shards, manifiestos |
| `lane/fieldmap` | Extracción de campos clínicos y corrector determinista |
| `lane/ocr` | Detección/reconocimiento de texto |
| `lane/asr` | Reconocimiento de voz y hotwords clínicas |
| `lane/infra` | CI, empaquetado, utilidades, HF Hub |
| `lane/docs` | Documentación, ADR, model cards |
| `lane/eval` | Métricas, benchmarks, informes de gate |

El carril decide quién revisa, no quién puede tocar el código. Cualquiera puede
proponer cambios en cualquier carpeta, pero el review lo firma alguien del carril.

> Los issues #59–#64 viven en `Proyecto-Clinico` para que el avance sea visible
> en el tablero del MVP. En este repo se referencian, no se duplican.

---

## 2. Entorno

Requisitos:

- Python 3.11 o 3.12.
- `make`.
- Git.
- GPU **no** necesaria para tests ni smoke; sí para entrenamiento real.
- Token de HF solo si vas a subir/bajar artefactos.

```bash
make install       # entorno + dependencias de desarrollo (sin GPU)
make check         # lint + tests + smoke
```

Convenciones:

- Entorno virtual en `.venv/` (ignorado por git).
- Nunca se instala `[train]` en CI.
- Los tests no usan red: HF se mockea.
- El smoke genera datos en `/tmp`, no en el repo.

---

## 3. Flujo de ramas

Rama por defecto: **`develop`**. `main` no se usa para desarrollo.

| Tipo | Patrón | Ejemplo |
|---|---|---|
| Feature | `feat/<issue>-<slug>` | `feat/60-fieldmap-token-classifier` |
| Fix | `fix/<issue>-<slug>` | `fix/61-ocr-shard-resume` |
| Docs | `docs/<slug>` | `docs/colab-free-limits` |
| Chore/infra | `chore/<slug>` | `chore/ci-cache-pip` |
| Spike | `spike/<slug>` | `spike/62-whisper-hotwords` |

Reglas:

1. Una rama = un issue (o un PR pequeño y coherente).
2. Se parte siempre de `develop` actualizado.
3. No se hace push directo a `develop`; todo entra por PR.
4. Se borra la rama al mergear.
5. No se reescribe historia ya publicada.

---

## 4. Commits

Formato: **Conventional Commits**, en imperativo y con scope.

```text
<tipo>(<scope>): <resumen>

[cuerpo opcional]

[footer: Closes #59]
```

Tipos: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `perf`, `build`, `ci`.

Scopes habituales: `corpus`, `shards`, `hub`, `provenance`, `fieldmap`, `ocr`,
`asr`, `eval`, `export`, `catalog`, `ci`, `docs`.

Ejemplos:

```text
feat(shards): manifiesto JSONL con reanudación por estado
fix(hub): verificar sha256 tras descargar un shard
docs(colab): límites de Colab free y checkpoints cada 15 min
```

Reglas:

- Un commit = un cambio lógico.
- No se commitean artefactos, datos ni `.env`.
- El mensaje explica **qué** y **por qué**, no solo el archivo tocado.

---

## 5. Pull requests

Antes de abrir el PR:

```bash
make check
```

El PR debe incluir:

- Título con el mismo formato que el commit principal.
- Qué cambia y por qué.
- `Closes #<issue>` (issue del repo de producto).
- Label de carril.
- Cómo se probó (comandos exactos).
- Checklist de privacidad y artefactos.

Plantilla: [`.github/pull_request_template.md`](.github/pull_request_template.md).

Checklist mínimo:

- [ ] `make check` pasa.
- [ ] No hay PHI real ni datos de pacientes.
- [ ] No hay pesos, datasets ni binarios en el diff.
- [ ] No hay secretos ni tokens.
- [ ] Si toca el contrato del catálogo, se actualiza `docs/catalog-contract.md`.
- [ ] Si cambia el comportamiento, se actualiza README/docs.
- [ ] Si produce un modelo, se registra `run.json` y se enlaza el informe.

---

## 6. Review

- El review lo hace alguien del carril correspondiente.
- Se revisa corrección, tests, reproducibilidad y coste en Colab.
- Cambios que afectan al contrato del catálogo requieren review de `lane/infra`
  y de `lane/lead` en el repo de producto.
- Un PR no se mergea con CI rojo.
- No se aprueba un PR que suba artefactos o datos al repo.

---

## 7. Issues y tablero

- El backlog vive en `Proyecto-Clinico` (#59–#64).
- El tablero es <https://github.com/users/Gardic-Coder/projects/1>.
- Este repo puede tener issues propios solo para tareas internas de
  infraestructura; si afectan al producto, se abre en el repo principal.
- Cada PR enlaza su issue. Cada issue de tarea enlaza su PR y su `run.json`.

---

## 8. Datos, artefactos y secretos

### Nunca se commitea

- Datos de pacientes, reales o presuntamente anonimizados.
- `data/`, `datasets/`, `runs/`, `models/`, `artifacts/`.
- `.onnx`, `.pt`, `.safetensors`, `.bin`, `.ckpt`, `.pkl`, `.npz`.
- Audio e imágenes (`.wav`, `.mp3`, `.png`, `.jpg`, `.pdf`).
- `.env` o tokens.

El CI falla si detecta extensiones de artefacto en el diff.

### Hugging Face

- Todos los repos de artefactos son **privados**.
- Token de escritura solo en Colab Secrets o en el `.env` local.
- El servidor usa un token distinto, de **solo lectura**.
- Cada subida deja `SHA256SUMS` y actualiza el manifiesto.
- Los artefactos se referencian por **commit**, no por `main`.

Ver [`docs/hf-layout.md`](docs/hf-layout.md).

---

## 9. Releases y versionado

- Tags de GitHub: `<tarea>-v<major>.<minor>.<patch>`, por ejemplo
  `fieldmap-v0.1.0`, `ocr-v0.1.0`, `asr-v0.1.0`.
- El tag apunta al commit de código que produjo el artefacto.
- La revisión de HF es el commit del repo de artefactos.
- Un tag publicado **no se reescribe**; se publica una versión nueva.
- `status: stable` solo se pone tras el informe del gate (#63).

---

## 10. Privacidad (no negociable)

- El servidor no almacena PII.
- El corpus de entrenamiento es sintético o público con licencia compatible.
- Nunca audio real de pacientes; para el pipeline se usa TTS/audio sintético.
- La telemetría es PII-free (ADR 0007 del repo de producto).
- Si una muestra se imprime en un notebook, es sintética y así se etiqueta.
- Ante la duda: no subir. Preguntar en el issue.
