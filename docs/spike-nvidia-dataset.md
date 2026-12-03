# Spike: Nemotron-PII y NeMo Data Designer para el dataset sintético

- **Issue:** [#69](https://github.com/Gardic-Coder/Proyecto-Clinico/issues/69)
- **Fecha:** 2026-12-02
- **Alcance:** decidir si estos recursos entran en el pipeline de #67.
- **Regla del flujo:** esto produce datasets y modelos. No toca app, API ni
  distribución.

## Decisión

| Pregunta | Decisión |
|---|---|
| ¿Nemotron-PII como dataset de entrenamiento? | **No.** Solo como referencia de tipos de documento y formato de spans. |
| ¿NeMo Data Designer como dependencia del pipeline? | **No.** Opcional para un experimento puntual, nunca en CI ni en `pyproject.toml`. |
| ¿Pipeline propio determinista? | **Sí.** Es el camino de #67. |
| ¿Texto clínico español real? | **Solo referencia de estilo y léxico**, con licencia registrada. |

El patrón que sí se adopta es el que ya usa la comunidad y que NVIDIA aplica en
Nemotron-PII: **generar valores, renderizar, calcular offsets y rechazar** todo
documento cuyas etiquetas no se puedan verificar. La diferencia es que nuestro
renderizador es determinista, así que los spans no se "estiman": se proyectan.

---

## 1. Nemotron-PII

### Qué es

| Dato | Valor |
|---|---|
| Registros | 100.000 (50.000 train / 50.000 test) |
| Tamaño | ~614,6 MB |
| Idioma | `en` únicamente |
| Licencia | CC-BY-4.0, uso comercial permitido con atribución |
| Etiquetas | 55+ categorías PII/PHI con spans |
| Formato | Parquet; columnas `text`, `spans`, `text_tagged`, `domain`, `document_type` |
| Origen | Sintético, generado con NeMo Data Designer y personas del censo de EE. UU. |

### Lo que sirve

- Catálogo de tipos de documento: incluye `Outpatient Visit Notes`,
  `blood donor registration form` y otros formularios clínicos.
- Formato de anotación: `{start, end, text, label}` y una versión con etiquetas
  inline (`text_tagged`).
- Confirma que el enfoque "documento + spans verificables" es production-grade.

### Lo que no sirve

- **Idioma:** todo en inglés. El producto es español latinoamericano.
- **Volumen clínico:** filtrando `domain == "Healthcare"` quedan **3.630 de
  100.000** registros en train (3,63 %). El resto es finanzas, logística,
  identidad, etc.
- **Etiquetas:** son PII/PHI (`first_name`, `medical_record_number`,
  `blood_type`), no campos de plantilla clínica (motivo de consulta, dosis,
  evolución, plan).
- **Realismo:** los textos son cortos y plantillados:

  > "Patient presents today with a chief complaint of fatigue and mild shortness
  > of breath. Patient's medical record number is 0009271658. […]"

- **Formato de `spans`:** es un `string` con la representación Python de una
  lista de dicts, no JSON. Parsearlo requiere `ast.literal_eval` y no es un
  contrato estable.

**Conclusión:** es una buena referencia de formato y de catálogo de documentos,
pero no aporta datos de entrenamiento para nuestro caso.

---

## 2. NeMo Data Designer

### Qué es

| Dato | Valor |
|---|---|
| Repo | [`NVIDIA-NeMo/DataDesigner`](https://github.com/NVIDIA-NeMo/DataDesigner) |
| Licencia | Apache-2.0 |
| Paquete | `pip install data-designer` (PyPI 1.1.0) |
| Python | 3.11–3.14 |
| Modelo de ejecución | Framework declarativo; **llama a endpoints de modelos** |

Capacidades: columnas declarativas, samplers estadísticos, columnas de texto,
código, estructurados, imágenes y embeddings, validadores, preview/revisión,
reanudación y plugins. El propio paper lo describe como un framework que
"resuelve dependencias y agenda llamadas a endpoints de modelo provistos por el
usuario".

### Requisito real: un proveedor de LLM

`ModelConfig` exige `provider` y `model`. Los proveedores por defecto son
NVIDIA Build, OpenAI y OpenRouter, o un endpoint propio (por ejemplo vLLM).

Esto tiene dos consecuencias:

1. **No es un generador local.** El framework corre en CPU, pero la generación
   ocurre en un endpoint externo.
2. **NVIDIA Build no sirve para el dataset final.** Su propia documentación dice
   que es "for evaluation and testing purposes only" y que no se use en
   producción. Serviría, como mucho, para una prueba pequeña.

Además, la telemetría está activada por defecto y se desactiva con
`NEMO_TELEMETRY_ENABLED=false`.

### Colab free

| Aspecto | Resultado |
|---|---|
| Instalación del paquete | Sí, es Python puro y cabe en disco |
| Ejecución del framework | Sí, en CPU |
| Generación de datos | Depende de un endpoint externo (cuota y coste) |
| Uso como generador "gratis" | No |

Colab free sirve para probar el framework, no para producir 20.000 documentos
sin coste.

### Verificación local (2026-12-02)

En un venv de Python 3.12, CPU, sin GPU ni claves:

```text
pip install data-designer        → 1.1.0
import data_designer             → OK
DataDesigner()                   → OK, con aviso de API keys ausentes
                                   y la tabla nvidia / openai / openrouter
```

Conclusión: instalar e inicializar no requiere GPU ni clave; **generar sí
requiere un proveedor**.

### Lo que no aporta

No hay un primitivo documentado de **proyección de spans** sobre el texto
generado. Nemotron-PII tiene spans porque su receta interna los calcula, pero esa
lógica no se publica como funcionalidad reutilizable. Aunque usáramos Data
Designer, seguiríamos necesitando nuestro renderizador y nuestro validador de
offsets.

**Conclusión:** no entra como dependencia. Si en el futuro hace falta diversidad
de valores generada por LLM, se usa en un notebook aparte y sus salidas pasan por
el mismo validador que las del generador determinista.

---

## 3. Alternativas en español

Búsqueda en Hugging Face (2026-12-02). No existe un dataset sintético clínico en
español con el esquema que necesitamos.

| Dataset | Idioma | Contenido | Licencia | Uso propuesto |
|---|---|---|---|---|
| [`IEETA/SPACCC-documents`](https://huggingface.co/datasets/IEETA/SPACCC-documents) | es | 1.000 casos clínicos publicados | CC-BY-4.0 | Referencia de estilo y léxico |
| [`IEETA/SPACCC-Spanish-NER`](https://huggingface.co/datasets/IEETA/SPACCC-Spanish-NER) | es | 16.504 frases y 45.163 menciones normalizadas a SNOMED CT | CC-BY-4.0 | Listas de términos y validación de vocabulario |
| [`bigbio/meddocan`](https://huggingface.co/datasets/bigbio/meddocan) | es | 1.000 casos con spans PHI (22 tipos) | CC-BY-4.0 en HF | Evaluación de PII; revisar términos originales |
| [`masterofaudio2077/spanish-medical-phi-ner`](https://huggingface.co/datasets/masterofaudio2077/spanish-medical-phi-ner) | es | Texto clínico real con spans plateados | CC-BY-SA-4.0 | **No entrenar.** Posible eval tras revisión legal |
| [`masterofaudio2077/medical-pii-multilingual`](https://huggingface.co/datasets/masterofaudio2077/medical-pii-multilingual) | es/en/nl/fr/de | 10k–100k documentos sintéticos con spans | Apache-2.0 | Referencia de patrón y negativos difíciles |

Notas:

- **SPACCC** son casos clínicos ya publicados, no historias de pacientes. Es la
  fuente más limpia para aprender estilo y terminología en español.
- **MEDDOCAN** deriva de SPACCC y añade PHI. La ficha de HF declara CC-BY-4.0,
  pero conviene verificar los términos del corpus original antes de usarlo.
- **`spanish-medical-phi-ner`** hereda *share-alike* y parte de CARMEN-I, que en
  PhysioNet requiere acceso acreditado. No se usa para entrenar.
- **`medical-pii-multilingual`** es el caso más parecido al nuestro: código
  dibuja los datos, un LLM redacta y etiqueta, y el código valida offsets,
  checksums, idioma y duplicados, rechazando lo que no cumple. Confirma que el
  patrón funciona y que el LLM solo debe aportar texto, no la verdad.

---

## 4. Qué cambia en #67

Se mantiene el diseño y se añaden cuatro piezas concretas:

1. **Proveedor de valores desacoplado.**
   - `DeterministicValueProvider` (por defecto): Faker + reglas clínicas.
   - `LLMValueProvider` (opcional): solo propone valores; nunca etiqueta.
2. **Gate de rechazo.** Un documento se descarta si:
   - `text[start:end] != value`,
   - hay spans solapados,
   - un identificador falla su checksum,
   - el idioma no es español,
   - el documento repite otro o filtra el prompt.
3. **Registro de licencias.** Cada fuente externa (SPACCC, MEDDOCAN, etc.) queda
   en el manifiesto con licencia, URL y si se usó para estilo, léxico o eval.
4. **Catálogo de tipos de documento.** Se toma la lista de `document_type` de
   Nemotron-PII como checklist de cobertura, sin copiar su texto.

Y dos decisiones negativas:

- Nemotron-PII no entra en train, valid ni test.
- Data Designer no entra en `pyproject.toml`, ni en CI, ni en el smoke.

---

## 5. Riesgos

| Riesgo | Mitigación |
|---|---|
| Contaminación *share-alike* | No entrenar con `spanish-medical-phi-ner`; registrar licencia por fuente |
| Estilo demasiado regular | Ruido determinista + variantes de layout; el LLM no es la única fuente |
| Valores inventados inverosímiles | Validadores por tipo, checksums y coherencia clínica |
| Dependencia de un endpoint externo | El pipeline por defecto no usa red |
| Coste y cuota en Colab | Un shard por sesión; sin generación por API en el camino crítico |

---

## 6. Evidencia y reproducibilidad

Consultas usadas (2026-12-02):

```text
https://huggingface.co/api/datasets/nvidia/Nemotron-PII
https://datasets-server.huggingface.co/rows?dataset=nvidia/Nemotron-PII&config=default&split=train&offset=0&length=3
https://datasets-server.huggingface.co/filter?dataset=nvidia/Nemotron-PII&config=default&split=train&where="domain"='Healthcare'
https://huggingface.co/api/datasets?search=clinical%20spanish
https://huggingface.co/api/datasets?search=meddocan
https://huggingface.co/api/datasets?search=SPACCC
https://huggingface.co/api/repos/NVIDIA-NeMo/DataDesigner
https://pypi.org/pypi/data-designer/json
https://docs.nvidia.com/nemo/datadesigner/concepts/models/model-configs
```

Resultados clave:

- `num_rows_total` para `domain == "Healthcare"` en train: **3.630**.
- Licencia de Nemotron-PII: **cc-by-4.0**; idioma: **en**.
- `data-designer`: **Apache-2.0**, PyPI **1.1.0**, Python **≥3.11**, requiere
  proveedor de modelos.
- NVIDIA Build: solo evaluación, no producción.
