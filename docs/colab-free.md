# Colab free: límites y disciplina de reanudación

El entrenamiento corre en **Google Colab free**. No se usa Colab Pro. El diseño
asume sesiones cortas, cortes y pérdida de `/content`.

## 1. Reglas

1. **Un shard por sesión.** Nada de entrenar el dataset completo de una vez.
2. **Checkpoint cada 15 minutos** o cada N pasos, lo que ocurra primero.
3. **Nada de estado solo en `/content`.** Todo lo importante se sube a HF.
4. **Reanudar por manifiesto**, no por memoria de la sesión.
5. **Sin secretos en el notebook.** `HF_TOKEN` se lee de Colab Secrets.
6. **Sin datos reales.** Solo corpus sintético o público con licencia.

## 2. Ciclo de una sesión

```text
1. Abrir notebook de la tarea
2. Clonar mednexo-ml (público, sin token)
3. pip install -e .
4. Leer HF_TOKEN de Secrets
5. Descargar manifest.jsonl de Gardic/mednexo-data
6. pending(manifest) → elegir el primer shard pendiente
7. Entrenar / procesar ese shard (< 3 h)
8. Subir checkpoint + actualizar manifiesto (atómico)
9. Imprimir resumen y terminar
```

Si la sesión se corta en el paso 7, el shard sigue `pending` o `running` y se
reprocesa. Si se corta en el 8, la escritura atómica evita un manifiesto a medias.

## 3. Presupuesto de tiempo

| Fase | Objetivo | Límite práctico |
|---|---|---|
| Instalación | deps + clon | < 10 min |
| Datos | descargar shard | < 5 min |
| Entrenamiento | 1 shard | < 2 h 30 min |
| Subida | checkpoint + manifiesto | < 15 min |
| Margen | cortes de Colab | 15 min |

Si el shard tarda más, se parte en shards más pequeños (`shard_size` en el YAML).

## 4. Checkpoints

- Formato: `checkpoint-<step>.pt` + `optimizer.pt` + `trainer_state.json`.
- Se suben a `Gardic/mednexo-runs` o al repo del modelo, según tamaño.
- El nombre incluye el `git_sha` y el `config_hash` para trazabilidad.
- Un checkpoint sin `run.json` no se considera válido.

## 5. Qué hacer si Colab se corta

1. Abrir de nuevo el notebook.
2. Ejecutar la celda de estado: `mednexo-ml shard status`.
3. Si el shard está `running` pero no hay checkpoint reciente, se marca `pending`.
4. Relanzar; el manifiesto salta los `done`.
5. No borrar shards `failed` sin registrar el motivo en el issue.

## 6. GPU y cuota

- Colab free asigna GPU de forma variable; el código no asume un modelo concreto.
- Si no hay GPU, el notebook debe fallar con un mensaje claro, no entrenar en CPU.
- No se usan túneles, ni descargas masivas, ni se evaden los límites de Colab.
- El CI del repo corre en CPU y no depende de Colab.

## 7. Smoke de HF

`notebooks/00_hf_smoke.ipynb` valida en 2 minutos:

- el token de Secrets,
- la creación/verificación de un repo privado,
- la subida de un JSON,
- la descarga y verificación de sha256.

Si ese notebook falla, no se lanza ningún entrenamiento.
