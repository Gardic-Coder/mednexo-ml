<!--
Título del PR: <tipo>(<scope>): <resumen en imperativo>
Ejemplos: feat(shards): manifiesto con reanudación · fix(hub): verificar sha256 al descargar
Guía completa: CONTRIBUTING.md
-->

## Qué cambia

<!-- 1–3 frases. Qué hace este PR, no cómo lo hace. -->

## Por qué

<!-- El problema que resuelve. Contexto que el reviewer no tiene. -->

Closes #

## Carril

<!-- Escribe el label real (lane/*); esta lista es para el reviewer. -->

- [ ] `lane/data` · corpus, datasets, shards
- [ ] `lane/fieldmap` · extracción de campos y corrector
- [ ] `lane/ocr` · detección/reconocimiento de texto
- [ ] `lane/asr` · voz y hotwords
- [ ] `lane/infra` · CI, empaquetado, HF Hub
- [ ] `lane/eval` · métricas, benchmarks, informes
- [ ] `lane/docs` · documentación, ADR, model cards

## Tipo de cambio

- [ ] Nueva funcionalidad (`feat`)
- [ ] Corrección (`fix`)
- [ ] Refactor (`refactor`)
- [ ] Infra / CI (`chore`, `ci`, `build`)
- [ ] Tests (`test`)
- [ ] Documentación (`docs`)
- [ ] Spike / decisión (`spike`)

## Cómo probar

<!-- Comandos exactos. Si hay pasos manuales, dilos. -->

```bash
make check
```

## Checklist

- [ ] `make check` pasa en local.
- [ ] No hay PHI real ni datos de pacientes.
- [ ] No hay pesos, datasets ni binarios en el diff.
- [ ] No hay tokens ni `.env`.
- [ ] Si toca el contrato del catálogo, actualicé `docs/catalog-contract.md`.
- [ ] Si cambia comportamiento, actualicé README/docs.
- [ ] Si produce un modelo, enlacé `run.json` y el informe de gate.
- [ ] El PR enlaza su issue de `Proyecto-Clinico`.
