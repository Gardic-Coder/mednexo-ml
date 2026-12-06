<!--
Título del PR: <tipo>(<scope>): <resumen en imperativo>
Ejemplos: feat(rag): registro de fuentes y licencias (#220)
Guía completa: CONTRIBUTING.md
-->

## Qué cambia

<!-- 1–3 frases. Qué hace este PR, no cómo lo hace. -->

## Por qué

<!-- El problema que resuelve. Contexto que el reviewer no tiene. -->

Relacionado con / Closes Gardic-Coder/Proyecto-Clinico#

## Fase del pipeline RAG

- [ ] Limpieza / Infra / CI
- [ ] Fase 0 — Registro de fuentes y licencias (`#220`)
- [ ] Fases 0–2 — Validación, extracción Markdown y chunking (`#221`)
- [ ] Fase 3 — Curación Batch OpenRouter (`#222`)
- [ ] Fase 4 — Vectorización dual Colab T4 (`#223`)
- [ ] Fases 4–5 — Empaquetado, firma y publicación (`#224`)
- [ ] Gate — Evaluación de recuperación y seguridad (`#225`)

## Cómo probar

```bash
make check
```

## Checklist

- [ ] `make check` pasa en local.
- [ ] No hay PHI real ni datos de pacientes.
- [ ] No hay PDFs (`MaterialRAG/PDF/`), bases vectoriales, pesos ni binarios en el diff.
- [ ] No hay tokens ni `.env`.
- [ ] Si cambia comportamiento, actualicé `README.md` / `docs/`.
- [ ] El PR enlaza su issue de `Proyecto-Clinico`.
