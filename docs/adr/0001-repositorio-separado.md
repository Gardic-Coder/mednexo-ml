# ADR 0001 — Repositorio separado para el flujo B

- **Estado:** aceptado
- **Fecha:** 2026-12-02
- **Issues:** #59, #60, #61, #62, #63, #64

## Contexto

El flujo A (producto: app Flutter + API Go) y el flujo B (modelos propios) tienen
ritmos, dependencias y ciclos de vida distintos. El flujo B necesita notebooks,
GPU, datasets y artefactos grandes; el flujo A necesita CI rápido y un árbol de
trabajo estable. Mantener ambos en el mismo repositorio y en la misma copia local
provoca colisiones de ramas, índices de git y contextos de agente.

## Decisión

Crear un repositorio hermano, `Gardic-Coder/mednexo-ml`, con:

- código ML, notebooks, configs, tests y CI;
- visibilidad pública **solo de código** (sin datos ni pesos);
- rama por defecto `develop`;
- issues de tarea en `Proyecto-Clinico` (#59–#64) para que el avance sea visible
  en el tablero del MVP.

Los artefactos viven en Hugging Face **privado** y se referencian por revisión.

## Consecuencias

### Positivas

- Aislamiento total de ramas y copias locales.
- CI de CPU rápido y sin secretos.
- Colab puede clonar el repo sin credenciales.
- El contrato con la app/API es explícito y versionado.

### Negativas

- Dos repositorios que mantener.
- Riesgo de divergencia del contrato: se mitiga con el esquema y el validador.
- El repo público no debe contener artefactos: se mitiga con `.gitignore` y CI.

## Alternativas descartadas

| Alternativa | Motivo |
|---|---|
| Submódulo en `Proyecto-Clinico` | Vuelve a meter el árbol ML dentro del principal y acopla los ciclos |
| `git worktree` | Aísla ramas, pero no contextos ni dependencias Python |
| Monorepo con carpeta `ml/` | Mezcla CI, dependencias y agentes; el flujo A se ralentiza |

## Referencias

- Contrato: [`docs/catalog-contract.md`](catalog-contract.md)
- HF: [`docs/hf-layout.md`](hf-layout.md)
- Colab: [`docs/colab-free.md`](colab-free.md)
