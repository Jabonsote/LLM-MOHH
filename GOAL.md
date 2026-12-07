# Goal

## Objetivo
Completar LLM-MOHH incrementalmente para ejecutar GE y LLaMEA y evaluar sus operadores bajo el marco original de Morales, manteniendo código pequeño, verificable y mantenible.

## Criterios de éxito
- [ ] Roadmap 26/26 aceptado con evidencia científica, de seguridad y de ingeniería por incremento.
- [ ] GE y LLaMEA ejecutables con artefactos trazables y recuperación verificada.
- [ ] Evaluación de operadores generados reproducible en los cuatro marcos de Morales, con comparación diferencial autorizada.
- [ ] Cada incremento probado, documentado y guardado en un commit Gitmoji aislado; no hacer push sin autorización.

## Plan
1. Resolver los bloqueos anotados en `plan/22-checkpoint-continuidad.md` y `plan/23-auditoria-llamea-y-marco-comun.md`, siguiendo dependencias y sin declarar equivalencia sin oráculo.
2. Implementar un incremento acotado por vez; añadir pruebas y documentación directamente relacionadas.
3. Ejecutar regresión enfocada y gates de formato, lint, tipos y diff antes del commit independiente.

## Progreso
- 2026-12-06 · recuperación del screening de priors · commit `2290e03` · 102 pruebas enfocadas, Ruff/formato, Mypy y `git diff --check` aprobados.
- 2026-12-06 · estrategias `create/refine` · implementadas y verificadas con pruebas enfocadas; selección reproducible 50/50, prompts diferenciados, trazabilidad en resultados/checkpoints y validación de reanudación.

## Bloqueos / Decisiones
- El refinamiento periódico de priors (`prior_every`) queda para otro incremento; la selección de priors inicial ya se maneja por screening conjunto.
- La fidelidad histórica de población inicial sigue sin demostrarse por falta de procedencia verificable del corpus candidato.
- Roadmap formal permanece en 0/26 hasta satisfacer los criterios oficiales de aceptación.
