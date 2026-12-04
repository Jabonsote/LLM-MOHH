# Validación local y estado de ingeniería

Fecha de ejecución: 2026-12-03. Entorno reproducible: Python 3.12.2,
`uv.lock`, instalación mediante `uv sync --dev`.

## Evidencia ejecutada

| Comprobación | Resultado |
|---|---|
| Instalación bloqueada (`uv sync --dev`) | PASS |
| Suite reproducible (`uv run pytest -q`) | PASS: 70 tests |
| Ruff (`uv run ruff check src tests`) | PASS |
| Mypy (`uv run mypy`) | PASS |
| Smoke CX | PASS; 3 generaciones, 12 evaluaciones |
| Integración PMX | PASS; 5 generaciones, manifiesto verificado |
| Repetición con la misma configuración/semilla | PASS; payload científico idéntico |
| Entry point desde `/tmp` | PASS |
| Configuración inválida | PASS; rechazada con código 2 |
| `mohh verify` sobre manifiestos | PASS |
| Cobertura (`pytest-cov`, ramas) | PASS: 91% líneas, 81% ramas |

Los artefactos de ejecución están bajo `.artifacts/validation/` y no son
resultados de investigación. `configs/validation/` contiene las dos
configuraciones reducidas; sus campos representan el prototipo actual, no el
protocolo completo del plan.

La primera ejecución con el intérprete global falló al importar `rfc8785`.
Esto queda registrado como fallo de instalación contaminada/incompleta; la
instalación limpia bloqueada no reproduce el problema.

## Alcance implementado

El código actual implementa configuración de un demo sintético, identidad RFC
8785, mQAP pequeño, CX/PMX, utilidades de frentes, manifiestos verificables,
dataset manifests, almacenamiento de creación exclusiva y un adaptador CLI.
No implementa todavía GE, parser BNF, ranking original de Morales, LLaMEA,
sandbox, cooperativo, NSGA-II, SMS-EMOA, evaluación final, checkpoints,
paralelismo o SLURM. Esas capacidades no se presentan como validadas.

## Estado de incrementos y entregas

Los incrementos 00--10 tienen evidencia parcial únicamente para el prototipo
clásico; no se declaran cerrados porque sus contratos científicos completos
requieren los componentes y oráculos del plan. Los incrementos 11--25 son
`NOT_IMPLEMENTED` en este checkout. Las siete entregas verticales son
`NOT_IMPLEMENTED` como entregas completas; la primera tiene una demostración
parcial (demo sintético MOEA/D) y no equivale a la entrega clásica del plan.

## Limitaciones técnicas observadas

- La CLI disponible es `identify`, `demo`, `verify`, `validate`, `run`,
  `dataset-manifest` y `dataset-verify`; `plan`, `status`, `resume`,
  `compare`, `report` y `replay` no existen.
- El arnés de caracterización añade regresiones para procedencia, rutas
  externas, contaminación por `PYTHONPATH` y protección de fixtures; todavía
  no constituye una comparación contra Morales porque no se ha ejecutado un
  checkout autorizado de esa referencia.
- No hay aislamiento real para código generado; por diseño no se ejecutaron
  operadores no confiables.
- No se realizaron llamadas LLM, SLURM, benchmarks de escala ni pruebas de
  estrés.

## Métricas estructurales actuales

Los módulos de producción tienen entre 1 y 183 líneas físicas; `demo.py` (183)
y `cli.py` (117) superan el objetivo interno de 100 líneas. Ruff, mypy y los
tests de ciclos de imports pasan. No se afirma comparación directa con cluster
porque no se ejecutó la misma herramienta, versión y alcance sobre esa
referencia.
La cobertura total actual es 91% de líneas y 81% de ramas. El núcleo
matemático (`classical`, `fronts`, `identity`, `configuration`, `storage`)
supera el objetivo de líneas del plan, aunque los adaptadores CLI/datasets
quedan por debajo y requieren casos adicionales antes de declarar un gate de
calidad completo.
