# Goal

## Objetivo
Completar LLM-MOHH incrementalmente para ejecutar GE y LLaMEA y evaluar sus operadores bajo el marco original de Morales, manteniendo código pequeño, verificable y mantenible.

## Criterios de éxito
- [ ] Roadmap 26/26 aceptado con evidencia científica, de seguridad y de ingeniería por incremento.
- [ ] GE y LLaMEA ejecutables con artefactos trazables y recuperación verificada.
- [ ] Evaluación de operadores generados reproducible en los cuatro marcos de Morales, con comparación diferencial autorizada.
- [x] Cada incremento probado, documentado y guardado en un commit Gitmoji aislado; no hacer push sin autorización.

## Plan
1. Mantener la suite y los gates verdes antes de cada incremento.
2. Reducir módulos grandes por responsabilidad real sin cambiar semántica.
3. Cerrar los bloqueos científicos de GE/LLaMEA y la evaluación final contra Morales.
4. Registrar cada ejecución con su comando, artefactos, límites y resultado.

## Progreso
- 2026-12-07 · barrido de refactor 23 commits · primeros 10: `historical_evaluator` 258→196, `initial_population_plan` 252→146, `final_validation` 243→62, `configured_final_evaluation` 236→99, `final_observation_validation` 223→55, `llamea/evaluation` 213→189 (sin duplicación de restore), `final_run_resume` 189→86, `evaluation/final` 188→126, `final_plan_validation` 186→54, `llamea/provider` 204→144 (`32d4478`…`af0f50a`). Segundo bloque 13: `final_run_execution` 178→135, `configuration_llamea_models` 179→132, `final_artifact_payloads` 174→49, `result_validation` 172→62, `characterization/probabilities` 174→59, `moea/contracts` 172→106, `sampling_validation` 165→49, `ranking/archive` 163→127 (readonly deduplicado), `ranking/original` 160→112, `persistence` 158→127, `sandbox` 166→134; más 2 commits de documentación y formato. Módulos >150 líneas: de 17 a 2 (`historical_evaluator` 196 y `llamea/evaluation` 189, clases stateful cohesivas). Cada commit: suite `1517 passed, 122 skipped`, ruff/mypy limpios.
- 2026-12-07 · verificación final integral · `MORALES_REFERENCE_ROOT=... uv run pytest -q` → `1620 passed, 19 skipped`; `ruff check src scripts tests`, `ruff format --check src scripts tests` y `mypy` limpios; GE smoke repetido tras todos los refactors → `verify OK` y artefacto `eff1ec31…61639` idéntico.
- 2026-12-07 · verificación GE real · `mohh search ge validate/run/verify configs/ge-smoke.json`; `verify OK`; artefacto `eff1ec31…61639` idéntico al registrado; fenotipo `["cx","pmx"]`.
- 2026-12-07 · diferenciales Morales habilitados · checkout fijado `e68afe1` disponible en `/tmp/opencode/mohh-reference`; `MORALES_REFERENCE_ROOT=... pytest` → variación GE y mapper `95 passed, 14 skipped`, final `5 passed`; suite completa con referencia `1620 passed, 19 skipped` (frente a `1517/122` sin ella). Evidencia fuerte de que operadores y mapper coinciden con Morales.
- 2026-12-07 · LLaMEA real bloqueado por sandbox · Ollama y Docker disponibles, pero `BubblewrapSandbox` con `--unshare-all` falla (`SandboxUnavailable`) en este host; se mantiene la decisión de no presentar Docker como backend de producción. La búsqueda LLaMEA con proveedor simulado cubre 66 pruebas verdes.
- 2026-12-06 · línea base · 3 fallos de sandbox corregidos; suite completa `1514 passed, 13 skipped`; commit `a4f3be6`.
- 2026-12-06 · refactor `configuration_llamea` · de 386 a módulos de 17–224 líneas; suite completa verde; commit `d279527`.
- 2026-12-06 · guard LLaMEA · se exige `generations >= 2` para que el operador generado sea ejercitado; commit `964402f`.
- 2026-12-06 · refactor reanudación final · módulos de 73–124 líneas; suite completa `1515 passed, 13 skipped`; commit `e5a87a5`.
- 2026-12-06 · refactor orquestación LLaMEA · `llamea.py` 288→155 líneas, separados setup y búsqueda; commit `621f0b6`.
- 2026-12-06 · refactor codec LLaMEA · contrato, encoder y decoder separados; commit `9492cec`.
- 2026-12-06 · refactor observaciones finales · lectura de esquema y decodificación de arreglos separadas; commit `281c06d`.
- 2026-12-06 · GE real · `mohh search ge run configs/ge-smoke.json`; `verify OK`; artefacto `eff1ec31…61639`.
- 2026-12-06 · LLaMEA real · proveedor Ollama y aislamiento Docker local; 1 iteración; propuesta `1dbb8f81…7ba7b4`; scores `(1.0, 1.5)`.
- 2026-12-06 · evaluación final · 4 candidatos (GE, LLaMEA, CX, PMX), 4 observaciones y 4 marcos; run `5793c735…044f1`; `all`, `llamea_vs_classics` y `llamea_vs_ge` publicados; `ge_vs_classics` diagnosticado `invalid_zero_width_scale`.
- 2026-12-06 · ge_vs_classics unblock · offline de `{ge,cx,pmx}` sobre los 2 KC test instances reservadas por budgets 8/16/24 es non-degenerate (no hay `invalid_zero_width_scale`, 24 scores finite de frame/budget); lock regression `tests/integration/test_final_ge_vs_classics_offline.py` (2 tests); suite `1517 passed, 13 skipped`; ruff/format/mypy passes; coverage unchanged in run without the model (lines 89.12%, branches 79.67%), gates de lines/branches sigue pending.
- 2026-12-06 · diferencial variación GE · `KPointCrossover.run` y `BitFlipMutation.run` originales de `e68afe1` compilados y comparados con `mohh.search.ge.morales_variation` bajo el mismo flujo RNG; `tests/test_morales_ge_variation_differential.py` (18 pruebas con la referencia); sin referencia se omiten; suite `1517 passed, 31 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor contratos de evaluación · `evaluation/contracts.py` 272→136 líneas; identidades a `context.py` (81) y evidencia por instancia a `evidence.py` (87), con re-export para conservar importadores; suite `1517 passed, 31 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor verificación GE · `experiments/ge_verification.py` 268→188 líneas; migración legacy y constantes de checkpoints a `ge_legacy_verification.py` (95); suite `1517 passed, 31 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · diferencial mapper BNF · `map_ind_from_genome` original de `e68afe1` compilado; cuando Morales mapea con éxito, `map_genome` coincide en fenotipo y codones consumidos (`tests/test_morales_mapper_differential.py`, 23 passed / 14 skipped con referencia). Divergencia caracterizada y NO equivalente: en agotamiento de wrap/profundidad Morales aborta el bucle completo mientras el mapper acotado falla el nodo; alinearlo requiere decisión científica sobre la semántica de mapeo.
- 2026-12-06 · perfil de mapeo Morales opt-in · `map_genome_morales` porta el bucle original (wrap por no-terminales pendientes, corte por profundidad en la cima del bucle, codón `used % n`); `tests/test_morales_mapper_differential.py` verifica igualdad exacta con el original en 54 casos (válidos e inválidos; `max_depth` 0/10/90, `max_wraps` 0/1/2); default `map_genome` sin cambios; mypy 260 módulos.
- 2026-12-06 · refactor variación GE · `search/ge/variation.py` 188→133 líneas; operadores primitivos (`one_point_crossover`, `mutate_genome`) a `search/ge/operators.py` (62); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor checkpoint evaluador GE · `search/ge/evaluator_checkpoint.py` 233→177 líneas; restauración/validación de estado a `_evaluator_checkpoint_restore.py` (69); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor bucle GE · `search/ge/search.py` 194→127 líneas; snapshots a `generation_snapshot.py` (46) y fitness/contabilidad a `fitness.py` (40); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor composición GE · setup compartido de `run_configured_ge`/`resume_configured_ge` deduplicado en helpers; `moea_budget_id` y validación de composición a `experiments/ge_composition.py` (40); `experiments/ge.py` ~192 (fachada cohesiva); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor reanudación GE · `experiments/ge_resume_state.py` 182→120 líneas; resolución de checkpoint a `ge_resume_checkpoint.py` (55) y preparación de salida a `ge_resume_output.py` (23); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor checkpoint GE · `infrastructure/checkpoints/ge.py` 203→129 líneas; serialización JSON del documento a `ge_serialization.py` (83); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor composición GE (2) · `experiments/ge.py` 192→116 líneas; evaluador preparado a `ge_evaluator.py` (49) y contrato de resultado a `ge_result.py` (47), con re-export del dataclass; suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor verificación GE (2) · `experiments/ge_verification.py` 186→102 líneas; validadores de registros a `ge_run_validation.py` (45) y verificación de checkpoint a `ge_checkpoint_verification.py` (51); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor evaluador GE checkpoint · `search/ge/evaluator_checkpoint.py` 177→146 líneas; resolvers de artefactos a `_evaluator_checkpoint_resolvers.py` (42), re-exportados por `mohh.search.ge`; suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor validación de checkpoints · `infrastructure/checkpoints/validation.py` 164→129 líneas; validadores de campo a `checkpoint_field_validation.py` (46); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor registro LLM · `infrastructure/llm_recording.py` 186→133 líneas; payloads del ledger a `llm_record_payloads.py` (68); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor codec LLaMEA (decode) · `checkpoints/llamea_codec_decode.py` 194→131 líneas; lectores de feedback/fallo a `llamea_codec_elements.py` (79); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor modelos de configuración LLaMEA · `configuration_llamea_models.py` 228→177 líneas; lectura segura de fuentes a `configuration_llamea_sources.py` (22) e instancias a `configuration_llamea_instances.py` (47); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor estado de corrida LLaMEA · `experiments/llamea.py` 155→135 líneas; publicación de estados terminales a `llamea_run_status.py` (44); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor evaluación LLaMEA · `search/llamea/evaluation.py` 246→215 líneas; validación de población inicial a `initial_population_validation.py` (59); suite `1517 passed, 122 skipped`; ruff/format/mypas pasan.
- 2026-12-06 · refactor setup LLaMEA · `experiments/llamea_experiment_setup.py` 163→128 líneas; configuración resuelta y procedencia a `llamea_provenance.py` (47); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor prompt LLaMEA · `search/llamea/provider.py` 231→204 líneas; render de feedback y contexto de reparación a `prompt.py` (41); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor persistencia LLaMEA · `experiments/llamea_persistence.py` 214→141 líneas; resultado final y traza de contextos a `llamea_result_persistence.py` (82); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor estado LLaMEA · `search/llamea/state.py` 205→173 líneas; `ProposalGenerationFailure` a `failure.py` (36) con re-export; suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor codec estado de evaluación LLaMEA · `search/llamea/evaluation_state.py` 201→137 líneas; lectores de campos a `evaluation_state_readers.py` (77); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor bucle LLaMEA · `search/llamea/loop.py` 198→146 líneas; transición de aceptación y restauración de reparación a `loop_helpers.py` (69); suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · refactor estado LLaMEA (2) · `search/llamea/state.py` 173→74 líneas; validación cruzada a `state_validation.py` (119) sin ciclo de import; suite `1517 passed, 122 skipped`; ruff/format/mypy pasan.
- 2026-12-06 · barrido de tamaño GE/LLM completo · todos los módulos >150 divididos salvo `search/llamea/provider.py` (204) y `configuration_llamea_models.py` (179), dejados por cohesión; verificación integral: suite `1517 passed, 122 skipped`, ruff/format/mypy pasan, diferenciales Morales `105 passed, 14 skipped`.

## Bloqueos / Decisiones
- Bubblewrap no puede inicializar namespaces en este host (`loopback: Failed RTM_NEWADDR`). El smoke LLaMEA/final usó un adaptador Docker local no certificado; no se presenta como backend de producción.
- El marco `ge_vs_classics` quedó sin scores por escala de ancho cero en ambos objetivos. Resuelto con evidencia offline: `{ge,cx,pmx}` sobre 2 instancias KC test y budgets 8/16/24 produce marcos no degenerados, fijados por `tests/integration/test_final_ge_vs_classics_offline.py`; la degeneración previa provenía de una configuración demasiado reducida de un solo presupuesto. Falta la aceptación formal del incremento 19 (protocolo HV aprobado y diferencial LLaMEA cooperativo) antes de afirmar comparación válida.
- La fidelidad histórica de población inicial y el diferencial completo con Morales siguen sin demostrarse.
- Roadmap formal permanece en 0/26 hasta satisfacer los criterios oficiales de aceptación.
