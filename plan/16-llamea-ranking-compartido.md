# LLaMEA: auditoría diferencial y ranking compartido

## Alcance y fuentes

Inspección estática de revisiones fijadas: [Morales `e68afe1`](https://github.com/AdrianMP1/MOHH-Specialized-Operators/tree/e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1), [LLaMEA upstream `bfbd0e1`](https://github.com/XAI-liacs/LLaMEA/tree/bfbd0e11e5f7d4919ca0449835fb6d18dd09db54), [cluster `bc3bed2`](https://github.com/Jabonsote/mohh/tree/bc3bed22279f13928561e85d4b56b3396e79866a). `cluster/pyproject.toml` declara `llamea==1.4.0`; se recuperó y revisó la etiqueta `v1.4.0` commit `cbc889009c8e9a2cd41adefecc24dcf718a1d393`, ver `18-auditoria-cierre.md`. Upstream `bfbd0e1` es 1.6.1; no usar diferencias con 1.6.1 como prueba de modificaciones realizadas en cluster. Aún falta verificar wheel y configuraciones efectivamente usadas. No se ejecutaron oráculos ni se comprobó exhaustivamente cada script y configuración.

## Inventario comparativo: evidencia y decisión

Las rutas de cluster son bajo `src/mohh/llamea/`. Enlaces de archivos remotos incluyen commit; las referencias a función son estables incluso cuando cambia la numeración entre versiones.

| Área / clasificación | Comportamiento observado | Tratamiento propuesto |
|---|---|---|
| Científica, referencia GE | `generation/algorithm/hyperheuristic.py:104-153,188-239,253-260,337-380,422-463`: pendientes, consolidado, punto de referencia, HV sin normalización, ranks por instancia y media; selección y reemplazo como `02-ranking.md`. | Baseline y oráculo; no alterar la cohorte o el consolidado del algoritmo de referencia. |
| Upstream, evolutiva | [llamea/llamea.py](https://github.com/XAI-liacs/LLaMEA/blob/bfbd0e11e5f7d4919ca0449835fb6d18dd09db54/llamea/llamea.py) `initialize`, `evaluate_population_fitness`, `construct_prompt`, `update_best`; [solution.py](https://github.com/XAI-liacs/LLaMEA/blob/bfbd0e11e5f7d4919ca0449835fb6d18dd09db54/llamea/solution.py) `set_scores/get_summary`: fitness mutable, historial y best-so-far. `evaluate_population=True` permite actualizar padres junto a hijos; por defecto es `False`. | Caracterizar selección, orden y reemplazo de la versión realmente usada; adapter nunca compara snapshots distintos. |
| Científica/experimental, cluster | [fitness.py](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/src/mohh/llamea/fitness.py): `OperatorEvaluator._rank_score` ranking contra panel con HV normalizado e inversión `K+1-rank`; modo alternativo usa media de HV, marco y penalización de repetidos. | Preservar como protocolos históricos diferenciados si se aprueban; ninguno debe confundirse con el perfil de búsqueda descrito en el commit de referencia. |
| Científica/experimental, cluster | `PopulationEvaluator._evaluate_batch` reúne padres/hijos, deduplica por código, consolida frentes históricos y recalcula ranks; `_ge_bounds` y normalización usan marco de evaluación final y referencia 1.1, pueden omitir instancias degeneradas. `raw_rank` selecciona dirección. | Recalcular padres e hijos es útil para evitar comparación mixta, pero validar diferencias frente al algoritmo de referencia: normalización, deduplicación, desempates, faltantes y cohorte. |
| Evolutiva, cluster | [simple.py](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/src/mohh/llamea/simple.py) `run_simple`: ruta `(1+1)` propia, evalúa priors, usa `raw_rank=True`, alterna refine/create/prior, evalúa candidato con incumbent y acepta menor rango; empata mediante HV > `1e-12`. | Caracterizar y versionar como adaptación experimental; desempate HV no atribuirlo a selección original GE. Priors no se asumen neutros en presupuesto. |
| Operativa/evolutiva, cluster | [run.py](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/src/mohh/llamea/run.py) `run_llamea/main`: `--simple` por defecto retorna temprano a `run_simple`; `--legacy` activa `LLaMEA` upstream. `--population-fitness` default true en ruta legacy; `--solver/--solvers`, `--mutations`, `--train-instances`, `--seed`, `--budget`, `--n-parents/--n-offspring` y `--eval-test` condicionan comportamiento. | No suponer que todos los flags de legacy afectan `simple`; caracterizar cada ruta. CLI futura traduce flags relevantes con avisos o error para los no soportados, sin fingir equivalencia. |
| Prompt/feedback | [prompts.py](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/src/mohh/llamea/prompts.py): rol, plantilla mQAP/MOEA, ejemplo OX, esqueleto, formato y refine/redesign/combine. `simple.py` usa en cambio `prompt_config.py` `build_prompt`, scores, historial y errores. | Inventariar y versionar por ruta; redactar prompts alineados con ranking real. En `prompts.py` hay afirmaciones de rechazo por novedad que `_evaluate_code` describe como diagnóstico no excluyente: divergencia por probar, no repetir promesas sin verificación. |
| Seguridad | [compilation.py](https://github.com/Jabonsote/mohh/blob/bc3bed22279f13928561e85d4b56b3396e79866a/src/mohh/llamea/compilation.py) `compile_operator` usa `exec`, timeout, namespace y validación de muestras; `simple.minimal_compile` lo llama. | No es aislamiento: sustitución mediante sandbox probado, fail-closed; no ejecutar código generado en coordinador. |
| Reproducibilidad/costo | `run.py` guarda configuración/semillas/tokens, `fitness.py` caché y frentes por candidato; `simple.py` escribe best, trayectoria y resúmenes. `run.py` prohíbe `max_workers>1` junto a `fitness_workers>1`. | Recuperar trazabilidad/cuentas; checkpoint completo e idempotencia son requisitos nuevos, no asumir que los archivos existentes basten para reanudar. |
| Historia/exportación | `run.py` escribe `llamea_best_operator.py`; `simple.py` también `best_so_far.py`. Best/Middle/Worst de Morales se leen con el importador de `15-dataset-cli.md`. | No afirmar que LLaMEA cluster exporta tres operadores sin evidencia; preservar formatos realmente observados y generar salidas nuevas trazables. |

## Dinámica actual y riesgo concreto

En upstream, `Solution.fitness` se conserva en cada objeto; `update_best` compara mejor actual contra `best_so_far` previo, mientras `evaluate_population_fitness` puede reasignar fitness a padres. Por tanto actualizar padres e hijos no garantiza que `best_so_far` histórico esté en el mismo snapshot. Historial, niching, estrategias adaptativas y selección también pueden consumir valores de contextos diferentes; caracterizar cada modo. En `simple.run_simple`, comparar incumbent e hijo tras `evaluate_population` mitiga esa comparación puntual, pero `prior_scores` se calculan inicialmente y luego se reutilizan en prompts, y el historial conserva fitness en contextos anteriores. Las descripciones y promedios históricos no son una señal comparable global sin contexto. En `OperatorEvaluator`, actualizar archivo de scores no demuestra actualización de todos los objetos de LLaMEA. Hay riesgo confirmado por diseño estático, no afirmación de una ejecución observada incorrecta.

```mermaid
flowchart LR
  P[priors y padre] --> Q[prompt con score e historial]
  Q --> L[LLM genera código]
  L --> V[validación y ejecución]
  V --> E[PopulationEvaluator padres e hijo]
  E --> N[HV normalizado / rank]
  N --> S[reemplazo 1+1 y desempate HV]
  S --> P
```

Diagrama de la ruta `simple` observada; no representa la ruta `--legacy` ni garantiza equivalencia al baseline. La documentación de `prompts.py` declara media HV y desempate por novedad, por lo que debe considerarse un artefacto histórico potencialmente desalineado con la ruta simple.

### Precisiones contrastadas con la revisión

* `simple.py:293-325,501-504` evalúa primero los priors y después llama al evaluador con hijo e incumbent; `fitness.py:1093-1109` reutiliza la caché indexada por código. En el contexto de una instancia del evaluador los frentes guardados pueden reutilizarse, pero esa clave por sí sola no demuestra validez al cambiar configuración, datos o semillas. Los ranks se recalculan juntos; los códigos idénticos se deduplican (`fitness.py:1093-1097`).
* `fitness.py:1069-1086,1119-1147` usa `comprobate` si el consolidado tiene hasta dos puntos, omite marcos degenerados, normaliza, recorta e integra a referencia 1.1; después usa `compute_rank`. Son operaciones distintas al procedimiento de búsqueda descrito en el commit de referencia y **pueden** producir diferencias de orden, que se demostrarán con fixtures concretos; no inferir automáticamente que siempre lo hacen.
* Un marco degenerado excluye la instancia para toda la cohorte, mientras un frente ausente/vacío o una normalización no finita puede excluir solo una entrada (`fitness.py:1120-1137`); se promedia cada lista individual (`:1145-1168`), de modo que pueden existir denominadores distintos y ranking 1 para un participante único. `_evaluate_code` también convierte ciertos fallos de instancia en error de todo el candidato: caracterizar ambas rutas y condiciones alcanzables, sin afirmar que todo error parcial sea aceptado.
* `simple.py:519-545` utiliza HV como desempate y escribe `best_so_far.json` solo cuando acepta un hijo, además de la escritura inicial. Tras rechazar un hijo, la fitness del incumbent puede haberse actualizado sin reescribir dicho archivo; `:550-552` guarda scores de cohortes históricas diferentes. Los archivos son evidencia histórica, no una clasificación de valor absoluto ni necesariamente el último snapshot.

El perfil compartido de nueva búsqueda calcula HV sin normalización adicional con el punto de referencia derivado del frente consolidado por instancia, conforme al procedimiento de búsqueda documentado. HV es un indicador general de calidad multiobjetivo y no se atribuye a un autor particular. El protocolo normalizado histórico pertenece a `cluster_legacy` cuando se desee reproducirlo. Strong priors, creación/refinamiento, feedback y caché son opciones que requieren caracterización y control de presupuesto; no trasladar automáticamente desempate HV, exclusiones o deduplicación. Las reglas científicas para faltantes y empates de la extensión `(1+1)` siguen pendientes, independientemente de las pruebas sobre el protocolo de referencia.

## Contrato compartido y actualización atómica

```mermaid
flowchart TD
  GE[GE: gramática] --> C[Cohorte declarada]
  LL[LLaMEA: código] --> C
  C --> E[Evaluador común por MOEA e instancia]
  E --> A[Consolidados / nadir independientes]
  A --> R[Ranking por MOEA conforme al protocolo de búsqueda]
  R --> G[Agregador cooperativo opcional]
  G --> SNAP[Snapshot inmutable]
  SNAP --> SEL[Selección específica del método]
  SNAP --> FB[Feedback opcional]
```

`CandidateArtifact` identifica implementación y adaptador de operador; dos representaciones distintas solo deben compararse como mismo operador si se demuestra equivalencia funcional, salidas, RNG y contrato de descendientes. `EvaluationContext` incluye protocolo, instancia/hash, población inicial, MOEA/config, seed/RNG, presupuesto, representación y aislamiento. `evaluate` produce resultados crudos y `evaluation_id` versionado dependiente de contexto y artefacto; no usa un flag GE/LLaMEA para cambiar el método científico. Ranking consume una **cohorte ordenada**, resultados y estado histórico: un solo candidato a la vez no basta para definir ranking relativo.

`RankingSnapshot` inmutable incluye `schema_version`, IDs de experimento/run, generación/fase, protocolo/hash, MOEAs/parametrización, split/instancias ordenadas, cohorte con identidades de **ocurrencia** y `operator_id`, `evaluation_id`/hash de resultados por MOEA-instancia, estado previo e historial consolidado/hash, frentes, puntos de referencia y HV, ranks por instancia, fitness cruda menor-es-mejor, fallos y decisión de agregación. `ranking_snapshot_id = SHA256(JCS(payload versionado sin el propio ID))`; incluir todos los insumos/resultados/orden y procedencia, no solo nombres o generación. El `operator_id` puede tener varias ocurrencias: no deduplicar automáticamente genotipos o códigos si cambia posiciones o consumo RNG respecto al protocolo de referencia.

Transacción: 1) congelar estado anterior y cohorte de comparación; 2) evaluar solo entradas pendientes con contexto idéntico; 3) actualizar consolidados por instancia/MOEA; 4) ante cambio de nadir recalcular HV requeridos desde frentes; 5) rankear y asignar fitness a **todos los competidores** usando mismo snapshot; 6) publicar snapshot completo atómicamente; 7) permitir selección únicamente con IDs del mismo snapshot y política explícita de empates; 8) checkpoint de población, estado y snapshot. Fallo o tarea ausente no publica resultados parciales sin política aprobada. Las fitness históricas se conservan para trazabilidad, no se comparan numéricamente con la actual sin recalcular bajo contexto común.

En GE preservar exactamente la cohorte y los scores post-reemplazo del flujo Morales documentado; no re-rankear supervivientes al margen de su protocolo. En LLaMEA definir y aprobar cohorte comparable para padres/hijos y mecanismo para best-so-far: comparar histórico exige evaluar su frente en un snapshot común que lo incluya, lo cual cambia la cohorte y potencialmente la trayectoria; alternativa es definir mejor solo dentro de la cohorte actual y mantener historial descriptivo sin comparar. **Decisión científica pendiente**, no introducir ninguna como réplica original de GE. Una transformación de maximización debe ser estrictamente monótona decreciente dentro del mismo snapshot, preservar empates y manejar errores; `K+1-r` depende de K/cohorte y no permite comparar épocas. Preferir minimización nativa cuando sea compatible, probar el adaptador y registrar ambas señales.

## Feedback y ablation

`feedback(snapshot, candidate_id, policy) → mensaje` es proyección de un snapshot, sin reevaluar ni alterar fitness; resultado enlaza `ranking_snapshot_id` y versión de plantilla. `feedback=false` suprime **toda** información de desempeño transmitida al LLM: fitness, rankings, HV, comparaciones, scores en resumen poblacional, best-so-far, historial y señales derivadas; no solo el campo `feedback`. Definir por separado si se permite información diagnóstica de errores de sintaxis/validez y si esa política condiciona el tratamiento experimental; no permitir errores que filtren datos test. Selección evolutiva sigue usando la fitness común, por lo que la secuencia de padres puede cambiar con resultados: la ablación elimina feedback directo en prompt, no toda influencia indirecta de desempeño. Versionar prompt base e instrucciones para que no soliciten rankings inexistentes en el modo sin feedback; inspeccionar también memoria, trazas y mensajes automáticos del proveedor. Contrastar la política de errores y prompts con responsable científico.

## Compatibilidad, verificación y pendientes

`mohh-llamea` y `python -m mohh.llamea.run` son puntos de entrada observados en cluster, además de los de Morales. Inventariar de `run.main` todos los flags y defaults efectivos por rama `simple/legacy`, incluso flags aceptados pero ignorados; compararlos con scripts SLURM/configs específicos antes de garantizar compatibilidad. No asumir que `--solvers` cluster equivale a nueva cooperación: sus protocolos pueden fusionar frentes y mutaciones. Diseñar traducción explícita o rechazo de combinaciones no representables. La evaluación final con `--eval-test` ocurre después de búsqueda en el código observado; para seis modos nuevos usar el split 80/20 ya localizado y control de fugas de `15-dataset-cli.md`, no cambiar baseline Morales.

Pendientes: diff exhaustivo entre LLaMEA 1.4 y los adaptadores/scripts de cluster, inventario completo de prompts/prior/flags y sus líneas, verificar opciones no-feedback actuales. Las métricas de cluster y LLaMEA 1.4 y grafo de cluster ya medidos están en `18-auditoria-cierre.md`; las métricas del código de referencia, en `14-gramaticas-ge.md`. Capturar ejemplos de entrada/salida y resultados, ejecutar oráculos controlados y completar evaluación de licencias. Riesgos y aceptación sujetos a pruebas LL-GE/LL-RANK/LL-FB/LL-REG/LL-E2E en `12-catalogo-pruebas.md`.
