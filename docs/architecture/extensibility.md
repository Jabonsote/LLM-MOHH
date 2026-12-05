# Matriz de extensibilidad actual

Esta matriz refleja componentes existentes en el checkout. “Parcial” significa
que hay flujo ejecutable reducido, pero no equivalencia científica completa.

| Categoría | Contrato | Registro | Prueba de extensión | Estado |
|---|---|---|---|---|
| Problemas compatibles | `Problem` y capacidades | composición/registro | `tests/test_problems.py` | IMPLEMENTED_AND_TESTED |
| Instancia KC | cargador estructurado + manifiesto/hash | registro de datasets | `tests/test_kc.py` | IMPLEMENTED_AND_TESTED |
| CX/PMX/OX | `PairOperator` | registro inyectable | `tests/test_classical.py` | IMPLEMENTED_AND_TESTED |
| Permutaciones | capacidades y pre/poscondiciones | problema/operador | `tests/test_semantic_characterization.py` | IMPLEMENTED_AND_TESTED |
| MOEA/D | `Moea` + `MoeaResult` | factory | `tests/test_moead.py` | IMPLEMENTED_AND_TESTED |
| NSGA-II/SMS-EMOA | `Moea` + `MoeaResult` | factory | adaptadores y composición | IMPLEMENTED_AND_TESTED |
| MOEAs externos de pymoo | `AlgorithmFactory` + capacidades | `MoeaRegistry.register_pymoo` | `tests/test_moea_composition.py` | IMPLEMENTED_AND_TESTED |
| Configuración | modelos componibles | composición explícita | `tests/test_experiment_composition.py` | PARTIAL |
| Persistencia/checkpoints | manifiestos y estados versionados | almacenamiento local | `tests/test_checkpoints.py` | PARTIAL |
| Indicadores | contratos de indicadores | `IndicatorRegistry` | `tests/test_indicators.py` | PARTIAL |
| Ranking compartido | `EvaluationResult`/`RankingSnapshot` | pipeline histórico | `tests/test_ranking_*.py` | PARTIAL |
| Gramática/primitivas GE | parser, mapper y registro | registros inyectables | `tests/test_grammar*.py` | PARTIAL |
| GE/LLaMEA | evaluador y ranking compartidos | composición de búsqueda | `tests/test_ge_search.py`, `tests/test_llamea_search.py` | PARTIAL |
| CLI GE persistible | configuración tipada, checkpoints y manifiesto | `mohh search ge` | `tests/test_cli_ge.py` | PARTIAL |
| Cooperación/agregación | snapshots y agregación | composición | `tests/test_cooperative_evaluation.py` | PARTIAL |
| Proveedor LLM/replay | `LlmProvider` y registros | inyección | `tests/test_ge_and_llm.py` | PARTIAL |
| Sandbox | política de validación | backend rechazador | `tests/test_sandbox.py` | PARTIAL |
| Paralelismo/SLURM | pendiente | pendiente | no disponible | NOT_IMPLEMENTED |

## Evidencia de acoplamiento

- Agregar OX no requiere modificar el problema ni el adaptador pymoo; se
  inyecta mediante el contrato de pareja.
- Registrar un algoritmo compatible de pymoo no requiere modificar GE,
  LLaMEA ni el coordinador: se utiliza `MoeaRegistry.register_pymoo`.
- Agregar una instancia KC no requiere editar Python: el manifiesto identifica
  el archivo y `dataset-verify` comprueba sus hashes.
- El cálculo mQAP puede probarse sin importar pymoo; el adaptador es externo
  al problema de dominio.
- `mohh search ge` carga el BNF desde la configuración, compone un problema y
  un MOEA registrados, persiste el flujo y verifica referencias, hashes y
  coherencia entre resultado y checkpoint.

La equivalencia científica con el protocolo histórico de referencia, el
sandbox real, los proveedores de pago, SLURM, la evaluación final y los
experimentos completos siguen sin demostrarse. Las pruebas sintéticas y de
contrato no se contabilizan como caracterización histórica.

Los checkpoints GE v12 conservan decision sets sin redondeo y sus conteos
por candidato e instancia dentro del estado del evaluador v6. Se resuelven
desde la referencia de checkpoint en `run.json`; el resumen no duplica las
matrices. El volumen crece con la suma de filas del decision set por anchura
de representación e instancias, y los snapshots completos posteriores vuelven
a serializar el histórico acumulado. Para búsquedas grandes, medir disco y
tiempo de serialización antes de aumentar población o generaciones.

Los conteos siguen las fórmulas del código de referencia: `weak_non_dominated`
es el número de filas recibidas; `unique_solutions` cuenta filas de decisión
únicas; `strong_non_dominated` cuenta filas objetivo únicas. En LLM-MOHH se
calculan sobre las matrices entregadas por `MoeaResult`; adaptadores que
pre-deduplican su frente no permiten recuperar multiplicidades previas que no
forman parte de ese contrato.

## Puertas siguientes

Cerrar la configuración de instancias externas y los flujos GE/LLaMEA
completos; después ampliar caracterización y validar los protocolos frente a
referencias autorizadas. La existencia de contratos y pruebas reducidas no se
presenta como equivalencia histórica.
