# Auditoría del código de referencia y diseño de gramáticas y GE

Referencia de código: `AdrianMP1/MOHH-Specialized-Operators`, commit `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1`. Todas las rutas son relativas a ese commit. La evidencia es inspección estática y medición; no se ejecutó aún el oráculo científico. Los números indicados aquí corresponden a este checkout: `hyperheuristic.py` tiene 488 líneas, no las 445 mencionadas en otro recuento; su `compute_metrics` abarca 163–273. Diferentes versiones no deben confundirse.

## Comportamiento e interdependencias verificadas

| Componente | Evidencia y consecuencia |
|---|---|
| BNF | `grammars/naturals.bnf:2-16`: `<expr>` recursiva; funciones binarias/unarias, `order_based` con estrategias y `x/y`. `<blocks>` y `<fill>` son producciones unitarias. `reals.bnf:2-6` existe, pero el default es naturals (`generation/params.py:120-125`); su presencia no demuestra soporte de extremo a extremo. |
| Parser | `core/representation/grammar.py:19-86,94-258`: primera regla como inicio, orden de producciones, expansión `GE_RANGE`, lectura y análisis de profundidad/recursión; `check_depths:286-304` no muestra una salida si no hay avances para un ciclo no terminante: estudiar en proceso con timeout, no ejecutar sin límite. |
| Mapper | `core/representation/mapper.py:27-124`: parámetros globales, `deque` y expansión izquierda a derecha en profundidad; producción `codón % no_choices`, incluso alternativa única. Inicia `wraps=-1`, `depth=nodes=1`, comprueba profundidad antes de procesar el siguiente símbolo, y su conteo de nodos tiene regla específica `nt_count` o +1. No sustituir por una convención GE genérica. |
| Inválidos | `mapper.py:18-25,116-124`: función interna devuelve contadores parciales con invalidez; wrapper reemplaza fenotipo por `None` y nodos/profundidad/codones por `np.nan`, árbol `None`. Separar ambos niveles en fixtures; genoma vacío puede fallar por módulo cero, caracterizar excepciones y fronteras. |
| Población y estado | `core/representation/population.py:121-165`: `Individual` mapea al construirse y agrupa genética, evaluación y estado; `core/params.py:2-32,46-49` singleton y dict de clase; `generation/saver.py:10-33,254-311` singletons de almacenamiento y logging. No inferir que `reset_instance` borre el dict. |
| MOEAs | `generation/algorithm/multiobjective.py:19-189` y `evaluation/algorithms.py:23-153`: clases `MOSolver` distintas; esta última es abstracta, usa subclases y callback de snapshots basado en `budget // population_size`. Consolidar infraestructura solo después de caracterizar semánticas diferentes de búsqueda/evaluación. |
| GE | `generation/operators/initialization.py`, `selection.py`, `crossover.py`, `mutation.py` definen Rvd, torneo, KPoint/Uniform y BitFlip; `generation/main.py:6-38` configura las variantes activas. `hyperheuristic.py:104-161,163-380,422-463` combina evaluación, métrica, evolución, reemplazo, I/O y consola; responsabilidades no equivalen automáticamente a defectos científicos. |
| Validación | `generation/utilities/algorithm/HH_auxiliars.py:27-61` usa padres aleatorios de tamaño 4, `eval`, captura indiscriminada, y `is_permutation`; `core/operators/operator_template.py:26-65` incluye comprobación comentada y otro `is_permutation`. La validación original no garantiza corrección universal. |
| Operador | `core/operators/operator_template.py:6,26-58`: import `*`, `eval`, forma salida `full_like(X)` y lectura de 2 padres; tupla devuelve dos hijos; resultado no-tupla devuelve hijo e inverso para natural, `1-child` para real. Constructor admite otros tamaños pero el cuerpo presupone dos. Caracterizar excepciones y dimensiones antes de reemplazar. |
| Evaluación final | `evaluation/experiment.py:201-348` organiza instancias test, combinaciones, semillas, MOEAs, repeticiones y snapshots. Es distinto del ranking de búsqueda. |

## Inventario completo de funciones de `HH_functions.py`

| Funciones/líneas | Papel y semántica que requiere caracterización |
|---|---|
| `sin`, `cos`, `exp`, `log` 5–15 | Reales elementales; solo `sin`/`cos` presentes en `reals.bnf`; uso efectivo fuera de gramática por auditar. |
| `convolution`, `one_point`, `masked_cross` 17–55 | Reales/binarias; `one_point` y `masked_cross` usan NumPy RNG y retornan primer hijo aunque construyen dos. |
| `swap` 61–77 | Permutación y RNG; modifica el objeto devuelto por `verify_inputs`, no está en `naturals.bnf`. |
| `move_right`, `reverse` 79–96 | Unarias activas, `reverse` puede ser vista; caracterizar aliasing y copias. |
| `map_list`, `alternate_elements` 100–152 | Binarias activas devuelven tupla; segunda usa RNG y deduplicación por primera aparición. |
| `alternate_segments` 154–196 | Comentario dice no usada por gramática; no borrar sin buscar usos dinámicos; revisar comportamiento concreto con fixtures. |
| `preserve_elements`, `preserve_segments` 198–240 | Estrategias activas usan RNG y valor centinela -1; investigar longitudes pequeñas y límites de iteración. |
| `fill_first_occurring` 242–268 | Estrategia activa modifica `preserved`, puede dejar -1 si falta relleno; caracterizar entradas y comportamiento. |
| `order_based` 270–292 | Composición activa de estrategias, devuelve dos arrays; orden de llamadas RNG relevante. |
| `collapse`, `verify_inputs` 294–303 | Soporte de composición: una tupla se reduce a su primer miembro; no asumir todos los nodos como `permutation → permutation`. |

## Diseño y contratos propuestos

```mermaid
flowchart LR
  BNF[BNF versionado] --> P[Parser BNF]
  P --> V[Validación y modelo de gramática]
  V --> MAP[Mapper con parámetros explícitos]
  MAP --> PH[Fenotipo / árbol seguro]
  REG[Registro de primitivas tipadas] --> V
  REG --> COMP[Intérprete / compilador limitado]
  PH --> COMP --> EX[Ejecutor de operador]
  EX --> MOEA[Adaptador MOEA]
```

Modelo conserva orden de reglas, alternativas y terminales; validator detecta símbolos faltantes, inicio inválido, aridades incompatibles y no productividad por algoritmo que termine, aceptando recursión productiva. Primitivas declaran categoría, argumentos/resultados (incluidas tuplas y funciones como valores), representación, precondiciones, aliasing/mutación, RNG y versión/hash de código efectivo. La gramática puede modificarse solo como archivo; una primitiva nueva requiere implementación, contrato, registro, producción y pruebas, no editar mapper/GE/MOEA. Una gramática nueva no cambia GE. Mantener BNF original inmutable como referencia versionada si sus derechos lo permiten; hasta entonces registrar hash y generar fixture autorizado, no copiar sin licencia.

Manifiesto/schema propuesto `grammar.schema.json`: campos obligatorios `schema_version`, `grammar_id`, `grammar_version`, `representation`, `start_symbol`, `grammar_sha256`, `primitive_registry_sha256`, `source_commit` cuando corresponda, más versión del mapper y descripción del mecanismo de cómputo de hashes. La identidad del registro incluye firma, implementación y dependencias efectivas; no se satisface solo con el nombre. No generar gramáticas binarias/reales hasta disponer de un problema y pruebas concretas.

Separación de `HyperHeuristic`: configuración y registro, repositorio de instancias, evaluador, archivo histórico de frentes por instancia/MOEA, funciones puras nadir/HV y ranking, selección y variación/reemplazo, repositorio, telemetría/progreso y `GESearch` coordinador. El flujo es inicializar → generar → evaluar → consolidar → nadir/HV → ranking/fitness → selección/reemplazo → checkpoint o terminar; respetar el orden original completo descrito en `02-ranking.md`. No crear clases si una función clara es suficiente ni agregar `utils.py` genéricos para responsabilidades dispares.

`MappingResult` estructurado y explícito es propuesta: `phenotype`, copia de `genome`, `tree`, `nodes`, `invalid`, `depth`, `used_codons`, estado/diagnóstico opcional. Debe preservar los resultados y errores reales del wrapper de referencia, incluidos NaN y excepciones, sin introducir una equivalencia ficticia de valores. En el nuevo almacenamiento codificar NaN de modo reversible. Mantener trace opcional de expansiones para fixtures sin alterar RNG. Pruebas de profundidad/wrapping deben cubrir límites exactos y cuando quedan solo terminales; fijar reglas desde ejecución real.

Un intérprete restringido a nodos, símbolos, llamadas y aridades permitidas puede evitar `eval` arbitrario para expresiones BNF; **validación de sintaxis no es sandbox**. Limitar longitud, profundidad, recursos y primitivas; si alguna primitiva/extensión es no confiable, ejecutar en aislamiento real. Código LLaMEA siempre se trata como no confiable. Nuevas validaciones se aplican a nuevos protocolos o fallan explícitamente antes de correr; no cambiar silenciosamente el espacio de aceptación del baseline. Contrastar efectos sobre entradas, salida y estado RNG.

## Medición real de ingeniería: fuente fijada

Medición realizada el 2026-12-02 con `lizard 1.22.1`, `lizard -l python -C 10 /tmp/opencode/mohh-reference/src/mohh`: **38 archivos analizados, 2.578 NLOC, 210 funciones, CCN media 3,2 y 9 avisos CCN >10**. NLOC es línea de código no comentada según Lizard; `length` incluye líneas físicas del intervalo de función. No son cobertura, complejidad cognitiva ni prueba de mala ciencia.

| Función | NLOC | CCN | Length |
|---|---:|---:|---:|
| `evaluation/experiment.py:201-484 run_experiments` | 133 | 33 | 284 |
| `core/representation/grammar.py:94-258 read_bnf_file` | 107 | 27 | 165 |
| `grammar.py:457-567 check_all_permutations` | 51 | 22 | 111 |
| `evaluation/make_plots.py:111-217 make_figures` | 55 | 22 | 107 |
| `mapper.py:27-124 map_ind_from_genome` | 44 | 15 | 98 |
| `hyperheuristic.py:163-273 compute_metrics` | 47 | 13 | 111 |

Grafo de imports del código de referencia: [`DOT`](14-reference-imports.dot), [`SVG`](14-reference-imports.svg), generado con `pydeps 3.0.9` vía `uvx --from pydeps pydeps /tmp/opencode/mohh-reference/src/mohh --no-config --max-bacon 0 --include-missing --noshow --dot-output <plan>/14-reference-imports.dot -o <plan>/14-reference-imports.svg`. Incluye importaciones estáticas detectadas y dependencias faltantes inferidas; no refleja carga dinámica `find_module`, configuración, todo el entorno ni garantiza ausencia de ciclos. Una segunda invocación `--show-cycles` no produjo SVG y reportó error de escritura; **no afirmar resultado de ciclos**. Medición formal de duplicación, fan-in/out y ciclos completos sigue pendiente. Los archivos de código original no se modificaron.
