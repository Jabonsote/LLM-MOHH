# Actualización local — 2026-12-06: población inicial y artefactos de operadores

Se fijó como oráculo el repositorio oficial
[MOHH-Specialized-Operators](https://github.com/AdrianMP1/MOHH-Specialized-Operators),
commit `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` (HEAD de `main` verificado).
`MOSampling.generate` crea claves aleatorias uniformes; la clase de evaluación
las convierte a permutaciones con `_decode_random_keys`, mediante ordenamiento
estable. En `evaluation/experiment.py`, las poblaciones se generan durante
`instance.load_problem(...)` antes de que el bucle por corrida aplique
`np.random.seed(seed)`. Por ello, el perfil
`morales-random-keys-seeded-v1` reproduce el mecanismo de claves, pero no
demuestra igualdad con las poblaciones históricas.

La prueba diferencial carga `MOSampling.generate` y `_decode_random_keys` desde
un checkout limpio del commit fijado mediante `MORALES_REFERENCE_ROOT`. Se
compararon tres combinaciones de semilla, tamaño y dimensión; las pruebas de
`tests/test_final_run_sampling.py` pasan (5 passed). La suite completa pasa
(1,489 passed, 2 skipped) al configurar la referencia; sin ella, 1,481 passed
y 10 skipped. Ruff, formato, Mypy (232 módulos) y `git diff --check` también
pasan.

Esta comparación valida el mecanismo aleatorio con semilla, no la población
histórica: el original genera las poblaciones antes de aplicar la semilla por
corrida. Por tanto, la equivalencia de secuencia/población histórica permanece
UNVERIFIED y el estado formal del roadmap no cambia.

Se encontró un corpus candidato en
`SDD/MOHH-v4/results/DELTA P/Experiment_001/evaluation_results/initial_solutions/permutation`:
4 instancias, 31 repeticiones por instancia y 105 permutaciones de 30 elementos
por repetición. Las 124 poblaciones y sus listas de semillas tienen dimensiones
consistentes; cada fila es una permutación válida. La implementación de
`MOSampling.generate`, `_decode_random_keys` y la carga/generación de poblaciones
coincide con la referencia fijada. Sin embargo, la copia de ejecución no conserva
metadatos Git, su `pyproject.toml` declara rangos de dependencias sin lockfile y
los resultados no incluyen un manifiesto que vincule esta evaluación a una
revisión y entorno concretos. Además, otros módulos de la copia difieren del
commit oficial. Por decisión del usuario, estos archivos no se importan ni se
presentan como evidencia oficial hasta poder verificar ese registro. La
equivalencia histórica permanece bloqueada; el perfil sembrado sigue siendo un
protocolo distinto.

## LLaMEA: persistencia del feedback

El prompt con ranking incluye el ID del snapshot junto a los scores; el resultado
`llamea-result.json` conserva todos los campos de cada `FeedbackArtifact`:
política, snapshot, valores, motivo de desactivación y contexto de reparación.
Las pruebas confirman que el modo `disabled` guarda valores vacíos y que un
reintento tras una respuesta inválida persiste su etapa/causa sin filtrar ranking
al prompt deshabilitado. Validación dirigida: 92 pruebas LLaMEA aprobadas,
Ruff/formato, Mypy en los módulos fuente modificados y `git diff --check`; no se
repitió la suite completa. La validación de filtraciones indirectas por historial
sigue pendiente.

## LLaMEA: selección de strong priors

La configuración acepta `strong_priors` como rutas relativas seguras al
directorio de configuración. El runner valida y guarda los operadores como
artefactos content-addressed, evalúa el candidato inicial y los priors en una
sola cohorte compartida y elige de forma determinista el menor score. El
artefacto `events/strong-prior-screening.json` registra snapshot, fingerprints,
scores, selección y evaluaciones objetivo consumidas. El seleccionado se vuelve
a evaluar como `llamea:initial`; ese costo queda separado y no se reutiliza el
score de prior como si perteneciera a la ejecución de búsqueda.

Validación del screening inicial: 140 pruebas enfocadas aprobadas,
Ruff/formato, Mypy en 239 módulos fuente, `git diff --check` y
`mohh search llamea validate` para el ejemplo de configuración.

### Recuperación del screening

`mohh search llamea resume RUN_DIR --configuration CONFIG --output-dir OUTPUT`
acepta solo runs `failed`/`interrupted` durante `prior-screening`, valida la
identidad de configuración/procedencia y los hashes de los artefactos, crea un
run nuevo con lineage y reevalúa la cohorte completa. No reutiliza scores
parciales y no modifica el run fuente. Los runs con screening completado o
interrupción en otra etapa se rechazan. `KeyboardInterrupt` queda registrado
como `interrupted`; una terminación abrupta que deje el estado `running` no se
considera recuperable.

Validación focalizada: 102 pruebas LLaMEA/CLI/persistencia aprobadas; Ruff,
formato, Mypy en 240 módulos fuente y `git diff --check` pasan. La suite
completa no se repitió. Estrategias `create/refine`, reanálisis por candidato y
filtraciones indirectas siguen pendientes; el roadmap formal permanece en 0/26.

## Artefactos GE/LLaMEA en evaluación final

GE ahora publica sus representantes `Best`, `Middle` y `Worst` como artefactos
JSON content-addressed, ligados al hash de la composición de primitivas. El
verificador del run valida la correspondencia representante/candidato/hash y
rechaza archivos no indexados, enlaces simbólicos y contenido alterado. La CLI
`evaluate final run` acepta `--operator-artifact-dir` repetible: resuelve
composiciones GE mediante el intérprete de primitivas confiables y resuelve
fuentes LLaMEA como artefactos inertes para ejecutarlas con el adaptador
aislado, nunca en el coordinador. El almacén rechaza IDs o contenido
inconsistentes y rutas de artefactos que escapen del directorio registrado.

La identidad de candidato se mantiene separada de la identidad del artefacto;
candidatos distintos pueden referirse al mismo contenido. La matriz final
requiere IDs de candidato únicos. Validación dirigida: 121 pruebas de
configuración, artefactos, verificación GE, resolvedor, CLI y continuidad
parcial aprobadas; Ruff, formato, Mypy en 10 módulos fuente y
`git diff --check` pasan. Esto conecta los artefactos con la ruta de evaluación,
pero no demuestra todavía la comparación experimental completa contra Morales
ni el ciclo LLaMEA de producción.

## Reanudación de evaluación final parcial

Se implementó `mohh evaluate final resume RUN_DIR --output-dir OUTPUT_DIR`.
El comando carga la configuración y evidencia persistidas, admite los
directorios de artefactos GE/LLaMEA y crea un run nuevo, sin alterar el origen.
Solo reutiliza celdas completas, identificadas por candidato, configuración del
evaluador, instancia, repetición y semilla. Cada celda incompleta se vuelve a
ejecutar completa con la semilla original; sus observaciones previas no se
mezclan con el intento nuevo. Los intentos y la procedencia quedan conservados,
y el run reanudado publica su propio estado y lineage. También se aceptan runs
legacy cuyo primer intento no registraba un número explícito, y runs parciales
sin observaciones capturadas.

La reanudación no continúa el estado interno del MOEA: una celda incompleta
comienza de nuevo con su semilla original. No se afirma equivalencia
experimental completa contra Morales.

| Comprobación | Resultado |
|---|---|
| Pruebas focalizadas de evaluación, CLI y lector de observaciones | PASS: 25 pruebas |
| CLI run/resume con run parcial real y ejecutor de sandbox determinista de prueba | PASS: 1 celda reintentada, 3 reutilizadas |
| Ruff check y formato en los módulos afectados | PASS |
| `mypy src/mohh` | PASS: 238 módulos fuente |
| `git diff --check` | PASS |

La prueba CLI ejercita la persistencia, resolución de artefactos, reanudación y
lineage; usa un doble determinista para el ejecutor aislado y no certifica
Bubblewrap. No se repitió la suite completa en este incremento. El roadmap
formal permanece en 0/26 incrementos aceptados: todavía faltan la comparación
integral con Morales y la ejecución de producción de GE/LLaMEA.

## GE: inválidos, duplicados y límites de reintento

En el commit oficial, `Rvd` rechaza mappings inválidos y fenotipos repetidos
durante la inicialización, con un límite de `population_size * 30` intentos.
Durante la generación, `hyperheuristic.py` rechaza hijos inválidos y fenotipos
que ya estaban en la población parental; no agrega los fenotipos de hijos
aceptados a ese conjunto, por lo que dos hermanos iguales pueden sobrevivir.
La comprobación funcional del operador ocurre después de esos filtros.

La implementación actual reproduce esas reglas si
`reject_duplicate_phenotypes=True`, y sus pruebas cubren el rechazo de inválidos,
duplicados parentales y duplicados entre hermanos. No reproduce todavía la
trayectoria: Morales muestrea codones con `random.randint` de Python y el ciclo
local usa `numpy.random.Generator`; además, Morales no limita los intentos de
offspring mientras que el código local falla explícitamente tras el límite
configurado. Los defaults locales (`population_size=6`, `genome_length=16`)
tampoco son los del original (`50`, `100`). Se conserva el límite local para
evitar un bucle sin progreso, pero esas diferencias deben permanecer visibles y
separadas del perfil de fidelidad hasta completar pruebas diferenciales.

## LLaMEA: fallos durante evaluación

Si el evaluador de una cohorte falla, `LLaMEAEvaluationError` conserva los IDs
afectados y el tipo de la causa, sin serializar mensajes potencialmente
sensibles. La búsqueda propaga el error sin producir scores ni decisiones de
aceptación; el último checkpoint completo conserva el incumbent válido. La
ejecución configurada publica estado `failed` con etapa `evaluation` e IDs, y no
crea un resultado de fitness. Los fallos MOEA no se reintentan automáticamente:
la política de recuperación queda pendiente de clasificar qué errores son
transitorios y de verificar los efectos parciales del evaluador.

# Validación actual — HEAD `2216cdb` (2026-12-05)

Se añadió un caso de uso de producción configurable para una búsqueda LLaMEA
local, expuesto mediante `mohh search llamea validate|run`. La configuración
JSON estricta permite cambiar proveedor, modelo, endpoint, parámetros,
instancias sintéticas, feedback, presupuestos y política de sandbox. Las
solicitudes y respuestas se guardan en un ledger asociado al run; el operador
inicial se persiste incluso si falla la composición del proveedor. El origen se
ejecuta únicamente en Bubblewrap. Se rechazaron URLs con credenciales, query o
fragmento y rutas de ledger que escapen del directorio del experimento. El
runner y sus límites de composición, contexto y persistencia están separados en
módulos distintos.

| Comprobación | Resultado |
|---|---|
| `uv run --locked pytest -q` | PASS: 1,471 aprobadas, 7 omitidas |
| `uv run --locked pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-20261205-current.json --cov-fail-under=0` | PASS pruebas; líneas 89.72% (9,757/10,522), ramas 80.78% (2,866/3,548) |
| `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run --locked pytest -q tests/integration/test_llamea_local_model.py` | PASS: 1 prueba con modelo local real y sandbox |
| `uv run --locked ruff check` sobre los módulos modificados | PASS |
| `uv run --locked ruff format --check src tests configs/validation` | PASS: 345 archivos |
| `uv run --locked mypy src/mohh` | PASS: 232 módulos fuente |
| `mohh search llamea validate configs/validation/llamea-local-experiment.json` | PASS; no contacta al proveedor |
| `git diff --check` | PASS |

El gate de cobertura no está satisfecho: faltan 0.28 puntos de líneas y 4.22
puntos de ramas. La ejecución LLaMEA probada es sintética, pequeña y de una
iteración; no demuestra calidad científica ni evaluación final. Los snapshots
persistidos todavía no ofrecen reanudación desde el caso de uso/CLI. La etiqueta
`train` no se valida contra un manifiesto confiable. Sigue pendiente probar la
trayectoria GE contra el oráculo Morales (RNG, inicialización, regeneración y
duplicados), y la evaluación final requiere cerrar compatibilidad del muestreo
inicial y la identidad de configuración a través de checkpoints. No se afirma
que el sistema esté completo.

# Evidencia de validación — commits `35fbe33`–`70cad3d`

Fecha: 2026-12-05. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Se conectó el ledger JSONL opcional a la configuración y composición de LLaMEA.
El smoke local ahora solicita código real a Ollama, lo valida y evalúa mediante
Bubblewrap; el código nunca se ejecuta en el proceso del MOEA. El adaptador
serializa lotes de cruces para evitar un arranque del sandbox por pareja y
deriva una semilla por cruce desde el RNG del MOEA. El protocolo y el adaptador
quedaron separados en módulos de 139 y 109 líneas. Las propuestas se conservan
como artefactos de fuente inertes, con hash de contenido, y se recuperan desde
checkpoints mediante un codec JSON explícito.

| Comprobación | Resultado |
|---|---|
| `uv run --locked pytest -q` | PASS: 1,420 aprobadas, 7 omitidas |
| Suite con cobertura de líneas y ramas | PASS pruebas: 1,420 aprobadas, 7 omitidas; cobertura combinada 89.62%; líneas cubiertas 9,329/10,071; ramas 80.74% (2,763/3,422) |
| `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run --locked pytest -q tests/integration/test_llamea_local_model.py` | PASS: generación local, ejecución aislada, MOEA/D, ledger durable y round-trip de checkpoint del candidato |
| Pruebas enfocadas de artefacto fuente y sandbox | PASS: 44 pruebas |
| `uv run --locked ruff check src/mohh tests` | PASS |
| `uv run --locked mypy src/mohh` | PASS: 226 módulos fuente |
| `git diff --check` | PASS |

La cobertura combinada y de ramas continúa bajo los objetivos de 90% y 85%.
La ejecución local caracteriza un modelo y una instancia sintética pequeña; no
demuestra calidad comparativa ni rendimiento a escala. Se agrupan cruces en un
proceso, pero falta medir el costo en búsquedas completas. El sandbox requiere
Bubblewrap disponible y su prueba de capacidad no es una certificación de
seguridad. La ruta de producción configurable para ejecutar búsquedas LLaMEA
completas, la persistencia de artefactos del operador en checkpoints y la
validación contra intentos adversariales siguen pendientes.

El código fue validado antes del push. Los artefactos locales de cobertura y
`.artifacts/` no forman parte de los commits.

## Snapshot histórico — HEAD `87f78319411f599411b609497a12ecd495a15503`

Fecha: 2026-12-05. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Este snapshot incorpora hashes de las poblaciones iniciales emparejadas,
operadores GE optativos con fórmulas del commit fijado de Morales y la
persistencia versionada de `variation_profile` (`ge-checkpoint-14`,
`ge-search-7`). Los checkpoints anteriores se migran explícitamente al perfil
`modern`. El perfil `morales-operator-distributions-v1` conserva fórmulas y
distribuciones de cruce/mutación; no reproduce el flujo RNG ni la trayectoria
completa del GE original.

| Comprobación | Resultado |
|---|---|
| `uv run --locked pytest -q` | PASS: 1,368 aprobadas, 7 omitidas |
| `uv run --locked pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-ge-profile-20261205-final.json --cov-fail-under=0` | PASS pruebas; cobertura combinada 89.79%; líneas 92.78% (9,012/9,713); ramas 80.97% (2,672/3,300). El gate combinado de 90% no se alcanza. |
| `uv run --locked ruff check src tests` | PASS |
| Ruff `format --check` para los archivos modificados | PASS |
| `uv run --locked mypy src/mohh` | PASS: 222 módulos fuente |
| `git diff --check` | PASS |
| Pruebas enfocadas de perfil GE, checkpoints y reanudación | PASS; incluidas en la suite completa |

La ejecución con cobertura desactiva solo el umbral automático para poder
registrar los datos después de corregir fixtures históricos. El resultado
numérico sigue por debajo del objetivo combinado de 90%; las ramas también
están por debajo del objetivo de 85%. No se ejecutaron aquí el proveedor LLM
local, el benchmark final completo ni la comparación diferencial de todos los
solvers. La captura múltiple de presupuestos reutiliza una ejecución y se hace
por fronteras de generación; no equivale a detenerse exactamente en cada
número nominal de evaluaciones.

Pendiente tras este snapshot: consolidar MOEAs evaluadores en un mismo marco
final sin mezclar la selección mediana entre configuraciones; comprobar
poblaciones y demás factores emparejados; ampliar pruebas de capturas para
NSGA-II y SMS-EMOA; demostrar fidelidad de trayectoria GE (RNG, inicialización,
validación y regeneración); integrar y ejecutar LLaMEA de extremo a extremo con
modelos locales pequeños y sandbox validado; cerrar persistencia de solicitudes
y respuestas; y completar los incrementos de evaluación, recuperación,
estadística, paralelismo y benchmarking del roadmap.

## Snapshot anterior — HEAD `646f78a096c0aab4ce48fdc7c25eb6db352b9da4`

Fecha: 2026-12-05. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Se añadieron planes inmutables de población inicial compartida, identificados
por contenido y vinculados a split, repetición, semilla, instancias MQAP y
configuración de muestreo. GE y LLaMEA pueden recibir el mismo plan a través de
un runner MOEA común. Antes de comenzar una evaluación se verifican todas las
instancias, matrices, permutaciones y tamaños poblacionales; después se compara
la población realmente observada con la planeada. El identificador del plan se
conserva en los resultados/checkpoints GE y LLaMEA. Los módulos de coordinación,
ejecución y validación quedan separados en 126, 59 y 82 líneas.

La etiqueta `train`/`synthetic` sigue siendo declarada por el llamador: este
cambio no la verifica contra un manifiesto confiable ni demuestra por sí solo
ausencia de fuga de datos. La política todavía no reproduce los flujos RNG ni
las reglas de regeneración/duplicados originales de GE.

| Comprobación | Resultado |
|---|---|
| `uv run --locked pytest -q` | PASS: 1,333 aprobadas, 7 omitidas |
| Ruff `check` y `format --check` sobre `src`, `scripts` y `tests` | PASS: 328 archivos |
| `uv run --locked mypy src/mohh` | PASS: 220 módulos fuente |
| `git diff --check` | PASS |
| Suite enfocada de población/GE/LLaMEA/permutation | PASS: 141 pruebas; repetida tras la refactorización: 90 pruebas |
| `uv run --locked pytest --cov=mohh --cov-branch --cov-report=json:coverage-current.json -q` | FAIL gate 90%: 1,333 aprobadas, 7 omitidas; 89.78% combinado; 8,808/9,493 líneas (92.78%) y 2,609/3,224 ramas (80.92%) |
| Smoke local Ollama `qwen2.5-coder:7b-instruct` + evaluación en dos instancias KC reservadas y cuatro marcos | PASS: 2 pruebas |
| Comparación diferencial del procesamiento final con Morales fijado `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` | PASS: 5 pruebas |

Un agente supervisor revisó el cambio y recomendó validar el plan completo
antes de ejecutar cualquier MOEA; esa prevalidación se incorporó al evaluador
compartido y se probó. La identidad de contenido del problema se calcula desde
las matrices efectivas de MQAP. La comparación diferencial cubre el
procesamiento de evaluación final, no genera solvers crudos equivalentes entre
repositorios. No se afirma equivalencia integral con Morales ni que el sistema
esté completo.

La auditoría de fidelidad GE contra el código original confirmó que RVD
rechaza mappings inválidos y fenotipos ya presentes, y que la generación
actual conserva la aceptación de hermanos duplicados de Morales. Se añadió
una regresión para fijar ese comportamiento. Siguen distintas las secuencias
RNG (un `numpy.random.Generator` compartido frente a streams Python/NumPy),
los operadores de variación, los parámetros predeterminados y el límite finito
de regeneración de descendientes. La validación funcional también puede
modificar los candidatos aceptados. GE no debe etiquetarse como reproducido
hasta implementar y comprobar un perfil de compatibilidad explícito.

El resumen persistido de GE usa `ge-run-6` e incorpora el identificador del
plan de población inicial; el verificador lo contrasta con el checkpoint y
conserva la lectura de esquemas anteriores. LLaMEA adjunta al siguiente prompt
la etapa y el tipo de un fallo de parsing/validación solo cuando la respuesta
fue recibida. El contexto se reconstruye después de interrupción y reanudación,
se restringe a identificadores ASCII cortos y no incluye valores de fitness con
feedback de ranking desactivado. Errores del proveedor no se presentan como
errores del código generado. El codec incrementa su esquema a 6 y prueba
lectura de schemas 3, 4 y 5, incluyendo presupuestos de reintento e historial de
fallos. La integración local y las cinco pruebas diferenciales se ejecutaron
otra vez después de estos cambios.

# Validación actual del HEAD `020c1aa61d90bc0b728c4d34db9a4caa26d18862`

Fecha: 2026-12-05. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.
Árbol de código limpio; permanecen artefactos de cobertura y `.artifacts/` sin
seguimiento que no forman parte del repositorio.

La validación se ejecutó después de los commits de snapshots iniciales LLaMEA,
sampler fijo compartido, preflight del sandbox y recuperación checkpointable de
fallos del proveedor LLM y correcciones de validación de evaluación final. Los
presupuestos finales se identifican como evaluaciones objetivo; su generación
de captura sigue la fórmula del callback del Morales fijado. Los validadores
ahora permiten checkpoints en generaciones distintas entre instancias y
detectan identidades de muestreo incompatibles dentro de tratamientos
emparejados. Los fallos del proveedor registran etapa, identidad de
solicitud, recepción de respuesta y política de reintento; el contador de
reintentos sobrevive a reanudación y los checkpoints previos siguen siendo
legibles. La suite completa no incluye los smokes locales por defecto; estos se
ejecutaron separadamente con `qwen2.5-coder:7b-instruct`. Bubblewrap ejecutó la sonda fija
`sandbox-ready-v1`; esto prueba disponibilidad en este host, no certifica todas
las propiedades de seguridad ni conecta operadores generados al evaluador.

| Comprobación | Resultado |
|---|---|
| `uv run --locked pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-schedule-final.json` | PASS: 1,290 aprobadas, 7 omitidas; líneas 90.01% (8,486/9,130), ramas 81.29% (2,499/3,074) |
| Gate de cobertura de líneas >=90% | PASS, por margen mínimo (0.011 puntos sobre el umbral) |
| Gate de cobertura de ramas >=85% | FAIL; faltan 3.71 puntos porcentuales |
| `uv run --locked ruff check src scripts tests` | PASS |
| `uv run --locked ruff format --check src scripts tests` | PASS: 323 archivos |
| `uv run --locked mypy src/mohh` | PASS: 216 módulos fuente |
| `MORALES_REFERENCE_ROOT=/tmp/mohh-morales-reference uv run --locked pytest -q tests/test_morales_final_differential.py` | PASS: 5 comparaciones contra el commit fijado `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` |
| Smokes locales LLaMEA y evaluación final con `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct` | PASS: 2 pruebas en 1.23 s; 1 iteración LLaMEA y evaluación reducida sobre dos instancias KC reservadas, 32 candidate-runs, cuatro marcos y 96 observaciones de presupuesto |
| Preflight Bubblewrap con `SandboxPolicy()` | PASS: `available=True`; se ejecutó únicamente la carga inocua fija |

Esto actualiza la evidencia del HEAD `020c1aa` con la corrida completa de 1,290
pruebas (7 omitidas), cobertura de líneas 90.01% (8,486/9,130) y ramas 81.29%
(2,499/3,074). El encabezado anterior de esta sección se conserva abajo como
registro histórico, no como evidencia del HEAD actual. La comparación
diferencial valida el procedimiento final sobre frentes sintéticos; no prueba
que los solvers generen frentes crudos idénticos entre repositorios. Tampoco
demuestra igualdad de una población planificada entre GE y LLaMEA, ejecución de
operadores generados en el sandbox ni persistencia append-only del ledger
completo de intentos LLM. Los errores de proveedor solo se normalizan cuando el
adaptador los expone como `LlmProviderError`; errores de programación y fallos
de identidad de replay continúan propagándose. Los smokes locales se informan
aparte y no se suman al conteo de la suite completa.

# Validación local — evaluación final parcial y procedencia (2026-12-05)

Árbol de trabajo sucio en `desarrollo/caracterizacion-01`, basado en
`02238e7`; la evidencia se ejecutó sobre el contenido que quedó en ese commit.
Se añadió configuración estricta y preflight de manifiesto/split/solvers/matriz,
muestreo reproducible emparejado o no emparejado, composición de candidatos y
MOEAs, y persistencia de frentes y soluciones por checkpoint antes de convertirlas
a observaciones. Las ejecuciones MOEA incompletas conservan sus observaciones y
estados faltantes, y se publican como `partial` sin producir marcos incompletos.
El manifiesto captura commit, árbol dirty, hash del código/lock y dependencias.
Se separaron contratos, parsing, setup, ejecución de celdas y publicación; el
orquestador se redujo de 257 a 95 líneas.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-audit-expanded-20261205.json` | PASS: 1,266 aprobadas, 7 omitidas; líneas 90.16% (8,308/8,929), ramas 81.51% (2,434/2,986) |
| Gate de líneas >=90% | PASS |
| Gate de ramas >=85% | FAIL; continúa pendiente |
| `uv run ruff check src tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 322 archivos |
| `uv run mypy src/mohh` | PASS: 215 módulos fuente |
| `git diff --check` | PASS |

Las pruebas de integración usan una instancia KC pequeña sintética, dos MOEAs,
dos checkpoints y los cuatro métodos declarados; no ejecutan una búsqueda GE ni
LLaMEA reales. La CLI valida el diseño, pero todavía no resuelve de forma segura
los artefactos generados GE/LLaMEA para ejecutar los cuatro marcos. El API
Python permite un resolver confiable inyectado. La política de muestreo de
población no ha demostrado equivalencia con Morales y queda identificada como
variante. El parser retiene observaciones de checkpoints disponibles y señala
presupuestos no capturados; el runner persiste resultados disponibles, publica
estado `partial` y no genera snapshots incompletos. El renderer predeterminado
entrega scores al prompt con feedback activo y omite el renderer con política
inactiva; falta verificar filtración indirecta y proveedores reales. Strong
priors no están implementados y la cooperación aún no tiene ledger histórico.
Esta evidencia no acepta el incremento completo ni demuestra equivalencia
científica de búsqueda.

# Validación del commit `33b273d5f6661926830e958b650f2545748e6dc3`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

La salida GE usa ahora el esquema `ge-run-2` e identifica Best/Middle/Worst
mediante los índices explícitos de la élite: `0`, `(elite_size - 1)//2` y
`elite_size - 1`; `elite_size` puede ser explícito o derivarse de población
menos descendientes, con un máximo de 15 si los descendientes llenan la población. El
verificador recalcula esos identificadores desde la población verificada y el
config efectivo. Se conserva lectura compatible de `ge-run-1`. El cálculo de
índices está centralizado y los módulos modificados permanecen bajo 150 líneas.

| Comprobación | Resultado |
|---|---|
| Pruebas dirigidas de GE, CLI y verificación de artefactos | PASS: 99 passed |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-ge-representatives-final-20261204.json` | PASS: 969 passed, 1 skipped; líneas 91.26% (5747/6121), ramas 83.35% (1692/2030) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 239 archivos |
| `uv run mypy` | PASS: 160 módulos fuente |
| `git diff --check` | PASS |
| Tamaño de módulos nuevos/modificados principales | 12–144 líneas |

Las pruebas incluyen selección de representantes con élite menor que la
población, rechazo de metadatos alterados y verificación de compatibilidad
`ge-run-1`. Esto no demuestra equivalencia del ciclo GE con el protocolo de
referencia. El skip de Bubblewrap persiste porque el entorno no permite iniciar
sus namespaces; el aislamiento ejecutable sigue sin validarse aquí.

# Validación del commit `d1565759837b82aac3523ea7b3abbce05a4c0960`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Los snapshots del ranking histórico ahora contienen por instancia una identidad
SHA-256 versionada del `ArchiveState` completo, incluidos frentes individuales,
consolidado y nadir. El checkpoint del evaluador conserva los archivos; el
snapshot los referencia por contenido, evitando duplicar matrices. Pruebas
comprueban que los candidatos históricos permanecen fuera de los ranks activos,
que su estado afecta la identidad del archivo y snapshot y que los resultados
multiinstancia mantienen ranks y fitness esperados. Esto mejora trazabilidad; no
constituye comparación diferencial con una referencia científica externa.

| Comprobación | Resultado |
|---|---|
| Pruebas de ranking, archivo, evaluador GE y LLaMEA | PASS: 108 passed |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-ranking-final-20261204.json` | PASS: 967 passed, 1 skipped; líneas 91.33% (5717/6085), ramas 83.45% (1684/2018) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 237 archivos |
| `uv run mypy` | PASS: 158 módulos fuente |
| `git diff --check` | PASS |
| Tamaño de `ranking/models.py` / `ranking/historical.py` | 136 / 134 líneas |

El único skip es la prueba de Bubblewrap, cuyo namespace no puede inicializarse
en este entorno. La equivalencia científica histórica y la ejecución segura en
el entorno objetivo siguen sin verificarse.

# Validación del commit `5fbe54334bdb0918cd1136b1bcfc2fbb62e72d24`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.
Entorno sincronizado con `uv sync --locked --group dev`.

Se separó la configuración GE y la validación/inmutabilización de snapshots
para reducir `search/ge/models.py` de 216 a 114 líneas, sin cambiar su API
pública. La caracterización estática ahora cuenta alternativas recursivas
directas e indirectas por separado y cuenta referencias repetidas en la matriz
de reproducción. Los análisis de ramificación y terminación rechazan referencias
indefinidas de forma consistente y declaran que su modelo teórico no representa
wrapping ni reutilización de codones del mapper. Esto no demuestra equivalencia
con el protocolo GE de referencia.

| Comprobación | Resultado |
|---|---|
| `uv sync --locked --group dev` | PASS |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-final-20261204.json` | PASS: 967 passed, 1 skipped; líneas 91.33% (5710/6078), ramas 83.45% (1684/2018) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 237 archivos |
| `uv run mypy` | PASS: 158 módulos fuente |
| `git diff --check` | PASS |
| `uv run python scripts/check_code_size.py src/mohh` | REVIEW: 11 módulos >150 líneas; se mantienen funciones y clases sobre el umbral de revisión |

El único skip continúa siendo la prueba de ejecución aislada con Bubblewrap:
el entorno no permite inicializar sus namespaces. El gate de ramas no se
alcanza. No se afirma validez empírica del modelo de ramificación ni equivalencia
científica del mapper. La inspección posterior del ranking activo/archivo
histórico permanece pendiente.

# Validación local y estado de ingeniería

## Validación del commit `bf43388ec3ca6ddf54bac9dfabb5034d95592218`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Los adaptadores MOEA ahora conservan la primera cohorte realmente evaluada por
pymoo junto con sus objetivos, mediante el callback del evaluador. La captura
no vuelve a evaluar soluciones ni usa el RNG; mantiene el callback instalado
por el algoritmo. Los resultados y observaciones copian sus arrays a respaldo
inmutable que no puede reactivarse como escribible. La persistencia valida cada
marco contra las observaciones de entrada antes de escribir artefactos. Se
separaron los contratos/configuración pymoo del módulo adaptador, que pasó de
204 a 106 líneas.

## Trabajo GE sin commit — población inicial compartida

El evaluador GE transporta desde `MoeaResult` y persiste una población inicial
por instancia dentro del contexto del evaluador, sin repetirla por candidato.
Los arrays son inmutables y su identidad SHA-256 incluye dtype, forma y bytes.
Antes de publicar resultados candidatos, se exige cobertura completa de las
instancias y coincidencia con los snapshots ya observados; ante una diferencia
el ledger permanece intacto. El estado del evaluador/checkpoint/protocolo pasó
a v7/v13/`ge-search-6`; `ge-run-5` se verifica con ese formato y los formatos
anteriores mantienen una ruta de verificación histórica.

Pruebas focalizadas: `uv run pytest -q tests/test_permutation_evaluation.py
tests/test_ge_historical_evaluator.py tests/test_checkpoints.py
tests/test_cli_ge.py tests/test_cli_ge_resume.py
tests/test_ge_result_validation_edges.py` — PASS: 138 pruebas. `uv run mypy`
— PASS: 186 módulos fuente. Ruff y formato en los archivos de alcance — PASS.
La suite completa se ejecutó, pero el árbol compartido falló en una prueba
durante la edición concurrente. El ciclo estático de imports y la expectativa
antigua de escala degenerada se corrigieron; la suite completa posterior pasó.

| Comprobación | Resultado |
|---|---|
| Pruebas focalizadas de captura, adaptadores y evaluación | PASS: 52 passed |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-integrity-final.json` | PASS: 1018 passed, 3 skipped; líneas 90.93% (6368/6798), ramas 82.47% (1821/2208) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 266 archivos |
| `uv run mypy` | PASS: 177 módulos fuente |
| `git diff --check` | PASS |
| Smoke E2E local `qwen2.5-coder:7b-instruct` | PASS: 2 instancias KC reales de test, 16 corridas, 384 evaluaciones objetivo, 4 marcos y 12 artefactos verificados |

La corrida de evidencia está localmente en
`.artifacts/final-evaluation-integrity-v3/`, experimento
`c24f037f99fb819c883570d4a76ff6424a05e14e504c9f8e11f21155536de872`. Los 16
registros conservan las ocho soluciones y objetivos iniciales y el tiempo
MOEA medido por reloj monotónico. La propuesta LLM fue `cycle_pair` y no se
aceptó; LLaMEA retuvo su incumbente inicial. El smoke cubre dos instancias y
presupuestos reducidos. No demuestra equivalencia del protocolo final ni
novedad del operador generado.

Una falla al observar el lote inicial queda aislada del callback del
algoritmo; los marcos sobre test exigen que la cohorte esté disponible. La
cobertura de ramas permanece bajo el umbral de 85%; no se ajustó el alcance de
cobertura para ocultarlo.

Los módulos nuevos/modificados relevantes miden: `arrays.py` 12 líneas,
`initial_population.py` 52, `moea/contracts.py` 118,
`moea/pymoo_adapter.py` 106, `moea/pymoo_contracts.py` 121,
`final_contracts.py` 87, `final_observation.py` 128,
`final_validation.py` 117 y `experiments/final_evaluation.py` 135. Los módulos
de contratos, observación y persistencia se mantienen bajo 150 líneas.

## Validación del commit `f86a922b6bc143fd23e015ac17b789c83c861207`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2,
uv 0.13.1, pytest 9.2.0, Ruff 0.17.6 y mypy 1.20.2.

Se implementó un flujo de smoke reducido y reproducible para GE, LLaMEA y
los cuatro marcos finales. GE y LLaMEA generan/seleccionan candidatos con
entrenamiento sintético; la evaluación usa dos instancias del split reservado
`mqap_original/test`, fijadas en un manifiesto con SHA-256. La configuración
declara el modelo Ollama, endpoint, parámetros, presupuesto, gramática, MOEA,
semillas y repeticiones. La carpeta de experimento se identifica por hash de
configuración y procedencia; los artefactos tienen índice verificable.

La salida final conserva frentes crudos por ejecución, métricas y semillas,
frentes consolidados crudos y normalizados, límites por perfil e instancia,
HV por repetición, frentes medianos crudos/normalizados, prompts/solicitudes,
intentos, respuestas, candidatos y estados. La evaluación permite ejecutar
un perfil individual o los cuatro perfiles definidos: `ge_vs_classics`,
`llamea_vs_classics`, `llamea_vs_ge` y `all`.

| Comprobación | Resultado |
|---|---|
| `uv sync --locked --group dev` | PASS |
| `uv run pytest --cov=mohh --cov-branch --cov-report=term --cov-report=json:coverage-current.json` | PASS: 1006 aprobadas, 3 omitidas; líneas 90.90% (6252/6676), ramas 82.47% (1793/2174) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 261 archivos |
| `uv run mypy` | PASS: 173 módulos fuente |
| `git diff --check` | PASS |
| `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run pytest -q tests/integration/test_final_evaluation_real.py tests/integration/test_llamea_local_model.py` | PASS: 3 pruebas; modelo local, sin API de pago |
| Ejecución E2E persistida sobre test real | PASS: 2 instancias, 16 corridas de candidatos, 384 evaluaciones objetivo, 4 perfiles, 24 frentes medianos y 12 artefactos verificados |

La corrida persistida está localmente en `.artifacts/final-evaluation-current/`
bajo el `experiment_id` `3f48eb1821cefeacc5ab386ce9993059435dc58a1c74efa2d9db6ee891d4734b`.
El modelo propuso el operador inicial CX; la propuesta no fue aceptada y la
salida LLaMEA evaluada en test fue su incumbente inicial. La ejecución prueba
el ciclo de proveedor, evaluación y selección con Ollama; no demuestra que el
modelo haya producido un operador nuevo ni que un operador novedoso haya sido
seleccionado.

El smoke no es la implementación completa del protocolo final de referencia:
no conserva poblaciones MOEA iniciales ni desglosa tiempos de carga, setup y
solución. La escala degenerada se rechaza explícitamente; esa política no se
declara equivalente al comportamiento numérico de la referencia. No se afirma
equivalencia científica, superioridad de candidatos, ni aceptación del
incremento 19.

Medición de tamaño con `scripts/check_code_size.py src/mohh`: los módulos
nuevos/modificados de evaluación final, almacenamiento, proveedor local y
configuración se mantienen por debajo de 150 líneas. En el paquete completo
persisten 11 módulos sobre 150 líneas, 48 funciones sobre 30 líneas y 5 clases
sobre 100 líneas; se registran para revisión por cohesión, sin fragmentación
automática.

## Validación del commit `4a4cc04d8156eeb49ed6212abc96a6275408e497`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Se añadió una prueba vertical del proveedor mock de LLaMEA: el proveedor
propone `ox` desde el registro confiable, el evaluador ejecuta MOEA/D sobre un
mQAP sintético y el evaluador compartido publica/rankea la cohorte padre-hijo.
Se verifican la solicitud, el candidato, el snapshot y las evaluaciones
objetivo. No se realizó consulta a un servicio LLM ni se ejecutó código
generado.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-llamea-e2e-20261204.json -q` | PASS: 963 passed, 1 skipped; líneas 91.20%; ramas 83.25% (1675/2012) |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 234 archivos |
| `uv run mypy` | PASS: 155 módulos fuente |
| `git diff --check` | PASS |

El gate de cobertura de ramas de 85% continúa pendiente. El único skip es la
prueba de Bubblewrap cuya inicialización de namespaces no está disponible en
este entorno.

## Validación del commit `7e4ea588912d2da01fbfa31ce13aafd7181ab60f`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Los eventos de mapeo ahora pueden incluir `mapping_id`, `grammar_id`, una
huella de la gramática parseada, identidad de genotipo y de fenotipo, además
de la alternativa y producción seleccionadas. Se comparó el resultado con
observador contra el resultado sin observador. El mapper se separó en módulos
cohesivos: `mapper.py` 80 líneas, `mapping_engine.py` 148,
`mapping_identity.py` 44 y `observability.py` 35. Esto instrumenta identidad y
decisiones observables; no constituye equivalencia con el mapper de referencia.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term` | PASS: 962 passed, 1 skipped; líneas 91.20%; ramas 83.25% (1675/2012) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 234 archivos |
| `uv run mypy` | PASS: 155 módulos fuente |
| `git diff --check` | PASS |

El skip de Bubblewrap persiste porque el namespace no puede inicializarse en
este entorno.

## Validación del commit `6f69646fa1f384ee8a18a0997307e064130a9edf`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

Se cierra un caso incompleto de recuperación: el generador LLM ya no puede
emitir un snapshot reanudable si falta `configuration_id`. Las ejecuciones
directas sin checkpoint siguen permitidas; los flujos LLaMEA que capturan
estado deben declarar la identidad de plantilla/configuración. Pruebas
focalizadas: 79 pasaron.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term` | PASS: 961 passed, 1 skipped; líneas 91.15%; ramas 83.18% (1667/2004) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 232 archivos |
| `uv run mypy` | PASS: 153 módulos fuente |
| `git diff --check` | PASS |

## Validación del commit `a4830b7460f626356888f5a9437629fc381f27bd`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2.

LLaMEA valida ahora que el feedback de ranking corresponda al snapshot activo
del evaluador, que incluya al incumbent y que sus valores existan y coincidan
con los del snapshot. Se cubrieron el flujo integrado con contexto obsoleto y
las validaciones positivas y negativas del contrato. Esto verifica procedencia
del feedback, no resuelve las políticas científicas pendientes de aceptación,
empates o fallos.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term` | PASS: 960 passed, 1 skipped; líneas 91.14%; ramas 83.17% (1665/2002) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 232 archivos |
| `uv run mypy` | PASS: 153 módulos fuente |
| `git diff --check` | PASS |

## Validación del commit `822d894dd57874ee634a8ea95d01d9011a17f752`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2;
entorno sincronizado con `uv sync --locked --group dev` antes de los cambios.

El checkpoint del generador LLM ahora almacena la identidad declarada de la
configuración y los parámetros efectivos de generación. La restauración exige
que ambos coincidan con la instancia destino antes de modificar el proveedor.
Las pruebas cubren cambios incompatibles de plantilla/configuración y
parámetros, preservación del cursor ante rechazo, solicitud con parámetros y
reanudación mediante replay. La identidad de configuración la proporciona la
aplicación; no es un hash automático de callbacks opacos, por lo que la
procedencia del renderer/parser debe incluirse en ese identificador.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term` | PASS: 958 passed, 1 skipped; líneas 91.12%; ramas 83.10% (1657/1994) |
| Gate de líneas, mínimo 90% | PASS |
| Gate de ramas, mínimo 85% | FAIL; continúa pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 232 archivos |
| `uv run mypy` | PASS: 153 módulos fuente |
| `git diff --check` | PASS |

El único skip de la suite corresponde a ejecución aislada con Bubblewrap, cuyo
namespace no pudo inicializarse en este entorno. No es evidencia de sandbox
validado. `src/mohh/search/llamea/provider.py` tiene 138 líneas; esto no
resuelve la deuda general de módulos y funciones extensos ni el gate de ramas.

## Validación del commit `e81b48b`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2;
uv 0.13.1; Ruff 0.17.6; mypy 1.20.2; pytest 9.2.0. Entorno preparado con
`uv sync --locked --group dev`.

| Comprobación | Resultado |
|---|---|
| Suite con cobertura de ramas | PASS: 955 passed, 1 skipped; líneas 91.13%, ramas 83.12% (1654/1990) |
| Gate de líneas, mínimo 90% | PASS: 91.13% |
| Gate de ramas, mínimo 85% | FAIL: 83.12% |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 232 archivos |
| `uv run mypy` | PASS: 153 archivos fuente |
| `git diff --check` | PASS |
| `scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos >150 líneas, 43 funciones >30 líneas y 5 clases >100 líneas |
| Lizard 1.22.1 | 10,194 NLOC; CCN promedio 4.5; 18 advertencias de funciones con CCN alta |

La captura de stdout/stderr del sandbox ahora usa archivos temporales y el
proceso hijo tiene un límite `RLIMIT_FSIZE`; la salida se inspecciona con un
límite antes de leerla en memoria. Las pruebas unitarias confirman el rechazo
de exceso de salida y la aplicación del límite. La prueba de ejecución real
con Bubblewrap se omitió porque este entorno no permite inicializar sus
namespaces. Por ello, no se declara validado el aislamiento efectivo de este
backend en el entorno objetivo.

## Validación del commit `095366c`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Python 3.12.2;
uv 0.13.1; Ruff 0.17.6; mypy 1.20.2; pytest 9.2.0. Entorno preparado con
`uv sync --locked --group dev`.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q` | PASS: 953 passed, 1 skipped |
| `uv run pytest --cov=mohh --cov-branch --cov-report=term --cov-report=json:/tmp/llm-mohh-coverage-final-20261204.json` | PASS: 953 passed, 1 skipped; líneas 91.06%, ramas 83.10% |
| Gate de líneas, mínimo 90% | PASS: 91.06% |
| Gate de ramas, mínimo 85% | FAIL: 83.10% (1652/1988) |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 231 archivos |
| `uv run mypy` | PASS: 152 archivos fuente |
| `git diff --check` | PASS |
| `scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos >150 líneas, 43 funciones >30 líneas y 5 clases >100 líneas |
| Lizard 1.22.1 | 10,158 NLOC; CCN promedio 4.5; 18 advertencias de funciones con CCN alta |

Se agregó ejecución GE configurable desde CLI, verificación de artefactos y
reanudación desde el último checkpoint válido hacia el presupuesto persistido.
La reanudación publica una corrida nueva y conserva intacta la corrida fuente.
Las pruebas cubren la interfaz CLI/API, continuidad de generaciones, contenido
alterado y rutas simbólicas. El smoke usa una instancia sintética propia; no
verifica el split KC 80/20 ni demuestra equivalencia con un protocolo externo.

El proveedor replay ahora valida la identidad efectiva y el orden de las
solicitudes, y liga el checkpoint a la identidad del corpus, incluidos los
metadatos de costos. Los costos desconocidos se distinguen de costos cero. El
análisis de componentes gramaticales cíclicas usa recorridos iterativos y una
prueba con 1,500 símbolos; esta mejora es una prueba de robustez computacional,
no una validación de equivalencia científica.

Se amplió la validación estructural de checkpoints, corridas y configuraciones,
se rechazaron matrices MQAP que pudieran desbordar la representación entera y
se agregaron pruebas para mantener separados el archivo histórico y la cohorte
activa del ranking. La autenticidad de los artefactos no se deduce de sus
checksums. La cobertura de ramas y los módulos/clases/funciones sobre umbral
siguen siendo deuda de ingeniería visible.

Como verificación funcional reducida posterior al commit, los comandos
`mohh search ge validate`, `mohh search ge run` y `mohh search ge verify`
ejecutaron y verificaron `configs/ge-smoke.json`: mQAP sintético
de 3 variables, 2 objetivos, MOEA/D, semilla 42, población GE 4, longitud de
genoma 8 y 2 generaciones GE/MOEA. También se ejecutó una iteración LLaMEA por
API con proveedor local mock, una propuesta `ox` de la lista de operadores
confiables, evaluación de cohorte compartida y MOEA/D de 2 generaciones. El
resultado tuvo un request mock, 8 evaluaciones objetivo y seleccionó `ox`.
Este smoke prueba la integración API bajo datos sintéticos; LLaMEA todavía no
tiene un caso de uso CLI persistido en este incremento y estos resultados no
demuestran calidad ni equivalencia científica.

## Validación del commit `196194d`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`. Entorno: Python
3.12.2; dependencias de `uv.lock`.

| Comprobación | Resultado |
|---|---|
| Suite con cobertura de ramas | PASS: 787 passed, 1 skipped; líneas 90.52%, ramas 82.49% (1475/1788) |
| Gate de ramas, mínimo 85% | FAIL: 82.49% |
| Ruff check y formato | PASS: 204 archivos formateados |
| Mypy | PASS: 136 archivos fuente |
| `git diff --check` | PASS |
| Tamaño de código | REVIEW: 14 módulos >150 líneas, 42 funciones >30 líneas y 3 clases >100 líneas |
| Lizard 1.22.1, CCN >10 | 8.808 NLOC, 553 funciones, CCN media 4.7, 50 advertencias |

Se incorporó `run_configured_ge`, una composición de búsqueda GE con ranking
histórico compartido y selección del MOEA por registro. Cuatro pruebas
ejecutaron MOEA/D, NSGA-II y SMS-EMOA con una gramática y un problema mQAP
sintéticos de bajo presupuesto; una prueba adicional rechaza un contexto
incompatible. El snapshot se identifica como `selection_ranking` porque refleja
la cohorte padre-hijo utilizada para el reemplazo, que puede incluir candidatos
que no sobreviven. Esto prueba integración API bajo estas configuraciones; no
es una búsqueda CLI persistida, una evaluación del split 80/20, ni evidencia de
calidad o equivalencia con un protocolo de referencia.

Las refactorizaciones de `analysis/report.py` y
`grammar/mapping_support.py` redujeron complejidad local sin alterar el formato
del reporte ni el orden de validación del mapper. La primera pasó de CCN 15 a
2 en `build_report`; `MappingResult.__post_init__` dejó de superar CCN 10. El
conteo de funciones >30 líneas bajó de 43 a 42. Los 50 avisos ciclomáticos y
los módulos/clases sobre umbral siguen necesitando revisión por cohesión. La
complejidad cognitiva, duplicación actual, fan-in/fan-out y ciclos siguen sin
medirse con herramientas fijadas.

## Validación del commit `75f7427`

Fecha: 2026-12-04. Python 3.12.2. Cobertura guardada temporalmente fuera del
repositorio.

| Comprobación | Resultado |
|---|---|
| Suite con cobertura de ramas | PASS: 779 passed, 1 skipped; líneas 90.41%, ramas 82.38% |
| Gate de ramas, mínimo 85% | FAIL: 82.38% |
| Ruff check y formato | PASS: 204 archivos formateados |
| Mypy | PASS: 135 archivos fuente |
| `git diff --check` | PASS |
| Revisión de tamaño | REVIEW: 14 módulos, 43 funciones y 3 clases sobre umbral |

LLaMEA registra identidad de contenido para cada snapshot de ranking. En la
primera propuesta de una búsqueda, el feedback se marca como no disponible por
`no_comparable_cohort`; evita transmitir el rank 1 trivial de evaluar un
candidato aislado. Después, padre y propuesta se evalúan en una cohorte común.
El checkpoint versionó el campo de motivo. Las pruebas cubren primer feedback,
snapshot distinto, proveedor y replay. Esta decisión de información se registra
por evento; no constituye equivalencia con un protocolo externo.

## Validación del commit `3bb77b1`

Fecha: 2026-12-04. Python 3.12.2. Cobertura JSON escrita en `/tmp` para no
alterar artefactos locales del repositorio.

| Comprobación | Resultado |
|---|---|
| Suite con cobertura de ramas | PASS: 778 passed, 1 skipped; líneas 90.38%, ramas 82.32% |
| Gate de ramas, mínimo 85% | FAIL: 82.32% |
| Ruff check y formato | PASS: 204 archivos formateados |
| Mypy | PASS: 135 archivos fuente |
| `git diff --check` | PASS |
| Revisión de tamaño | REVIEW: 14 módulos, 41 funciones y 3 clases sobre umbral |

Los archivos históricos ahora se identifican mediante todas las condiciones
de evaluación: identidad contextual, conjunto y orden de instancias, MOEA,
semilla y presupuesto. `rank_archives` rechaza archivos de otro contexto antes
de calcular HV o posiciones. Se versionaron los esquemas internos de estado GE
y del ledger LLaMEA; checkpoints con el esquema previo se rechazan en vez de
reinterpretar sus identidades antiguas. Las pruebas negativas varían contexto,
semilla, MOEA y presupuesto. Esto evita mezclar evidencia incompatible; no
demuestra equivalencia del protocolo de ranking con una referencia externa.

## Validación del commit `cd7284d`

Fecha: 2026-12-04. Python 3.12.2. Cobertura calculada desde el árbol de trabajo
correspondiente a este commit y escrita fuera del repositorio.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term` | PASS: 774 passed, 1 skipped; líneas 90.39%, ramas 82.33% |
| Gate de ramas, mínimo 85% | FAIL: 82.33% |
| Ruff check | PASS |
| Ruff format check | PASS: 204 archivos |
| Mypy | PASS: 135 archivos fuente |
| `scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos, 41 funciones y 3 clases sobre umbral |

Se extrajo la lógica de muestreo y random walk de `run_grammar_command` a
helpers por caso de uso. La función dejó de exceder el umbral de 30 líneas;
no se cambió la semántica de generación. La suite de CLI grammar pasa (7
pruebas). La deuda global de complejidad y el gate de ramas permanecen abiertos.

## Evidencia de trabajo actual — random walk persistible

Fecha: 2026-12-04. Validación sobre el árbol de trabajo derivado de `2ca8823`.

La CLI `grammar random-walk` ahora produce un objeto JSON versionado con la
identidad efectiva de la gramática, semilla, genotipo inicial, pasos y
observaciones; `--output` persiste el mismo objeto mediante escritura sin
sobrescritura. La prueba de regresión verifica repetibilidad, esquema y
persistencia. No se cambia la dinámica del random walk.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q` | PASS: 774 passed, 1 skipped |
| `uv run pytest -q tests/test_cli_grammar.py` | PASS: 7 passed |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `git diff --check` | PASS |

La cobertura no se recalculó para este cambio; el último dato medido continúa
siendo 90.37% de líneas y 82.31% de ramas en `066c6c6`, con el gate de ramas
de 85% pendiente. El último inventario de tamaño registrado encontró 13
módulos, 42 funciones y 3 clases sobre sus umbrales de revisión; se requiere
una nueva medición global antes de actualizar esas cifras.

## Validación del commit `963f484`

Fecha: 2026-12-04. Python 3.12.2.

| Comprobación | Resultado |
|---|---|
| Suite con cobertura de ramas | PASS: 773 passed, 1 skipped; líneas 90.37%, ramas 82.31% |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `git diff --check` | PASS |

La distribución exacta inducida por `codon % alternatives` ahora se calcula
con cociente y residuo, en O(alternativas), sin iterar por todo el dominio de
codones. Pruebas comparan el resultado con enumeración exhaustiva para
dominios pequeños y verifican los conteos exactos con `codon_values=2**32`.
El gate de cobertura de ramas continúa pendiente.

## Validación del commit `01e7f32`

Fecha: 2026-12-04. Python 3.12.2; instalación con dependencias bloqueadas.

| Comprobación | Resultado |
|---|---|
| Suite con cobertura de ramas | PASS: 771 passed, 1 skipped; líneas 90.37%, ramas 82.31% |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `git diff --check` | PASS |

La caracterización gramatical ahora distingue componentes recursivas
completamente productivas, no productivas y parcialmente productivas. La
prueba construye una componente mixta mediante una referencia indefinida y
comprueba que no se confunda con los otros dos estados. El análisis de
recursividad indirecta y la detección de símbolos BNF se concentran con las
funciones de grafo; `grammar.py` queda en 139 líneas y `grammar_graph.py` en
59. La cobertura de ramas continúa debajo del objetivo de 85%.

## Validación del commit `066c6c6`

Fecha: 2026-12-04. Python 3.12.2; dependencias con lockfile.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term --cov-report=json:coverage.json` | PASS: 770 passed, 1 skipped; líneas 90.37%, ramas 82.31% |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `uv run python scripts/check_branch_coverage.py coverage.json --minimum 85` | FAIL esperado: ramas 82.31%, bajo el gate de 85% |
| `git diff --check` | PASS |

Las pruebas MOEA/D ejercitan límites inválidos de particiones, vecinos y
generaciones, además de comprobar que K=3 con una partición genera tres
direcciones y rechaza cuatro vecinos antes de iniciar el algoritmo. La prueba
reduce el riesgo de confundir particiones con población efectiva. El gate
global de ramas no se considera satisfecho.

## Validación del commit `fc799bb66c7bf841ff4e9118f3ba0db46724b16d`

Fecha: 2026-12-04. Python 3.12.2; instalación `uv sync --locked --group dev`.

| Comprobación | Resultado |
|---|---|
| Suite completa | PASS: 766 passed, 1 skipped |
| Cobertura líneas / ramas | 90.25% / 82.09%; gate de ramas 85% pendiente |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `git diff --check` | PASS |

La gramática de prueba `tests/fixtures/grammars/synthetic_composition_v1.bnf`
es un artefacto sintético propio, no la gramática de un protocolo publicado.
SHA-256 del BNF: `b958611e9dbdd5ed08c30b8f3fcf0b8414ff9626ba0248115121e8d2b6729d2f`;
identidad efectiva calculada por el sistema: `b40f4f2329862ca9f677264af58abf72f32031e9d93916541129550ffa18dd0a`.
La prueba carga el recurso desde archivo para el smoke GE y verifica que la
CLI de caracterización puede muestrearlo y persistirlo sin cambios del mapper.

Corrida reducida: 64 genotipos, longitud 4, semilla 42; 64/64 mapeos válidos,
64 genotipos únicos y 9 fenotipos únicos. Cada mapeo usó 3 codones, tuvo
profundidad 2, 5 nodos y cero wraps. Se conserva observación por observación
en `.artifacts/grammar-sampling/composition-v1.json` (local, no versionado).
La cardinalidad de 9 corresponde a las dos elecciones independientes de tres
primitivas de esta gramática sintética; no es cobertura del espacio de GE en
general ni evidencia de adecuación científica.

## Validación del commit `b934f13`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`.
Entorno: Python 3.12.2, `uv.lock`.

| Comprobación | Resultado |
|---|---|
| `uv run pytest --cov=mohh --cov-branch --cov-report=term --cov-report=json:coverage.json` | PASS: 765 passed, 1 skipped; líneas 90.23%, ramas 82.03% |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `git diff --check` | PASS |
| `uv run python scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos >150 líneas, 42 funciones >30 líneas y 3 clases >100 líneas |

GE mantiene el contador compatible `evaluations`/`candidate_evaluations`
para entradas entregadas al evaluador y expone `objective_evaluations`
separadamente cuando el evaluador aporta ese contador. Para callbacks genéricos
sin esa información se conserva `None`; no se interpreta como cero. La prueba
vertical confirma diez entradas de candidato frente a doce evaluaciones
objetivo MOEA en la configuración reducida.

La revisión de la representación SVG corrigió el texto «Morales: nadir · HV ·
rangos» por «Referencia: punto · HV · rangos», acorde al diagrama fuente y sin
atribuir el indicador hipervolumen a un autor. Las menciones históricas a una
persona deben referirse únicamente a artefactos y procedimientos concretos
verificados, no a indicadores generales.

La suite y las comprobaciones de tipos/estilo pasan. La cobertura de ramas está
2.97 puntos porcentuales debajo de la meta de 85%. Las alertas de tamaño siguen
abiertas y requieren revisión por responsabilidad, no división mecánica.

## Búsquedas reducidas ejecutadas sobre `6a82da5`

Fecha: 2026-12-04. Entorno: Python 3.12.2, dependencias del lockfile.

Se ejecutaron y verificaron tres corridas clásicas independientes por CLI:

```text
uv run mohh demo --operator cx --seed 42 --output-dir .artifacts/reduced-classical/cx
uv run mohh demo --operator pmx --seed 42 --output-dir .artifacts/reduced-classical/pmx
uv run mohh demo --operator ox --seed 42 --output-dir .artifacts/reduced-classical/ox
```

Cada manifiesto pasó `uv run mohh verify <manifest>`. La configuración pidió
tres generaciones; el campo legado `generations` registró el contador interno
de pymoo como cuatro y las evaluaciones objetivo como doce. La configuración
efectiva permite identificar el presupuesto pedido, pero el manifiesto demo
no expone por separado `completed_generations`; no usar esta salida como
comparación de presupuesto hasta completar ese contrato.

También se ejecutó MOEA/D con tres objetivos, `partitions=1`, dos vecinos,
dos generaciones solicitadas, semilla 42 y operadores CX, PMX y OX. En las
tres corridas el tamaño efectivo fue tres, se completaron dos generaciones,
se registraron seis evaluaciones objetivo y el frente tuvo forma `(3, 3)`.
Cada artefacto `moea-result-1` pasó `verify_result`. Los artefactos están bajo
`.artifacts/reduced-three-objective/` y son sintéticos; no están versionados.

Como smoke de caracterización semántica se ejecutó `mohh operator characterize`
para CX, PMX y OX con `--repetitions 5 --seed 42`. Cada resultado cubre cuatro
parejas del banco determinista `small_parent_bank()` y 20 llamadas (40
descendientes). Todos los descendientes fueron permutaciones válidas. En este
banco, las salidas únicas fueron CX 4, PMX 12 y OX 16; los descendientes
idénticos a un padre fueron 30, 14 y 20, respectivamente. Son observaciones
descriptivas de un banco pequeño y no estimaciones generalizables de calidad.
Los JSON están en `.artifacts/operator-characterization/` y no se versionan.

Las corridas comprueban que estas rutas se pueden ejecutar con presupuestos
pequeños. No constituyen comparación de calidad, análisis estadístico ni
validación contra un protocolo externo.

## Validación del commit `66e14d86b445c28a807bc80833270b2871bb9fdb`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`.
Entorno: Python 3.12.2; dependencias bloqueadas mediante `uv.lock`.

| Comprobación | Resultado |
|---|---|
| `uv sync --locked --group dev` | PASS |
| `uv run pytest -q` | PASS: 764 passed, 1 skipped |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `uv run pytest --cov=mohh --cov-branch --cov-report=term --cov-report=json:coverage.json` | PASS líneas: 90.24%; ramas: 82.03%; gate de ramas de 85% pendiente |
| `uv run python scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos >150 líneas, 42 funciones >30 líneas y 3 clases >100 líneas |
| `git diff --check` | PASS |

Se añadieron dos pruebas de integración reducidas. La primera ejecuta una
búsqueda GE de dos generaciones con población dos; cada evaluación usa
MOEA/D real con una generación y semilla fija. Compara ejecución continua con
checkpoint JSON y reanudación, incluidos resultados, ranking, archivo
histórico y llamadas al operador. La segunda ejecuta LLaMEA con dos respuestas
de replay enlazadas a solicitudes y hashes de prompt, evaluador de cohorte y
MOEA/D real; compara la ejecución continua con la reanudada y comprueba que
coincidan estado del ranking y contador de evaluaciones objetivo.

Son smoke tests sintéticos de bajo presupuesto para verificar composición y
recuperación. No miden calidad comparativa, no usan instancias externas y no
demuestran equivalencia con protocolos científicos de referencia. No hubo
llamadas a servicios LLM. La suite completa es exitosa; la meta de cobertura
de ramas no se alcanza. Los hallazgos de tamaño son asuntos de revisión, no
una razón para dividir módulos de forma mecánica.

## Validación del commit `8f7f5fbd13f40b0e473088d51159845df049c3e4`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`.
Entorno: Python 3.12.2; dependencias verificadas con `uv sync --locked --group dev`.

| Comprobación | Resultado |
|---|---|
| `uv sync --locked --group dev` | PASS |
| `uv run pytest -q` | PASS: 762 passed, 1 skipped |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 204 archivos |
| `uv run mypy` | PASS: 135 archivos fuente |
| `uv run pytest --cov=mohh --cov-branch --cov-report=json:coverage.json --cov-report=term` | PASS líneas: 90.12%; ramas: 81.80% (objetivo de 85% pendiente) |
| `git diff --check` | PASS |
| `uv run python scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos >150 líneas, 42 funciones >30 líneas y 3 clases >100 líneas; los módulos nuevos de checkpoint/LLaMEA cumplen el límite de 150 líneas |

Este incremento completa checkpoints JSON para LLaMEA en límites de iteración.
El estado conserva la cohorte evaluada, las trazas de propuestas/aceptación,
el estado del evaluador histórico y el contador acumulado de evaluaciones
objetivo. `LlmProposalGenerator` conserva el ordinal de solicitudes; cuando
usa `ReplayProvider`, también restaura el cursor y valida el hash del corpus de
respuestas. Se añadieron pruebas de equivalencia entre ejecución continua y
reanudada con resultados controlados del runner, además de reanudación mediante
checkpoint JSON con replay serializado. Una prueba distinta integra el
evaluador con MOEA/D real, pero no verifica reanudación del MOEA.

La reanudación de llamadas a proveedores remotos no ofrece semántica exactly-
once: una interrupción después de que el servicio procese una solicitud pero
antes de publicar el checkpoint puede repetir la consulta y su costo. Los
registros de intentos remotos requieren persistencia/eventos adicionales.
La cobertura de ramas permanece bajo el gate y no se considera aprobada. No se
demostró equivalencia con protocolos científicos externos ni se ejecutaron
consultas LLM pagadas.

## Validación del commit `052f57d`

Fecha: 2026-12-04. Rama: `desarrollo/caracterizacion-01`.
Entorno: Python 3.12.2; dependencias bloqueadas con `uv.lock`.

| Comprobación | Resultado |
|---|---|
| `uv sync --locked --group dev` | PASS |
| `uv run pytest -q` | PASS: 726 passed, 1 skipped |
| `uv run pytest --cov=mohh --cov-branch --cov-report=term-missing` | PASS líneas: 91.22%; ramas: 83.83% (gate de 85% pendiente) |
| `uv run ruff check src tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 193 archivos |
| `uv run mypy` | PASS: 124 archivos fuente |
| `git diff --check` | PASS |
| `uv run python scripts/check_code_size.py src/mohh` | REVIEW: 13 módulos >150 líneas; 37 definiciones >30 líneas; un tipo >100 líneas |

Este commit separa la cohorte activa del archivo histórico en el ranking:
los candidatos históricos siguen aportando al nadir, pero no reciben posición
si no pertenecen a la cohorte solicitada. El ciclo GE entrega padres e hijos al
evaluador en una misma cohorte antes del reemplazo; el estado del checkpoint
preserva el contexto de ranking de esa decisión. LLaMEA exige evaluación de
cohorte tanto para el incumbent inicial como para comparar incumbent y propuesta.

La prueba completa incluye flujos reducidos unitarios y de integración. No se
ejecutó un experimento de búsqueda independiente por CLI en este commit ni se
demostró equivalencia con las referencias científicas congeladas. La
evaluación histórica persistente compartida con LLaMEA y la dinámica GE completa
siguen pendientes.

## Validación del commit previo `7175ee6`

Fecha: 2026-12-04. Commit de implementación evaluado: `7175ee6`.
Entorno: Python 3.12.2, `uv.lock`, instalación mediante
`uv sync --locked --group dev`.

| Comprobación | Resultado |
|---|---|
| Instalación (`uv sync --locked --group dev`) | PASS |
| Suite (`uv run pytest -q`) | PASS: 724 passed, 1 skipped |
| Cobertura líneas, ramas (`uv run pytest --cov=mohh --cov-branch --cov-report=json:coverage.json -q`) | MEASURED: 91.26% líneas; 83.88% ramas; gate de ramas PENDING |
| Ruff (`uv run ruff check src scripts tests`) | PASS |
| Formato (`uv run ruff format --check src scripts tests`) | PASS: 193 archivos |
| Mypy (`uv run mypy`) | PASS: 124 archivos fuente |
| Diff (`git diff --check`) | PASS |
| Tamaño (`uv run python scripts/check_code_size.py src/mohh`) | REVIEW: 13 módulos >150 líneas; 37 definiciones >30 líneas; un tipo >100 líneas |

La cobertura de ramas está debajo de la meta de 85%; no se presenta como
aprobada. Los tamaños se reportan como oportunidades de revisión, no se
resuelven mediante exclusiones. La suite incluye una prueba de equivalencia
entre ejecución GE continua y reanudada; no representa equivalencia con el
protocolo científico histórico. El replay LLM verifica identidad, hash efectivo,
parámetros y secuencia; registra por separado los intentos de una solicitud
repetida. Los checkpoints `ge-checkpoint-8` conservan archivos por instancia,
identidades y genomas, además de conteos de evaluación por candidato; al
restaurar, se comprueban la cohorte y la suma de conteos.

## Evidencia histórica

Las entradas siguientes corresponden a commits anteriores y se conservan como
historial; no son resultados del commit `7175ee6`.

Fecha de ejecución: 2026-12-04. Commit evaluado: `e32b2eb`.
Entorno reproducible: Python 3.12.2, `uv.lock`, instalación mediante
`uv sync --locked --group dev`.

## Evidencia ejecutada

| Comprobación | Resultado |
|---|---|
| Instalación bloqueada (`uv sync --locked --group dev`) | PASS |
| Suite reproducible (`uv run pytest -q`) | PASS: 711 tests, 1 skipped |
| Ruff (`uv run ruff check src scripts tests`) | PASS |
| Ruff format (`uv run ruff format --check src scripts tests`) | PASS |
| Mypy (`uv run mypy`) | PASS: 120 source files |
| Smoke CX | PASS; 3 generaciones, 12 evaluaciones |
| Integración PMX | PASS; 5 generaciones, manifiesto verificado |
| Repetición con la misma configuración/semilla | PASS; payload científico idéntico |
| Entry point desde `/tmp` | PASS |
| Configuración inválida | PASS; rechazada con código 2 |
| `mohh verify` sobre manifiestos | PASS |
| Cobertura (`uv run pytest --cov=mohh --cov-branch --cov-report=json:coverage.json -q`) | PASS: 91.91% líneas; 85.05% ramas; 711 tests |
| Wheel en entorno temporal con dependencias | PASS: importación y configuración componible |

Los artefactos de ejecución están bajo `.artifacts/validation/` y no son
resultados de investigación. `configs/validation/` contiene las dos
configuraciones reducidas; sus campos representan el prototipo actual, no el
protocolo completo del plan.

La primera ejecución con el intérprete global falló al importar `rfc8785`.
Esto queda registrado como fallo de instalación contaminada/incompleta; la
instalación limpia bloqueada no reproduce el problema.

## Alcance implementado

El código actual implementa el demo clásico, problemas/instancias, CX/PMX/OX,
parser y mapper BNF acotado, GE reducido, ranking compartido, checkpoints,
proveedores LLM mock/replay, LLaMEA `(1+1)` con feedback auditable, sandbox rechazador, MOEA/D,
NSGA-II, SMS-EMOA, indicadores auxiliares, telemetría y configuración
componible, caracterización estática y semántica reducida de gramáticas y
operadores. La equivalencia con el protocolo histórico de referencia, sandbox real, proveedores
de pago, SLURM, evaluación final y experimentos completos siguen sin validarse.

## Estado de incrementos y entregas

Los incrementos 00--10 tienen evidencia parcial; 11--18 tienen componentes
ejecutables reducidos y pruebas de contrato, pero no equivalencia histórica ni
protocolos completos. 19--25 permanecen `PARTIAL` o `NOT_IMPLEMENTED` según
el subcomponente. No se declara ninguna entrega científica completa.

## Limitaciones técnicas observadas

- La CLI disponible incluye `identify`, `demo`, `verify`, `validate`, `run`,
  `dataset-manifest`, `dataset-verify`, `operator characterize` y `grammar` con
  `inspect`, `validate`, `sample`, `compare` y `random-walk`. Los comandos
  `plan`, `status`, `resume`, `report` y `replay` no existen.
- El arnés de caracterización añade regresiones para procedencia, rutas
  externas, contaminación por `PYTHONPATH` y protección de fixtures; todavía
  no constituye una comparación contra la referencia histórica porque no se ha ejecutado un
  checkout autorizado de esa referencia.
- El sandbox disponible rechaza código no confiable; no hay backend de
  aislamiento real validado.
- No se realizaron llamadas LLM, SLURM, benchmarks de escala ni pruebas de
  estrés.

La validación estructural de manifiestos también rechaza formas inválidas con
checksum internamente consistente, incluyendo procedencia incompleta,
resultados desalineados y objetivos no numéricos.

En `f21cca0`, la reanudación de GE vuelve a mapear los genomas guardados bajo
la gramática activa y valida el dominio de codones por individuo antes de
restaurar el RNG. Las pruebas rechazan snapshots cuyo fenotipo ya no coincide
con la gramática solicitada y comparan los resultados de ejecución continua
y reanudada para configuraciones compatibles. Validación en Python 3.12.2: 701 pruebas
aprobadas, 1 omitida, 91.95% de líneas y 85.14% de ramas; `uv sync --locked
--group dev`, Ruff, formato Ruff y Mypy pasaron. La suite de GE tuvo 33
pruebas aprobadas. No se verificó equivalencia con el oráculo histórico.

En `f10214b`, los snapshots GE guardan la configuración efectiva y el formato
de checkpoint cambia a `ge-checkpoint-4`. La reanudación rechaza cambios en
los parámetros evolutivos y permite extender solamente el presupuesto de
generaciones. El round-trip JSON conserva esa configuración y rechaza
parámetros inválidos aunque el checksum sea recalculado. Validación: 705
pruebas aprobadas, 1 omitida; 91.96% de líneas y 85.13% de ramas. Ruff,
formato, Mypy y `uv sync --locked --group dev` pasan. Estas pruebas no
demuestran equivalencia científica con protocolos históricos.

En `e32b2eb`, los checkpoints también registran una huella del modelo BNF
parseado, incluyendo el símbolo inicial, todas las producciones y el orden de
alternativas. La huella rechaza cambios en reglas no usadas por la población
actual; `Grammar` copia y congela el mapa de producciones para impedir cambios
durante una ejecución. El esquema se actualizó a `ge-checkpoint-5`. Validación
en Python 3.12.2: 711 pruebas aprobadas, 1 omitida; cobertura 91.91% de líneas
y 85.05% de ramas; Ruff, formato y Mypy pasan. La huella estructural no
sustituye la identidad científica completa de gramática, mapper y registro de
primitivas descrita en los planes.

Los contratos de evaluación y ranking rechazan contextos con identidades
duplicadas, resultados incompletos, indicadores no finitos y candidatos
duplicados antes de calcular posiciones o hipervolumen.

Los snapshots de evaluación conservan ahora el contexto efectivo; la
agregación cooperativa exige instancias, semilla y presupuesto compatibles,
permitiendo variar el MOEA de forma explícita.

La cobertura de ramas observada en el commit evaluado (85.01%) supera el
objetivo del plan (85%). Esta cifra corresponde exclusivamente a la ejecución
documentada arriba y no constituye equivalencia científica con protocolos
externos.

El ranking dispone ahora de una ruta histórica explícita que recalcula
hipervolúmenes y ranks de la cohorte acumulada por instancia cuando cambia el
nadir; la equivalencia con el protocolo histórico de referencia sigue pendiente.

GE rechaza probabilidades de mutación inválidas y fitness no finitas antes de
ordenar o reemplazar individuos.

Los modelos de checkpoint rechazan identidades vacías, poblaciones vacías,
RNG no mapeable y tareas simultáneamente pendientes y completadas antes de
publicar el artefacto.

El checkpoint GE conserva también el contador acumulado de evaluaciones y
actualiza el esquema a `ge-checkpoint-3`, evitando reanudar con un presupuesto
científico ambiguo.

Se añadió un puente explícito entre `GEGenerationSnapshot` y `CheckpointState`;
el round-trip conserva población, RNG, eventos, generación y evaluaciones.

Existe una prueba extremo a extremo que compara ejecución GE continua contra
ejecución persistida y reanudada mediante `resume_ge`; ambas producen el mismo
resultado completo bajo la misma semilla.

Los contratos LLM rechazan modelos/prompts vacíos, contadores negativos y
latencias no finitas. LLaMEA rechaza scores no finitos antes de aceptar o
rechazar propuestas.

En el commit `03a2820` se integró el adaptador `LlmProposalGenerator` con el
bucle LLaMEA mediante una operación explícita de generación con
`FeedbackArtifact`. La prueba de integración verifica que el proveedor mock,
el prompt con feedback y el ranking de aceptación recorren el mismo caso de
uso sin duplicar evaluación.

Validación ejecutada sobre `03a2820`: `247 passed`; cobertura de líneas
`90.99%` y cobertura de ramas `79.97%` con `pytest --cov-branch`. Ruff,
formato, Mypy y `git diff --check` pasaron. La puerta de ramas continúa
pendiente porque el objetivo del plan es 85%.

En `de7cfdc` se corrigió el campo agregado de producciones recursivas para
contabilizar tanto recursividad directa como indirecta, manteniendo ambas
dimensiones disponibles por separado. La validación posterior ejecutó `248
passed`, con `90.99%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy
pasaron.

En `f23aba5` los contratos LLM rechazan explícitamente booleanos usados como
contadores de tokens, evitando que el subtipo de Python `bool` se registre como
consumo científico válido. La suite completa permanece en `248 passed` y
`90.99%` de líneas; la cobertura de ramas sigue en `79.97%`.

En `609b753` se añadieron pruebas de límites del contrato de evaluación:
resultados incompletos, frentes no matriciales, valores no finitos, presupuestos
inválidos, estados no completados, copia defensiva de frentes y dimensiones
incompatibles. La suite actual ejecuta `250 passed` y alcanza `91.23%` de
líneas con ramas instrumentadas; la puerta de ramas continúa pendiente en
`79.97%` frente al objetivo de 85%.

En `993816a` se expuso la primitiva compartida
`fitness_from_indicator_rows` desde la API de ranking y se verificaron filas
de indicadores, empates y cohortes vacías. La suite actual ejecuta `252
passed` y alcanza `91.49%` de líneas; la cobertura de ramas permanece en
`79.97%`.

En `263bc23` se refactorizó el ciclo LLaMEA separando construcción de
feedback, generación de propuestas y decisión de aceptación. El algoritmo y
su contrato `(1+1)` permanecen sin cambios. La suite ejecuta `252 passed`, con
`91.58%` de líneas y `79.97%` de ramas.

En `1077de3` el análisis probabilístico valida dominios de codones, tipos
enteros y tolerancias finitas antes de calcular probabilidades, matrices o
terminación. La suite ejecuta `257 passed`, con `91.62%` de líneas y `79.97%`
de ramas.

En `5f8413d` los artefactos de feedback LLaMEA congelan las asignaciones de
valores y validan coherencia entre política e identidad de contexto. La suite
ejecuta `258 passed`, con `91.60%` de líneas y `79.97%` de ramas.

En `32abc06` el feedback también rechaza valores no finitos, booleanos y
tipos no numéricos. La suite ejecuta `262 passed`, con `91.61%` de líneas y
`79.97%` de ramas.

En `e618af4` el mapper conserva el orden de derivación y sus métricas usando
una cola `deque`, eliminando operaciones O(n) de inserción al frente. La suite
ejecuta `263 passed`, con `91.61%` de líneas y `79.97%` de ramas.

En `a10741a` el resultado común de MOEA valida matrices finitas, filas
coherentes entre soluciones y frentes, presupuestos de generaciones,
evaluaciones, población y estado antes de publicarse. La suite ejecuta `264
passed`, con `91.39%` de líneas y `79.97%` de ramas.

En `a34d7d8` la prueba de composición ejecuta NSGA-II y SMS-EMOA mediante el
mismo registro inyectable que MOEA/D, confirmando compatibilidad del contrato
común sin modificar GE ni LLaMEA. La suite ejecuta `265 passed`, con `91.39%`
de líneas y `79.97%` de ramas.

En `cd0e640` los parámetros de componentes de `ExperimentConfig` se copian y
congelan, evitando mutaciones posteriores de la configuración efectiva. La
suite ejecuta `266 passed`, con `91.35%` de líneas y `79.97%` de ramas.

En `00fc615` `ComponentConfig` acepta cualquier `Mapping` compatible y lo
convierte en una vista inmutable, manteniendo copia defensiva de la
configuración. La suite ejecuta `267 passed`, con `91.35%` de líneas y
`79.97%` de ramas.

En `00d3b69` la configuración rechaza booleanos usados como `seed`,
presupuesto o número de workers, evitando la coerción implícita de Python. La
suite ejecuta `270 passed`, con `91.46%` de líneas y `79.97%` de ramas.

En `319fc0a` se incorporó un `OperatorRegistry` persistente e inyectable para
operadores de permutación. Una extensión registrada no modifica el registro
por defecto y se prueba mediante ejecución real del operador. La suite
ejecuta `272 passed`, con `91.42%` de líneas y `79.97%` de ramas.

En `8c04a6f` la prueba verifica que el registro rechaza mapas parciales entre
operadores individuales y operadores por pareja. La suite ejecuta
`273 passed`, con `91.39%` de líneas y `79.97%` de ramas.

En la validación del cambio posterior al registro de problemas, `ProblemRegistry`
valida nombres y builders invocables, conserva la inmutabilidad del registro y
propaga los errores internos del builder sin confundirlos con problemas
desconocidos. La suite ejecuta `274 passed`, con `91.41%` de líneas y `79.97%`
de ramas. La puerta de ramas de 85% continúa pendiente.

En `65fe91d` `IndicatorRegistry` aplica las mismas garantías de composición
explícita para indicadores auxiliares: nombres no vacíos, implementaciones
invocables y estado inmutable. En `efeccc6` la resolución de instancias valida
la forma del manifiesto antes de resolver rutas. La suite actual ejecuta `276
passed`, con `91.45%` de líneas y `79.97%` de ramas; la puerta de ramas sigue
pendiente.

En `b299f78` la verificación de manifiestos rechaza claves JSON duplicadas
antes de validar el checksum. En `f66e0fd` la variación GE rechaza
probabilidades no finitas y elimina una supresión de tipos sin cambiar su
semántica. La validación posterior ejecuta `278 passed`, con `91.59%` de
líneas y `79.97%` de ramas. Ruff, formato y Mypy pasan; la puerta de ramas de
85% continúa pendiente.

En `cefae47` el registro común de MOEAs valida nombres y builders invocables
antes de aceptar extensiones, manteniendo la composición persistente y el
contrato compartido. La validación global posterior ejecuta `279 passed`, con
`91.61%` de líneas y `79.97%` de ramas. Ruff, formato y Mypy pasan; la puerta
de ramas continúa pendiente.

En `e208055` las métricas por símbolo separan la profundidad estructural del
consumo mínimo de codones. La verificación posterior ejecuta `280 passed`, con
`91.62%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `bf4947f` el codec de checkpoints serializa con `allow_nan=False`, de modo
que no se pueden publicar estados con métricas no finitas aunque el checksum
sea internamente coherente. La validación global ejecuta `281 passed`, con
`91.62%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `61d6a94` la composición experimental construye MOEAs desde
`ComponentConfig` y registros inyectables. La configuración específica de
MOEA/D se declara en su registro, mientras NSGA-II y SMS-EMOA reutilizan el
contrato común. La validación global ejecuta `282 passed`, con `91.66%` de
líneas y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `b697e28` y `f346210` el caso de uso experimental resuelve presupuesto,
operador y MOEA desde `ExperimentConfig`, recibe el problema mediante el
contrato de dominio y ejecuta el mismo límite público usado por la API. La
validación global ejecuta `283 passed`, con `91.63%` de líneas y `79.97%` de
ramas; Ruff, formato y Mypy pasan.

En `13c24d7` la composición puede resolver un problema desde
`default_problem_registry` y los parámetros de `ComponentConfig`, manteniendo
la inyección directa para problemas externos. La validación global ejecuta
`285 passed`, con `91.65%` de líneas y `79.97%` de ramas; Ruff, formato y
Mypy pasan.

En `040599d` el loader KC exige un encabezado estructurado como primer registro
no vacío y valida las filas matriciales exclusivamente después de él. La
validación global ejecuta `286 passed`, con `91.64%` de líneas y `79.97%` de
ramas; Ruff, formato y Mypy pasan.

En `f9fc828` `RankingSnapshot` congela defensivamente arrays, mappings y
resultados anidados por instancia. Esto evita mutaciones posteriores del
estado científico publicado. La validación global ejecuta `287 passed`, con
`91.67%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `0298172` el caso de uso acepta `instance_id`, manifiesto, raíz de dataset y
loader inyectado. La ruta se verifica por identidad y SHA-256 antes de la
ejecución, sin crear un camino alternativo de evaluación. La validación global
ejecuta `289 passed`, con `91.70%` de líneas y `79.97%` de ramas; Ruff,
formato y Mypy pasan.

En `fab936c` se endurecieron los contratos de evaluación compartida: contextos
con IDs canónicos, `instance_ids` como tuplas inmutables y frentes contenidos en
mappings válidos. Se añadieron pruebas de entradas incompatibles. La suite
ejecuta `510 passed, 1 skipped`; cobertura de líneas `93.02%`, ramas `86.25%`;
Ruff, formato y Mypy pasan.

En `5d61a64` se reforzó el parseo de configuración componible: se rechazan
secciones no-mapping y errores estructurales antes de construir problemas,
operadores o MOEAs. Se añadieron pruebas de entradas nulas y secciones inválidas.
La suite ejecuta `503 passed, 1 skipped`; cobertura de líneas `92.99%`, ramas
`86.12%`; Ruff, formato y Mypy pasan.

En `60d17cc` el registro de problemas valida nombres, builders invocables y
resultados compatibles con el contrato estructural de problema. Se añadieron
pruebas de registros iniciales inválidos y builders incompatibles. La suite
ejecuta `499 passed, 1 skipped`; cobertura de líneas `93.00%`, ramas `86.14%`;
Ruff, formato y Mypy pasan.

En `c113277` el registro de indicadores valida nombres textuales, valores
iniciales y funciones invocables, permitiendo extender indicadores sin tocar
evaluación ni búsqueda. Se añadieron pruebas de registros iniciales inválidos.
La suite ejecuta `498 passed, 1 skipped`; cobertura de líneas `92.97%`, ramas
`86.06%`; Ruff, formato y Mypy pasan.

En `c75ac6b` el caso de uso de instancia verificada se exporta desde
`mohh.experiments`, manteniendo una única API pública para ejecución por
configuración. La validación global conserva `289 passed`, `91.70%` de líneas
y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `862e1f5` se añadió persistencia de `MoeaResult` como artefacto JSON
canónico, con metadata, checksum SHA-256, publicación atómica y verificación
de coherencia entre soluciones y frente. La validación global ejecuta `291
passed`, con `91.58%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy
pasan.

En `9100d40` el comando `mohh grammar sample` acepta `--output`, calcula una
identidad de gramática basada en contenido y publica el payload mediante
`save_sampling`, manteniendo la salida JSON estándar. La suite completa ejecuta
`323 passed, 1 skipped`; Mypy, Ruff y formato pasan.

En `4a46700` `load_sampling` valida también la estructura interna del resumen,
la correspondencia entre intentos y observaciones, los campos obligatorios de
cada observación y contadores no booleanos. La suite completa ejecuta `323
passed, 1 skipped`; Mypy, Ruff y formato pasan.

En `db2c28d` la caracterización de muestreo añade `sampling_payload`, un
documento JSON-compatible que conserva observaciones individuales del mapper
junto con genotipos, fenotipos, consumo de codones, profundidad, wrapping y
causas de fallo. La suite completa ejecuta `320 passed, 1 skipped`; Mypy, Ruff
y formato pasan.

En `e554985` se añadió `load_sampling`, que valida el esquema del artefacto de
muestreo y rechaza JSON con claves duplicadas antes del análisis posterior. La
suite completa ejecuta `322 passed, 1 skipped`; Mypy, Ruff y formato pasan.

En `4a1ce25` se añadió `save_sampling`, que publica el payload de
caracterización mediante `storage.write_new_text`, JSON canónico y rechazo de
sobrescritura. La suite completa ejecuta `321 passed, 1 skipped`; Mypy, Ruff y
formato pasan.

En `6675d79` el intérprete GE admite fenotipos compuestos de primitivas
registradas y los ejecuta secuencialmente mediante un closure tipado; se
mantiene la prohibición de `eval` y código dinámico. La prueba verifica que la
composición CX/PMX conserva las restricciones de permutación. La suite completa
ejecuta `323 passed, 1 skipped`; Mypy, Ruff y formato pasan.

En `7152cc0` `CooperativeEvaluation` valida que la agregación cubra exactamente
la cohorte publicada y que todos los fitness sean finitos. Se añadió una prueba
negativa para una agregación inconsistente. La suite completa ejecuta `319
passed, 1 skipped`; Mypy, Ruff y formato pasan.

En `508f63e` se añadió la regresión de cooperación con un único MOEA: compara
fitness del camino cooperativo contra `evaluate_permutation_cohort` bajo el
mismo contexto y exige igualdad. La suite completa ejecuta `318 passed, 1
skipped`; Mypy, Ruff y formato pasan.

En `27d636c` se añadió `evaluate_cooperative`, que ejecuta una cohorte por
contexto MOEA, conserva snapshots independientes y aplica una agregación
inyectable de fitness. La prueba usa dos contextos y no modifica GE, LLaMEA ni
los adaptadores. La suite completa ejecuta `317 passed, 1 skipped`; Mypy, Ruff
y formato pasan.

En `b558dea` los artefactos de resultados pueden verificarse y reconstruirse
como `MoeaResult` tipado, rechazando archivos alterados o estructuralmente
inválidos. La validación global ejecuta `292 passed`, con `91.60%` de líneas y
`79.97%` de ramas; Ruff, formato y Mypy pasan.

En `8e4a0ac` los resultados persistidos pueden convertirse explícitamente en
`EvaluationResult` mediante un contexto e instancia declarados, quedando
compatibles con el ranking compartido sin mezclar identidades ni inventar
contexto. La validación global ejecuta `293 passed`, con `91.57%` de líneas y
`79.97%` de ramas; Ruff, formato y Mypy pasan.

En `f29438c` una prueba E2E persiste dos candidatos, los recupera como
evaluaciones tipadas y ejecuta `rank_historical` sobre un archivo por instancia.
La validación global ejecuta `294 passed`, con `91.57%` de líneas y `79.97%`
de ramas; Ruff, formato y Mypy pasan.

En `19383ae` `ArchiveState` incorpora snapshots JSON compatibles y restauración
con recomputación/verificación del frente consolidado y nadir. La validación
global ejecuta `296 passed`, con `91.30%` de líneas y `79.97%` de ramas; Ruff,
formato y Mypy pasan.

En `7c125d7` se verificó que el ranking histórico reanudado desde un archivo
restaurado produce los mismos ranks e hipervolúmenes por instancia que la
ejecución continua equivalente. La validación global ejecuta `297 passed`, con
`91.30%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `e8a997b` el `rng_state` de `CheckpointState` se congela recursivamente,
evitando mutaciones externas durante la recuperación de GE sin cambiar el
estado utilizado por `resume_ge`. La validación global ejecuta `298 passed`,
con `91.23%` de líneas y `79.97%` de ramas; Ruff, formato y Mypy pasan.

En `d988300` el contrato `MoeaResult` rechaza booleanos usados como contadores
de evaluaciones, generaciones, población o semilla. La validación global
ejecuta `299 passed`, con `91.24%` de líneas y `79.97%` de ramas; Ruff,
formato y Mypy pasan.

En `419605a` `GEGenerationSnapshot` valida estado básico y congela
recursivamente su RNG antes de ser consumido por observers o checkpoints. La
validación global ejecuta `300 passed`, con `91.05%` de líneas y `79.97%` de
ramas; Ruff, formato y Mypy pasan.

## Métricas estructurales actuales

Los límites de tamaño y complejidad se miden durante CI mediante Ruff/Mypy y
revisión de líneas; no se declara aún un gate completo de complejidad cognitiva
o duplicación. La última validación registrada (`419605a`) alcanza 91.05% de
líneas y 79.97% de ramas instrumentadas; los módulos con menor cobertura
permanecen identificados en el reporte `term-missing` y no se ocultan mediante
exclusiones.

## Handoff para la siguiente sesión

Punto de reanudación: `132e90a` (`desarrollo/caracterizacion-01`). El baseline
validado es de 300 pruebas, 91.05% de líneas y 79.97% de ramas; Ruff, formato y
Mypy pasan. La rama sigue por debajo del objetivo de 85% de ramas y ese gate no
debe marcarse como satisfecho.

Siguiente orden técnico recomendado:

1. Integrar la evaluación real de individuos GE con el evaluador y ranking
   compartidos, sin duplicar el flujo MOEA.
2. Ejecutar el flujo vertical GE con gramática, mapeo, MOEA, ranking, reemplazo,
   persistencia y reanudación.
3. Completar el contrato de replay LLM y los artefactos de prompts antes de
   iniciar LLaMEA.
4. Implementar el sandbox validado antes de ejecutar código generado externo.
5. Medir y cerrar gates de ramas, complejidad y duplicación con evidencia del
   commit efectivo.

Pendientes explícitos: LLaMEA completo, sandbox real, cooperación, evaluación
final, paralelismo/SLURM, análisis estadístico y validación integral. El
directorio local `.artifacts/` contiene salidas no versionadas y debe conservarse
fuera del commit salvo que una prueba requiera publicar un artefacto concreto.

En `da4c4b6` se extrajo `mohh.search.ge.evaluation.evaluate_population` como
frontera reutilizable para mapear individuos GE, ejecutar el evaluador MOEA
compartido y obtener fitness mediante el ranking existente. La prueba vertical
de GE consume ahora esta API en lugar de duplicar la composición. La validación
del commit ejecuta `300 passed`; Ruff, formato y Mypy pasan. La cobertura de
ramas permanece en 79.97% y el componente no se declara como GE completo hasta
integrar persistencia, genealogía y control científico del ciclo evolutivo.

En `cc94421` `LLaMEAResult` conserva también la secuencia de propuestas
generadas, incluyendo las rechazadas, para permitir reconstruir la trayectoria
del núcleo `(1+1)`. Las pruebas específicas y la suite completa mantienen
`300 passed`; Mypy pasa. Esto no constituye todavía la integración LLaMEA con
ejecución segura de operadores generados ni el protocolo científico completo.

En `da04188` se añadió `permutation_cohort_evaluator`, una factory que conecta
LLaMEA con la evaluación de operadores y el ranking compartidos mediante un
parser y un runner inyectados. La prueba usa operadores confiables y no ejecuta
código generado. La suite completa ejecuta `303 passed`; Mypy, Ruff y formato
pasan. El sandbox y la extracción segura de código continúan pendientes.

En `157bc5c` se añadió `evaluate_permutation_cohort`, que ejecuta varios
operadores bajo un único `EvaluationContext` y los entrega al ranking compartido.
La prueba compara una cohorte CX/OX sin duplicar la evaluación por estrategia.
La validación ejecuta `301 passed`; Mypy, Ruff y formato pasan. Esta API prepara
la reutilización por LLaMEA, pero no implica que exista todavía un sandbox real
ni ejecución autorizada de código generado.

En `3193120` el evaluador de población GE reutiliza directamente
`evaluate_permutation_cohort`; se eliminaron el bucle y el ranking duplicados
del módulo GE. La suite completa permanece en `301 passed` y Mypy, Ruff y
formato pasan. El cambio mantiene el flujo científico existente y reduce el
acoplamiento entre estrategias de búsqueda y evaluación.

En `33ef8cf` LLaMEA admite un `evaluate_cohort` opcional para comparar
incumbente y propuesta bajo el mismo contexto científico; sin ese argumento se
preserva el evaluador escalar anterior. Se añadió una prueba de decisión basada
en cohorte y se corrigió un ciclo de importación mediante importación diferida,
sin crear una dependencia arquitectónica nueva. La suite ejecuta `302 passed`;
Mypy, Ruff y formato pasan.

En `10db6fd` se incorporó validación estática de respuestas LLM mediante
`extract_source` y `validate_source`. La frontera extrae un único bloque,
parsea sin ejecutar, exige al menos una función y rechaza imports, llamadas y
atributos peligrosos. Estas pruebas no constituyen un sandbox: el backend
aislado para ejecutar código no confiable sigue pendiente. La suite completa
ejecuta `310 passed`; Mypy, Ruff y formato pasan.

En `f0552e3` se añadió `BubblewrapSandbox` como backend Linux explícito con
namespaces, filesystem de solo lectura, `/tmp` efímero, límites de CPU/memoria,
timeout y salida. El backend valida estáticamente antes de ejecutar y falla
cerrado si el host no puede inicializar namespaces. En el entorno de validación
actual `bwrap` está instalado, pero el host rechaza `RTM_NEWADDR`; por ello la
prueba de ejecución queda omitida y no se declara aislamiento operativo en este
entorno. La suite ejecuta `311 passed, 1 skipped`; Mypy, Ruff y formato pasan.

En `d3425e3` `LlmProposalGenerator` acepta un validador inyectado y lo ejecuta
antes del parser; la ruta de generación puede usar `validate_source` para
rechazar imports y llamadas peligrosas antes de construir un candidato. La
suite ejecuta `312 passed, 1 skipped`; Mypy, Ruff y formato pasan. La omisión
continúa correspondiendo a la incapacidad del host para inicializar namespaces.

La medición completa del HEAD `a5a0e22` ejecutó `uv run pytest
--cov=mohh --cov-branch --cov-report=term-missing --cov-fail-under=90` con
`312 passed, 1 skipped`. La cobertura observada fue 90.82% de líneas y 79.97%
de ramas; el umbral de líneas pasa y el objetivo de ramas de 85% continúa sin
alcanzarse. El reporte identificó como módulos de mayor tamaño
`grammar/mapper.py` (132 líneas), `ranking/original.py` (163),
`search/llamea/search.py` (144) y `search/ge/search.py` (143). Estas cifras son
de diagnóstico y no se presentan como cumplimiento de los límites objetivo.

En `42be55b` `LLaMEAResult` valida la consistencia de sus trazas: scores,
decisiones, propuestas y feedback deben cubrir exactamente las iteraciones y
contener valores finitos. La suite completa ejecuta `313 passed, 1 skipped`;
Mypy, Ruff y formato pasan.

En `2f3d8dc` se endureció `validate_source` contra introspección indirecta y
atributos dunder (`getattr`, `globals`, `locals`, `vars`, `setattr` y accesos
dunder). La suite completa ejecuta `315 passed, 1 skipped`; Mypy, Ruff y
formato pasan. Esto es validación estática complementaria, no un reemplazo del
aislamiento del sandbox.

En `11ae017` `MoeaRegistry.register_pymoo` permite registrar algoritmos
compatibles de pymoo mediante capacidades, factory y configuración inyectadas.
Una prueba registra un NSGA-II externo y lo ejecuta sin modificar GE, LLaMEA ni
el coordinador. La suite ejecuta `316 passed, 1 skipped`; Mypy, Ruff y formato
pasan.

En `d7d0384` la prueba vertical de GE se amplió para usar una gramática que
compone dos primitivas registradas (`<op> <op>`), en lugar de ejercitar sólo
primitivas individuales. El flujo atraviesa mapeo, composición segura,
evaluación MOEA y ranking compartido. La validación del HEAD ejecutó `323
passed, 1 skipped`; Ruff, formato y Mypy pasan. La prueba no ejecuta código
arbitrario y no constituye todavía el cierre del algoritmo GE completo ni de
la ejecución LLaMEA.

En `f85b609` se amplió la caracterización estática por símbolo con el
crecimiento esperado de símbolos pendientes, calculado mediante las
probabilidades efectivas del mapeo módulo. También se exportaron las APIs ya
implementadas de probabilidades, matriz de reproducción, radio espectral y
terminación. La suite ejecuta `324 passed, 1 skipped`; Ruff, formato y Mypy
pasan. La métrica es descriptiva y no convierte por sí sola una gramática en
adecuada para un protocolo científico.

La medición de cobertura del HEAD posterior ejecutó `uv run pytest
--cov=mohh --cov-branch --cov-report=term-missing` con `324 passed, 1 skipped`.
La cobertura fue 90.27% de líneas (3,059/3,279) y 79.27% de ramas (715/902).
El gate configurado de líneas alcanza el 90%; el objetivo científico de 85% de
ramas aún no se alcanza. Los módulos con menor cobertura deben priorizarse con
pruebas de comportamiento relevantes, sin pruebas artificiales.

En `c5b7a39` se corrigió la decisión de aceptación de LLaMEA cuando se inyecta
un evaluador de cohorte: la comparación utiliza el score actualizado del
incumbente dentro del mismo contexto, en lugar del score escalar anterior.
También se valida que ese score sea finito. La regresión específica y la suite
completa quedan en `325 passed, 1 skipped`; Ruff, formato y Mypy pasan.

En `d4c827c` la frontera de checkpoints rechaza mappings internamente
inconsistentes aunque el checksum sea recalculado: genome serializado distinto,
posiciones de codón fuera de rango y estados `invalid` incompatibles con
fenotipo o causa de fallo. La suite completa ejecuta `328 passed, 1 skipped`;
Ruff, formato y Mypy pasan.

En `7cc76e3` se endurecieron los contratos de persistencia: `generation` ya no
acepta booleanos como enteros y la codificación canónica convierte arrays
NumPy multidimensionales mediante `tolist` antes de intentar escalares. Se
añadieron pruebas de claves JSON duplicadas, raíces no objeto, valores no
serializables y estados inválidos. La suite ejecuta `333 passed, 1 skipped`;
Ruff, formato y Mypy pasan.

En `b6abe4d` se cubrieron errores de frontera del parser BNF y del mapper:
producciones malformadas, símbolos indefinidos, reglas no productivas y límite
exacto de profundidad. La suite completa ejecuta `340 passed, 1 skipped`;
Ruff, formato y Mypy pasan.

En `3d19770` el contrato común del adaptador pymoo rechaza presupuestos
booleanos (`population_size` y `generations`), evitando que Python los trate
silenciosamente como enteros. La suite completa ejecuta `342 passed, 1
skipped`; Ruff, formato y Mypy pasan.

En `e56b77d` la validación de artefactos de muestreo se aisló en
`characterization/sampling_validation.py`, manteniendo `sampling.py` como API
de generación y persistencia. La validación se comparte entre guardado y
carga; la suite específica ejecuta `9 passed` y la suite completa queda en
`343 passed, 1 skipped`. El módulo de API queda en 177 líneas y el validador en
132; el validador queda bajo el umbral de revisión de 150, mientras que la API
mantiene una deuda explícita de tamaño para una reducción futura no artificial.

En `0a18f36` se completó esa reducción separando generación y modelos de
muestreo. `sampling.py` queda en 96 líneas, `sampling_generation.py` en 69 y
`sampling_models.py` en 30; la validación permanece aislada en 132 líneas. Se
conserva la API pública existente y la suite completa mantiene `343 passed, 1
skipped`; Ruff, formato y Mypy pasan.

En `e010007` el registro LLM rechaza la reutilización de un `request_id` con
prompt, modelo o parámetros diferentes, pero conserva los reintentos con la
misma identidad efectiva. La prueba de colisión protege la trazabilidad lógica
de solicitudes. La suite completa ejecuta `344 passed, 1 skipped`; Ruff,
formato y Mypy pasan.

En `49ec22b` los contratos LLM validan parámetros como pares de cadenas no
vacíos y rechazan claves duplicadas antes de registrar o reproducir solicitudes.
La suite completa ejecuta `346 passed, 1 skipped`; Ruff, formato y Mypy pasan.

En `4355955` cada solicitud LLM expone `effective_sha256`, derivado de modelo,
prompt y parámetros, y el registro conserva ese hash. Replay puede verificarlo
además de la identidad textual. La suite completa ejecuta `347 passed, 1
skipped`; Ruff, formato y Mypy pasan.

En `706376f` se cubrieron las validaciones del núcleo GE para inicialización
vacía, torneos inválidos, individuos sin fitness y exceso de descendientes. La
suite completa ejecuta `349 passed, 1 skipped`; Ruff, formato y Mypy pasan.

En `0e9c5b4` el archivo histórico del ranking valida explícitamente que los
payloads sean mappings y rechaza valores derivados inconsistentes en archivos
vacíos. La suite completa ejecuta `350 passed, 1 skipped`; Ruff, formato y
Mypy pasan.

En `f66077b` `matches_split_counts` rechaza manifests malformados devolviendo
`False` de forma controlada, sin propagar errores de estructura fuera de la
frontera de datasets. La suite completa ejecuta `351 passed, 1 skipped`; Ruff,
formato y Mypy pasan.

En `290d602` `EvaluationContext` valida identidades como strings no vacíos,
semillas enteras estrictas e IDs de instancia canónicos. Esto protege el
contexto compartido usado por evaluación individual y cooperativa. La suite
completa ejecuta `356 passed, 1 skipped`; Ruff, formato y Mypy pasan.

En `093d577` `MoeadConfig` rechaza valores booleanos en particiones, vecinos y
generaciones, preservando una interpretación estricta del presupuesto y de las
direcciones Das--Dennis. La suite completa ejecuta `359 passed, 1 skipped`;
Ruff, formato y Mypy pasan.

En `82a07c3` la configuración componible exige nombres de componentes y
backends como strings no vacíos, evitando identidades ambiguas durante la
composición. La suite completa ejecuta `361 passed, 1 skipped`; Ruff, formato
y Mypy pasan.

En `9ace5fd` `rank_cohort` rechaza identidades de candidatos vacías o no
textuales antes de construir snapshots y fitness. La suite completa ejecuta
`363 passed, 1 skipped`; Ruff, formato y Mypy pasan.

En `3024117` `validate_result` exige IDs de candidato textuales, estados
completados y contadores de evaluaciones enteros estrictos; además se exporta
el contrato desde `mohh.evaluation`. La suite completa ejecuta `366 passed, 1
skipped`; Ruff, formato y Mypy pasan.

En el estado posterior a `51996ea`, se reforzaron las validaciones del registro
de MOEAs y la composición de algoritmos compatibles con pymoo, la validación de
snapshots de reanudación GE y los contratos de replay LLM. Tras la integración
de estas correcciones y el ajuste de nombres para mypy, la suite ejecuta `381
passed, 1 skipped`; `uv run ruff check src scripts tests`, `uv run ruff format
--check src scripts tests` y `uv run mypy` pasan. El entorno se sincronizó con
`uv sync --locked --group dev`. La auditoría mantiene como pendientes la
cobertura de ramas objetivo del 85%, la reducción de complejidad de módulos
científicos grandes y la ejecución del sandbox host cuando el kernel no permite
crear el namespace requerido.

En `1072271` se redujo la complejidad de `grammar/mapper.py`,
`ranking/original.py` y `search/llamea/search.py`, separando validaciones y
manteniendo los contratos científicos existentes. Se añadieron regresiones para
límites del mapper, cohortes y resultados LLaMEA. La suite ejecuta `392 passed,
1 skipped`; la cobertura de líneas con ramas es `91.29%`; Ruff, formato y Mypy
pasan. La cobertura de ramas agregada continúa por debajo del objetivo de 85% y
queda pendiente como deuda explícita.

En `bd27720` se añadieron pruebas de contrato para manifiestos persistidos,
proveniencia, dependencias, resultados alineados y payloads malformados. La
suite ejecuta `411 passed, 1 skipped`; cobertura de líneas con ramas `91.34%`;
Ruff, formato y Mypy pasan. La cobertura agregada de ramas aún no alcanza el
objetivo científico del 85%.

En `0c7fd28` se reforzaron los contratos estructurales de manifiestos y del
adaptador genérico de pymoo, separando validación, construcción y traducción de
resultados. Se añadieron pruebas de ramas para payloads malformados,
capacidades, configuraciones y resultados incompletos. La suite ejecuta `433
passed, 1 skipped`; cobertura de líneas con ramas `91.71%`; Ruff, formato y
Mypy pasan. La cobertura de ramas agregada aún no alcanza el objetivo del 85%.

Tras `39dabb2`, la suite completa del HEAD publicado ejecuta `444 passed, 1
skipped`; Ruff, formato y Mypy pasan. Este resultado sustituye la cifra
intermedia de `433 passed` de `0c7fd28`; la cobertura de ramas continúa bajo el
objetivo del 85% y permanece registrada como pendiente.

En `4bc032d` se ampliaron las pruebas de validación de checkpoints para
identidades, generaciones, evaluaciones, tareas, RNG, población y eventos
estructuralmente inválidos. La suite ejecuta `459 passed, 1 skipped`; cobertura
de líneas con ramas `91.93%`; Ruff, formato y Mypy pasan. La cobertura agregada
de ramas continúa por debajo del objetivo del 85%.

En `ee53115` se añadieron casos negativos para contratos LLM: mensajes,
modelos, solicitudes, errores, hashes, tokens, latencia y tipos incompatibles.
La suite ejecuta `469 passed, 1 skipped`; `llm_contracts.py` alcanza 98% de
cobertura de líneas; Ruff, formato y Mypy pasan. El objetivo agregado de ramas
del 85% continúa pendiente.

En `6f791d7` el registro de primitivas valida nombre, representación, aridad e
implementación invocable, y rechaza registros que no sean `Primitive`. Se
añadieron pruebas de contratos inválidos y registro seguro. La suite ejecuta
`497 passed, 1 skipped`; cobertura de líneas `92.95%`, ramas `86.00%`; Ruff,
formato y Mypy pasan.

En `662ab92` se añadieron pruebas de validación de artefactos de muestreo para
esquema, identidad, semillas, longitud genómica, observaciones y estados de
fallo. La suite ejecuta `488 passed, 1 skipped`; cobertura de líneas `92.90%` y
ramas `85.78%`; Ruff, formato y Mypy pasan. El gate de ramas de CI permanece
satisfecho.

En `68b034d` el registro de operadores valida nombres textuales, implementaciones
invocables y correspondencia entre operadores individuales y operadores por
pareja. Se añadieron pruebas de duplicados, nombres inválidos y componentes no
invocables. La suite ejecuta `492 passed, 1 skipped`; cobertura de líneas
`92.92%`, ramas `85.87%`; Ruff, formato y Mypy pasan.

En `e3865b2` se incorporó un quality gate explícito para cobertura de ramas en
CI mediante `scripts/check_branch_coverage.py`; la ejecución local verifica
`85.29% >= 85%`. También se añadieron casos de presupuesto, estado y contadores
inválidos en `MoeaResult`. La suite ejecuta `482 passed, 1 skipped`, cobertura
de líneas `92.68%`, y todos los gates de Ruff, formato y Mypy pasan.

En `3f3a8d1` se cubrieron las fronteras del archivo histórico de ranking:
identidades vacías, matrices inválidas, valores no finitos y estados vacíos. La
suite ejecuta `476 passed, 1 skipped`; `ranking/archive.py` alcanza 89% de
cobertura de líneas; Ruff, formato y Mypy pasan. La cobertura agregada de ramas
del 85% continúa pendiente.

En `0c3e300` la resolución de instancias valida IDs no vacíos, manifiestos
estructurados y hashes SHA-256 hexadecimales antes de resolver rutas. Se
añadieron pruebas de entradas no-mapping, hashes malformados y resoluciones
ambiguas. La suite ejecuta `508 passed, 1 skipped`; cobertura de líneas
`93.00%`, ramas `86.17%`; Ruff, formato y Mypy pasan.

En `57a08aa` la evaluación pendiente valida las identidades de candidatos antes
de consultar la caché: rechaza valores vacíos, no textuales y duplicados. La
suite ejecuta `513 passed, 1 skipped`; cobertura de líneas `93.03%`, ramas
`86.30%`; Ruff, formato y Mypy pasan.

En `2576bd1` se reforzaron los checkpoints GE con invariantes de mapeo: las
posiciones únicas no pueden exceder los codones consumidos, el consumo no puede
exceder las expansiones y los fallos requieren una causa no vacía. En `bcbdc71`
se aplicaron las mismas garantías a los artefactos de muestreo gramatical. En
`8a288e7` el banco semántico rechaza parejas que no son permutaciones
compatibles. La suite conjunta ejecuta `520 passed, 1 skipped`; cobertura de
líneas `93.06%`, ramas `86.41%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `4623db3` el evaluador científico compartido de GE rechaza cohortes con
mapeos inválidos antes de interpretar operadores o ejecutar el MOEA. La suite
actual ejecuta `521 passed, 1 skipped`; cobertura de líneas `93.07%`, ramas
`86.43%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `b37866f` y `e5714ec` se validan contratos de caracterización semántica:
parejas de padres compatibles, firmas exitosas no vacías, errores explícitos y
distancias no negativas. La suite actual ejecuta `523 passed, 1 skipped`; la
cobertura es `92.83%` de líneas y `86.01%` de ramas; Ruff, formato, Mypy y el
gate de ramas pasan.

El medidor `scripts/check_code_size.py` se ejecuta como informe, no como una
regla ciega: identifica módulos, clases y funciones que superan los umbrales
de revisión sin forzar fragmentación artificial. En el estado actual destaca
como deuda técnica priorizable `llm_contracts.py` (270 líneas), `ranking/original.py`
(195), `pymoo_adapter.py` (180), `llamea/search.py` (179), `persistence.py`
(177), `ge/search.py` (172), `probabilities.py` (165) y `grammar/mapper.py`
(162). Estos tamaños requieren refactorización por responsabilidad cuando se
toquen funcionalmente, no una división automática.

En `a549fef` los análisis descriptivos, bootstrap y reportes validan entradas
científicas: rechazan booleanos como mediciones, parámetros inválidos, nombres
de resumen vacíos y valores que no son `NumericSummary`. La suite ejecuta `525
passed, 1 skipped`; cobertura de líneas `92.78%`, ramas `85.96%`; Ruff,
formato, Mypy y el gate de ramas pasan.

En `6b354ef` el contrato de feedback de LLaMEA valida políticas conocidas,
contextos no vacíos, mapas de valores y claves textuales antes de exponer
información de desempeño. La suite ejecuta `526 passed, 1 skipped`; cobertura
de líneas `92.76%`, ramas `85.95%`; Ruff, formato, Mypy y el gate de ramas
pasan.

En `e664d36` los registros de trazabilidad LLM validan IDs, hashes SHA-256,
ordinales, estados, latencias, tokens y errores antes de persistirse. La suite
ejecuta `527 passed, 1 skipped`; cobertura de líneas `92.57%`, ramas `85.66%`;
Ruff, formato, Mypy y el gate de ramas pasan.

En `39115bf` el modo de feedback desactivado rechaza valores de desempeño,
evitando que una configuración sin feedback filtre información de ranking al
generador LLaMEA. La suite ejecuta `527 passed, 1 skipped`; cobertura de líneas
`92.58%`, ramas `85.69%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `7b468e8` el adaptador genérico de pymoo valida nombres y representaciones
de capacidades, evita representaciones duplicadas y rechaza problemas con un
número de objetivos inválido. La suite ejecuta `528 passed, 1 skipped`;
cobertura de líneas `92.64%`, ramas `85.83%`; Ruff, formato, Mypy y el gate de
ramas pasan.

En `7b36795` la validación estructural de manifiestos exige `run_id` textual y
valida también `content_sha256`, evitando aceptar un manifiesto con checksum de
contenido ausente o malformado aunque los demás campos sean correctos. La suite
ejecuta `530 passed, 1 skipped`; cobertura de líneas `92.64%`, ramas `85.83%`;
Ruff, formato, Mypy y el gate de ramas pasan.

En `74a018b` el análisis probabilístico de gramáticas valida tipos y límites de
tolerancia e iteraciones antes de ejecutar el punto fijo; los errores de entrada
ya no dependen de excepciones accidentales de Python. La suite ejecuta `536
passed, 1 skipped`; cobertura de líneas `92.68%`, ramas `85.94%`; Ruff, formato,
Mypy y el gate de ramas pasan.

En `d1ddb5b` la política de sandbox valida tipos estrictos para red, tiempo,
salida y memoria, además de límites positivos, antes de construir una ejecución
aislada. La suite ejecuta `539 passed, 1 skipped`; cobertura de líneas `92.68%`,
ramas `85.94%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `111c3fa` el archivo histórico del ranking valida identidades textuales y no
vacías para contextos y candidatos, evitando estados de archivo ambiguos. La
suite ejecuta `543 passed, 1 skipped`; cobertura de líneas `92.68%`, ramas
`85.94%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `3fdaac8` el cargador KC exige tokens enteros textuales en las matrices y
rechaza decimales, notación científica y valores no numéricos. La suite ejecuta
`546 passed, 1 skipped`; cobertura de líneas `92.72%`, ramas `85.94%`; Ruff,
formato, Mypy y el gate de ramas pasan.

En `065e82d` la identidad de datasets rechaza IDs vacíos o compuestos solo por
espacios y los conteos de split requieren enteros estrictos, no booleanos. La
suite ejecuta `548 passed, 1 skipped`; cobertura de líneas `92.76%`, ramas
`86.03%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `87763e2` la configuración componible valida que los nombres de componentes
y backends de ejecución sean identificadores textuales no vacíos, evitando
selecciones ambiguas por espacios. La suite ejecuta `550 passed, 1 skipped`;
cobertura de líneas `92.76%`, ramas `86.03%`; Ruff, formato, Mypy y el gate de
ramas pasan.

En `f9152ac` el resultado científico común de MOEA valida que el estado sea un
texto no vacío, evitando publicar resultados con estado ambiguo. La suite
ejecuta `551 passed, 1 skipped`; cobertura de líneas `92.76%`, ramas `86.03%`;
Ruff, formato, Mypy y el gate de ramas pasan.

En `96ede42` la persistencia de resultados exige la estructura completa del
artefacto, metadata, estado, contadores enteros e identidad de artefacto además
del checksum. La suite ejecuta `552 passed, 1 skipped`; cobertura de líneas
`92.78%`, ramas `86.08%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `0a64c30` los experimentos de neutralidad y random walk rechazan colecciones
vacías y presupuestos booleanos o no enteros, evitando publicar métricas sin
unidad experimental. La suite ejecuta `552 passed, 1 skipped`; cobertura de
líneas `92.78%`, ramas `86.08%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `b56a659` los artefactos de muestreo gramatical exigen una identidad textual
no vacía y tipos estrictos para semilla y longitud genómica. La suite ejecuta
`555 passed, 1 skipped`; cobertura de líneas `92.82%`, ramas `86.16%`; Ruff,
formato, Mypy y el gate de ramas pasan.

En `d5f6597` los snapshots GE exigen población evaluada y consistente, eventos
de variación con genomas válidos e historial completo y ordenado antes de ser
persistidos o reanudados. La suite ejecuta `556 passed, 1 skipped`; cobertura de
líneas `92.61%`, ramas `85.81%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `e4ab1a2` la configuración GE valida tipos estrictos para población,
genomas, generaciones, torneos y probabilidad de mutación, evitando coerciones
booleanas en presupuestos científicos. La suite ejecuta `560 passed, 1 skipped`;
cobertura de líneas `92.69%`, ramas `85.99%`; Ruff, formato, Mypy y el gate de
ramas pasan.

En `f58223a` la variación GE valida codones byte y tipos estrictos de la
probabilidad antes de ejecutar cruce o mutación. La suite ejecuta `561 passed,
1 skipped`; cobertura de líneas `92.67%`, ramas `85.95%`; Ruff, formato, Mypy y
el gate de ramas pasan.

En `c825b04` los operadores clásicos de permutación validan padres no vacíos,
unidimensionales y sin duplicados antes de calcular CX, PMX u OX. PMX también
rechaza intervalos inválidos, preservando la semántica de cortes compartidos.
La suite ejecuta `563 passed, 1 skipped`; cobertura de líneas `92.65%`, ramas
`85.93%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `f53bf3e` los operadores clásicos rechazan además padres con dtype no entero,
evitando aceptar permutaciones numéricamente equivalentes pero incompatibles
con el contrato científico. Las pruebas específicas ejecutan `10 passed` y
Ruff y Mypy pasan.

En `0374b99` el contrato común de MOEA valida semillas no negativas y de tipo
entero antes de delegar en pymoo, MOEA/D o sus generadores aleatorios. La suite
ejecuta `569 passed, 1 skipped`; cobertura de líneas `92.71%`, ramas `86.04%`;
formato, Ruff, Mypy y el gate de ramas pasan.

En `4cee829` el ciclo GE valida semillas no negativas y estrictamente enteras
antes de crear o restaurar el generador aleatorio. La suite ejecuta `572
passed, 1 skipped`; cobertura de líneas `92.72%`, ramas `86.07%`; Ruff, formato,
Mypy y el gate de ramas pasan.

En `738f14a` el límite público de experimentos reutiliza la validación común de
semillas, evitando que llamadas directas a la API acepten valores ambiguos antes
de resolver el algoritmo. La suite ejecuta `575 passed, 1 skipped`; cobertura de
líneas `92.75%`, ramas `86.13%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `40dced4` la composición experimental hace que el presupuesto declarado sea
la fuente de verdad: el valor de generaciones del algoritmo se sobrescribe con
el presupuesto validado, evitando ejecuciones que excedan la configuración
efectiva. La suite ejecuta `576 passed, 1 skipped`; cobertura de líneas
`92.75%`, ramas `86.13%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `d57e525` `ArchiveState` valida también construcciones directas: contexto,
identidades, dimensiones de objetivos y formas de frente/nadir. Se corrigió la
representación del nadir de un archivo vacío. La suite ejecuta `577 passed, 1
skipped`; cobertura de líneas `92.60%`, ramas `85.90%`; Ruff, formato, Mypy y el
gate de ramas pasan.

En `5cae004` `MappingResult` valida invariantes de contadores, cursor, posiciones
de codones y coherencia entre estado válido o inválido y su motivo de fallo. La
suite ejecuta `578 passed, 1 skipped`; cobertura de líneas `92.48%`, ramas
`85.70%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `a1caca5` los contratos LLM aceptan parámetros escalares JSON tipados para
temperatura, límites y semillas, rechazan valores no finitos y conservan el
hash efectivo determinista. La suite ejecuta `580 passed, 1 skipped`; cobertura
de líneas `92.50%`, ramas `85.75%`; Ruff, formato, Mypy y el gate de ramas
pasan.

En `4f2ce26` `MoeaResult` rechaza también semillas negativas cuando el resultado
se construye directamente, cerrando la ruta de publicación que no pasa por un
adaptador. La suite ejecuta `581 passed, 1 skipped`; cobertura de líneas
`92.50%`, ramas `85.77%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `e03d9be` `EvaluationContext` exige identidades no vacías y no ambiguas y
semillas no negativas, evitando asociar resultados de ranking a contextos
inválidos. La suite ejecuta `584 passed, 1 skipped`; cobertura de líneas
`92.51%`, ramas `85.80%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `83214fe` `EvaluationResult` valida su identidad, estado y contador básico
durante la construcción, mientras `validate_result` conserva las políticas más
estrictas de completitud científica. La suite ejecuta `584 passed, 1 skipped`;
cobertura de líneas `92.45%`, ramas `85.70%`; Ruff, formato, Mypy y el gate de
ramas pasan.

En `b0517d4` la verificación de artefactos persistidos comprueba también límites
de semillas, evaluaciones, generaciones, población y coherencia del presupuesto
antes de aceptar un checksum válido. La suite ejecuta `587 passed, 1 skipped`;
cobertura de líneas `92.45%`, ramas `85.73%`; Ruff, formato, Mypy y el gate de
ramas pasan.

En `13e98e4` `LLaMEAConfig` valida estrictamente `accept_equal` como booleano,
evitando que enteros sean interpretados silenciosamente como políticas de
aceptación. La suite ejecuta `587 passed, 1 skipped`; cobertura de líneas
`92.46%`, ramas `85.75%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `f3f54b0` los artefactos de feedback LLaMEA rechazan identidades de
candidatos y contextos vacíos o compuestos solo por espacios. La suite ejecuta
`587 passed, 1 skipped`; cobertura de líneas `92.46%`, ramas `85.75%`; Ruff,
formato, Mypy y el gate de ramas pasan.

En `1324b49` el análisis por símbolo caracteriza reglas sin alternativas como
no productivas sin fallar al calcular probabilidades de expansión. La suite
ejecuta `588 passed, 1 skipped`; cobertura de líneas `92.46%`, ramas `85.77%`;
Ruff, formato, Mypy y el gate de ramas pasan.

En `d3bf116` los modelos probabilísticos de gramáticas manejan reglas vacías
como no reproductivas y con terminación cero, y el radio espectral rechaza
matrices no finitas. La suite ejecuta `590 passed, 1 skipped`; cobertura de
líneas `92.48%`, ramas `85.84%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `1f9ae1f` las capacidades de MOEA validan también el número de restricciones
del problema y rechazan ejecutar adaptadores que no declaran soporte para
problemas restringidos. La suite ejecuta `591 passed, 1 skipped`; cobertura de
líneas `92.50%`, ramas `85.89%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `4673d6e` se descompusieron las iteraciones del modelo probabilístico de
terminación y las validaciones de respuestas LLM, reduciendo la complejidad
ciclomática sin cambiar sus contratos. El análisis C901 con umbral 10 pasa.

En `3db27f8` Ruff incorpora C901 con complejidad máxima 10 como quality gate
persistente. La suite ejecuta `591 passed, 1 skipped`; cobertura de líneas
`92.53%`, ramas `85.89%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `7f928ba` los ejecutores de sandbox validan explícitamente el código fuente
textual y la instancia de `SandboxPolicy` antes de entrar en la frontera de
aislamiento, manteniendo el rechazo seguro por defecto. La suite ejecuta `593
passed, 1 skipped`; cobertura de líneas `92.54%`, ramas `85.93%`; Ruff, formato,
Mypy y el gate de ramas pasan.

En `c21c688` el adaptador genérico de problemas valida dimensiones positivas y
enteras antes de construir el objeto pymoo, preservando la independencia entre
problemas compatibles y el adaptador. La suite ejecuta `595 passed, 1 skipped`;
cobertura de líneas `92.56%`, ramas `85.98%`; Ruff, formato, Mypy y el gate de
ramas pasan.

En `3328324` el cargador KC exige dimensiones positivas y encabezados completos,
pero conserva metadatos estructurados autorizados como `max flows` y `seed`.
La suite ejecuta `598 passed, 1 skipped`; cobertura de líneas `92.56%`, ramas
`86.00%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `f0d53ad` la validación de manifiestos rechaza identidades de ejecución y
procedencia compuestas solo por espacios, además de exigir dimensiones
consistentes para soluciones y objetivos. La suite ejecuta `603 passed, 1
skipped`; cobertura de líneas `92.56%`, ramas `86.00%`; Ruff, formato, Mypy y el
gate de ramas pasan.

En `c28fd4b` la procedencia solo incorpora `uv.lock` cuando el directorio raíz
contiene un `pyproject.toml` cuyo proyecto es `llm-mohh`; se ignoran lockfiles
de proyectos ascendientes no relacionados. La suite ejecuta `605 passed, 1
skipped`; cobertura de líneas `92.57%`, ramas `86.08%`; Ruff, formato, Mypy y el
gate de ramas pasan.

En `f68db9d` las pruebas arquitectónicas protegen las fronteras de paquetes:
`problems` no depende de adaptadores o infraestructura, `grammar` no depende de
MOEAs, `ranking` no depende de búsqueda, `operators` no depende de pymoo y la
búsqueda no depende de la CLI. También se verifica la ausencia de ciclos y se
mantiene una prueba negativa que demuestra que una dependencia prohibida hace
fallar la regla. La suite ejecuta `605 passed, 1 skipped`; cobertura de líneas
`92.57%`, ramas `86.08%`; Ruff, formato, Mypy y el gate de ramas pasan.

En `ef5ad60` se verificó la separación del modelo `RankingSnapshot` en un
contrato canónico independiente y se corrigieron los imports de tipos de
ranking y LLM. La suite ejecuta `679 passed, 1 skipped`; cobertura de líneas
`91.90%`, ramas `85.01%`; Ruff, formato y Mypy pasan sobre 120 módulos.

En `c728dda` los registros persistidos de solicitudes LLM validan también el
hash efectivo de modelo, prompt y parámetros. La suite ejecuta `680 passed, 1
skipped`; la prueba focalizada y la suite completa pasan.

En `82ca204` los archivos históricos validan que el frente consolidado y el
nadir coincidan con los frentes individuales antes de publicar un snapshot.
La suite ejecuta `681 passed, 1 skipped`; cobertura de líneas `91.93%` y ramas
`85.01%`.

En `9dc92bf` se prueba que un estado RNG inválido en un checkpoint se rechaza
incluso cuando el contenido tiene un digest recalculado válido. Baseline
reproducido con `uv sync --locked --group dev`: `690 passed, 1 skipped`,
cobertura `91.94%` de líneas y `85.10%` de ramas; Ruff, formato y Mypy pasan.

En `95aef29` el evaluador compartido rechaza resultados MOEA incompletos y
semillas distintas a las solicitadas antes de publicar una evaluación como
completada. Baseline: `692 passed, 1 skipped`, cobertura `91.95%` de líneas y
`85.10%` de ramas.

## Evidencia del commit `c32fe209d57e34c9e852ac5b087e8f03d0448c0b`

Fecha de ejecución: 2026-12-04. Entorno: Python 3.12.2; dependencias verificadas
con `uv sync --locked --group dev`.

Cambios verificados: el ledger de ranking compartido mantiene frentes históricos
y puntúa solo la cohorte activa; el evaluador LLaMEA enlaza cada identidad de
candidato a un fingerprint de contenido, restaura el snapshot activo y valida
checkpoints de forma atómica. GE genera el número configurado de descendientes,
evalúa padres e hijos en la misma cohorte antes del reemplazo y distingue las
entradas enviadas al evaluador de las evaluaciones objetivo reportadas por MOEA.

Evidencia ejecutada sobre este commit:

| Comando | Resultado |
| --- | --- |
| `uv sync --locked --group dev` | PASS |
| `uv run pytest -q` | PASS: 733 passed, 1 skipped |
| `uv run pytest --cov=mohh --cov-branch --cov-report=json:coverage.json -q` | PASS: 733 passed, 1 skipped; líneas 90.69% (4324/4629); ramas 82.86% (1334/1610) |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 194 files |
| `uv run mypy` | PASS: 125 módulos fuente |
| `git diff --check` | PASS |

El umbral de ramas de 85% continúa pendiente; no se presenta como aprobado.
El análisis de tamaño reporta 14 módulos por encima de 150 líneas, incluidos
`search/llamea/search.py` (239), `search/ge/models.py` (205),
`search/llamea/evaluation.py` (169) y `search/ge/search.py` (163). Ruff C901
mantiene el límite ciclomático configurado en 10; esto no sustituye una revisión
de complejidad cognitiva ni justifica fragmentar módulos sin cohesión.

También se ejecutó una búsqueda GE reducida por API, con gramática CX/PMX/OX,
MOEA/D, MQAP sintético de dos objetivos, población 3, una generación y semilla
42. Terminó con fitness finita, 7 entradas de candidatos enviadas al evaluador y
8 evaluaciones objetivo reportadas por MOEA. Es un smoke test funcional, no una
validación de equivalencia científica ni una búsqueda con presupuesto de
investigación. La CLI `mohh run` sigue siendo el flujo clásico y no se contó
como búsqueda GE.

Pendiente inmediato: checkpoint/resume de la búsqueda LLaMEA completa, más allá
del estado del evaluador; revisar los módulos que superan el umbral de tamaño y
elevar cobertura de ramas con pruebas de rutas relevantes. Los artefactos locales
`coverage.json`, `coverage.xml` y `.artifacts/` no forman parte de este commit.

## Evidencia del commit `a099c8a7bcd0f60566c82251819b8c90dce9dda4`

Fecha de ejecución: 2026-12-04. Entorno: Python 3.12.2; dependencias verificadas
con `uv sync --locked --group dev`. Estado evaluado: rama
`desarrollo/caracterizacion-01`; árbol de código limpio al crear el commit.

El evaluador GE ya no vuelve a calcular el ranking para extraer los fitness
después de publicar una cohorte. Se eliminó `_results`, que no tenía lectores y
duplicaba los frentes mantenidos por el ledger. Una prueba cuenta las llamadas
al cálculo del ranking tanto al publicar candidatos como al consultar una
cohorte ya evaluada.

| Comando | Resultado |
| --- | --- |
| `uv sync --locked --group dev` | PASS |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=term-missing --cov-report=json:coverage-current.json` | PASS: 970 passed, 1 skipped; líneas 91.26%, ramas 83.35% |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 239 archivos |
| `uv run mypy` | PASS: 160 módulos fuente |
| `uv run python scripts/check_code_size.py src/mohh` | PASS como reporte; revisión pendiente de módulos por encima de 150 líneas |
| `git diff --check` | PASS |

El objetivo de cobertura de ramas (85%) no se alcanza. El análisis encontró 11
módulos de más de 150 líneas; `search/ge/historical_evaluator.py` mide 171 líneas
y su clase 155. Se mantiene como responsabilidad cohesiva y requiere una revisión
de diseño, sin división mecánica por líneas. La herramienta de tamaño también
reporta funciones por encima de 30 líneas; complejidad cognitiva, duplicación y
fan-in/fan-out no se midieron en esta ejecución.

Esta validación no ejecutó una búsqueda nueva ni establece equivalencia con el
código de referencia. La inspección del código de referencia local sí muestra
que la inicialización rechaza mappings inválidos y fenotipos duplicados, y que
la evolución descarta inválidos/duplicados y reintenta hijos hasta completar la
descendencia; falta caracterizar límites, uso de RNG y diferencias de mapper
antes de habilitar ese perfil en el flujo actual. La asignación de semillas por
orden de instancia también permanece como comportamiento actual, no como
equivalencia científica verificada.

## Evidencia del commit `0c3dd8d57be090a39bf0d63ff717d553a3bb5982`

Fecha: 2026-12-04. Entorno: Python 3.12.2, dependencias fijadas por `uv.lock`.
La cohorte inicial del MOEA y sus objetivos, así como los tiempos de preparación
del adaptador y ejecución de pymoo, se conservan en el esquema `moea-result-2`;
el lector mantiene compatibilidad con `moea-result-1`. La validación comprueba
dimensiones de cohortes y rechaza arrays incompatibles. Los identificadores de
snapshot final ya no dependen de tiempos de pared. La preparación medida es
específica de cada adaptador; `pymoo_run_ns` incluye la captura pasiva de la
cohorte inicial y no representa tiempo de ejecución sin instrumentación.

| Comando | Resultado |
| --- | --- |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 267 archivos |
| `uv run mypy` | PASS: 178 módulos fuente |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-final.json` | PASS: 1,031 aprobadas, 3 omitidas; líneas 90.99%, ramas 82.57% (1,833/2,220) |
| `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run pytest -q tests/integration/test_final_evaluation_real.py` | PASS: 2 pruebas; incluye una llamada al modelo local y evaluación sobre dos instancias reales KC del split test |

La ejecución real produjo 16 corridas de candidatos, 384 evaluaciones objetivo,
los cuatro marcos comparativos y 13 artefactos verificados. Experimento:
`868022221671810474e99cb016006b266013f5b29bf71964ed58f63fcbbf26be`; ejecución:
`.artifacts/final-evaluation-v5/868022221671810474e99cb016006b266013f5b29bf71964ed58f63fcbbf26be/runs/seed-0000000042-5cc0c4109b62`.
Los artefactos son locales y están excluidos de Git. El tiempo de etapa LLaMEA
incluye solicitud y selección; no es latencia pura del proveedor. El gate de
ramas de 85% continúa incumplido. No se afirma equivalencia científica con los
repositorios de referencia ni validez de resultados de investigación.

Medición de tamaño después del cambio: `experiments/persistence.py` 125 líneas;
`experiments/result_validation.py` 166 líneas; diez módulos superan 150 líneas
en el reporte de `check_code_size.py`. El módulo de validación de resultados
queda 16 líneas sobre el umbral de revisión; conserva en una responsabilidad
cohesiva lectura estricta, hash y validación de esquema. No se dividió más para
evitar fragmentación artificial.

## Evidencia del commit `9b3a707` — consolidación de evaluación final

Fecha: 2026-12-04. La observación final identifica separadamente al MOEA
evaluador y a la configuración de evaluación. Cada marco mantiene su escala
independiente y consolida frentes de todos sus MOEAs evaluadores. Los frentes
medianos se seleccionan por candidato, MOEA y configuración, preservando la
mediana superior observada. El snapshot incluye las identidades de generador,
modelo, operador, representante, mutación, probabilidades y muestreo cuando
están disponibles.

Las configuraciones que declaran el mismo `initial_population_group_id` deben
contener exactamente la misma población inicial y objetivos, con forma y tipo
compatibles. El balance también comprueba semilla, tamaño y configuración de
muestreo. El artefacto crudo `final-observations-6` conserva hash, tipo y
configuración/semilla del muestreo. Las validaciones de observación e identidad
se separaron en módulos cohesionados para mantenerlos próximos al umbral de
tamaño sin acoplar el dominio al CLI.

| Comando | Resultado |
| --- | --- |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-final-verified.json --cov-report=term-missing` | PASS: 1,036 aprobadas, 3 omitidas; 90.97% líneas, 82.55% ramas |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 269 archivos |
| `uv run mypy` | PASS: 180 módulos fuente |
| `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run pytest -q tests/integration/test_final_evaluation_real.py` | PASS: 2 pruebas; modelo local y datos KC reservados |

Smoke persistente: dos instancias KC (`KC10-2fl-3rl.txt`,
`KC10-2fl-4rl.txt`), 16 corridas, 384 evaluaciones objetivo, cuatro marcos y
13 artefactos verificados. Experimento
`23712c42f1eac04840315aea0c376ee3bf0d0dab212e4bf3a77787437a5661a4`; corrida
`.artifacts/final-evaluation-multi-moea/23712c42f1eac04840315aea0c376ee3bf0d0dab212e4bf3a77787437a5661a4/runs/seed-0000000042-e955a5cb5daf`.
Los artefactos permanecen locales y fuera del commit.

Las pruebas sintéticas incluyen varios evaluadores en un mismo marco y
comprueban que ambos contribuyen a los límites de normalización, que no se
mezclan medianas entre configuraciones y que una población distinta con el
mismo identificador de cohorte falla. La ejecución local con datos KC sigue
usando un MOEA evaluador; aún falta una corrida real con varios MOEAs. También
siguen pendientes la captura de varios presupuestos en una sola ejecución y la
comparación diferencial de todo el procedimiento con el código de referencia.
La cobertura de ramas no alcanza el gate del 85%; no se declara equivalencia
científica completa.

### Pooling real MOEA/D + NSGA-II — 2026-12-04

Se amplió el smoke con el modelo local `qwen2.5-coder:7b-instruct` para que
cada operador se evalúe mediante MOEA/D y NSGA-II. Cada pareja de instancia y
repetición muestrea una sola población permutacional y la inyecta en ambos
algoritmos; el validador compara los arrays iniciales y sus objetivos. Los
identificadores distinguen el MOEA evaluador, su configuración, el operador y
la repetición. Los dos evaluadores se incluyen en cada consolidado y cada
marco conserva su propia escala.

La corrida utilizó las instancias reservadas `KC10-2fl-3rl.txt` y
`KC10-2fl-4rl.txt`, cuatro candidatos (GE, LLaMEA, CX y PMX), dos repeticiones
y presupuestos nominales 8, 16 y 24. Resultó en 32 ejecuciones, 96
observaciones de presupuesto, 12 snapshots (cuatro marcos por presupuesto) y
768 evaluaciones objetivo reales. El test local pasó y comprobó que cada
snapshot contiene ambos evaluadores, que las poblaciones iniciales están
emparejadas y que los artefactos se verifican.

| Comando | Resultado |
| --- | --- |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-multi-evaluator-coverage.json` | PASS: 1,052 aprobadas, 3 omitidas; 90.53% líneas, 81.78% ramas (1,935/2,366) |
| `MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run pytest -q tests/integration/test_final_evaluation_real.py` | PASS: 2 pruebas, incluida la llamada al modelo local y la evaluación KC con ambos MOEAs |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS: 273 archivos |
| `uv run mypy` | PASS: 184 módulos fuente |

Experimento: `5440cd291de0c7770c2f34facb80d56791ebb91a4e5b1200c24de31ee0c10b68`.
Artefactos locales en `/tmp/pytest-of-jabonsote/pytest-806/`; no se versionan.
Este smoke demuestra integración y pooling en la configuración reducida. No
demuestra equivalencia científica completa con Morales ni sustituye la
evaluación final definitiva. La cobertura de ramas permanece bajo el gate de
85%.

### Diferencial del protocolo final contra Morales — 2026-12-04

Se añadió una prueba diferencial opcional que valida el HEAD del checkout
Morales (`e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1`) y compila directamente
desde ese árbol las funciones de dominancia, `comprobate`, normalización y
hipervolumen utilizadas por la evaluación final. No deriva los valores de
referencia del resultado producido por LLM-MOHH.

La prueba compara frentes tras `comprobate`, límites, frentes consolidados
normalizados, HV de cada ejecución y la selección/normalización del mediano.
Compara los cuatro marcos y dos MOEAs evaluadores. El protocolo original fija
la referencia `[1.1, 1.1]`: la comparación de dos objetivos usa exactamente
esa referencia; las pruebas de tres y cuatro objetivos verifican la extensión
dimensional que repite el valor 1.1. Usa tres y cuatro repeticiones contiguas
para verificar las medianas impar y par. El oráculo rechaza modificaciones
locales en los archivos de referencia relevantes.

| Comando | Resultado |
| --- | --- |
| `MORALES_REFERENCE_ROOT=/tmp/llm-mohh-morales-reference uv run pytest -q tests/test_morales_final_differential.py` | PASS: 5 casos, incluye medianas con cardinalidad impar/par y empates |
| `MORALES_REFERENCE_ROOT=/tmp/llm-mohh-morales-reference MOHH_OLLAMA_MODEL=qwen2.5-coder:7b-instruct uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-final-differential-coverage.json` | PASS: 1,059 aprobadas, 1 omitida; 90.59% líneas y 81.83% ramas (1,936/2,366) |
| `uv run ruff check src scripts tests && uv run ruff format --check src scripts tests && uv run mypy` | PASS: Ruff, formato (278 archivos) y Mypy (184 módulos) |

La prueba requiere un checkout local del commit fijado y se omite si no se
define `MORALES_REFERENCE_ROOT`; no añade una dependencia de runtime. Cubre el
procedimiento matemático final con observaciones sintéticas, no la ejecución
completa de solvers del repositorio original ni una equivalencia integral de
la búsqueda GE.

La suite combinada produjo además el smoke local de 32 ejecuciones, 96
observaciones, 12 snapshots y 768 evaluaciones objetivo. Artefactos de esa
corrida: `/tmp/pytest-of-jabonsote/pytest-815/`; permanecen fuera del repositorio. El gate de
cobertura de ramas continúa en 85% y todavía no se demuestra equivalencia de
GE o de las ejecuciones completas de los solvers originales.

## Checkpoints MOEA para varios presupuestos

Se implementó captura pasiva de múltiples fronteras de presupuesto dentro de
una ejecución para MOEA/D, NSGA-II y SMS-EMOA. Por compatibilidad con la
referencia, el presupuesto nominal se convierte a generación mediante
`max(1, presupuesto // tamaño_población)`. No significa que el contador real de
evaluaciones alcance ese nominal; por ello cada checkpoint conserva ambos
valores y expone `captured`, no una afirmación de umbral alcanzado. Los
presupuestos que caen en la misma generación comparten el snapshot, y los que
quedan fuera de las generaciones ejecutadas permanecen explícitamente sin
captura.

Los resultados serializados conservan checkpoints, frentes, soluciones,
generación, contador real y población. El puente de evaluación produce una
observación por presupuesto capturado; los cuatro marcos y su persistencia se
calculan de forma independiente por presupuesto. Un conjunto de observaciones
crudas puede apuntar a todos sus snapshots mediante hash.

Validación final: 1,052 pruebas aprobadas, 3 omitidas; 90.53% de cobertura de
líneas y 81.78% de ramas. Ruff, formato (273 archivos) y Mypy (184 módulos)
pasan. La cobertura de ramas permanece bajo el gate del 85%.

El smoke con `qwen2.5-coder:7b-instruct` capturó tres presupuestos nominales
(8, 16 y 24 evaluaciones) desde cada una de 16 corridas MOEA/D sobre dos
instancias KC reales reservadas. Produjo 48 observaciones, 12 snapshots de los
cuatro marcos y 384 evaluaciones objetivo reales en total. Se verificó que cada
observación conserva el presupuesto nominal, la generación, el número real de
evaluaciones y la identidad común de la corrida. La serie tolera reintentos de
publicación con contenido idéntico y rechaza conflictos. Los artefactos de esta
prueba se guardaron bajo el directorio temporal de pytest.

Las pruebas de composición muestran que la captura no altera las trayectorias
de MOEA/D, NSGA-II ni SMS-EMOA. La ejecución con instancias KC usa MOEA/D; aún
falta la comparación real con varios MOEAs evaluadores y la equivalencia
diferencial completa contra la implementación científica fijada. El smoke
reducido valida integración y trazabilidad, no calidad experimental final.

### Regeneración acotada de mappings inválidos en GE

Se compararon las políticas de inicialización y variación con el checkout local
fijado de Morales. GE ahora descarta resultados de `map_genome` marcados como
inválidos y vuelve a muestrear en ambas etapas. `rejection_attempt_factor`
queda serializado dentro de `GESearchConfig`, checkpoint schema 11 y forma
parte de la identidad `ge-search-4` verificada al reanudar. La inicialización
cuenta rechazos, no muestras válidas, como RVD: el original permite hasta
`30 × población` candidatos inválidos o duplicados. El límite de descendencia
es una salvaguarda de ingeniería: el original no limita sus reintentos.

El rechazo de fenotipos duplicados es configurable y forma parte de la identidad
del experimento. La validación funcional usa el intérprete de primitivas
confiables, una pareja fija de permutaciones y un RNG local; descarta candidatos
que fallen, produzcan descendientes inválidos o modifiquen padres. Este control
es determinista, pero no reproduce literalmente la prueba aleatoria de dos
permutaciones del código original. Cada intento rechazado todavía no se persiste
como evento individual y la búsqueda completa no tiene equivalencia diferencial.
La política nueva se identifica como `ge-search-4`; checkpoints anteriores no
se reanudan con esta dinámica como si fueran equivalentes.

Verificación tras cerrar la identidad de evaluación: 1,076 pruebas aprobadas y
8 omitidas; 90.56% de cobertura de líneas (6,783/7,259) y 81.83% de ramas
(1,964/2,400). Ruff,
formato (281 archivos), Mypy (186 módulos) y `git diff --check` pasan. El gate de
ramas de 85% sigue incumplido. El smoke GE configurado ejecutó y verificó sus
artefactos. Las pruebas de evaluación final ahora rechazan discrepancias de
población inicial aunque las observaciones proporcionen IDs de grupo
diferentes; para datos de test también exigen identidad y configuración de
muestreo, artefacto de operador, mutación, probabilidades y procedencia de
generación aplicable. Un `evaluation_configuration_id` no puede reutilizarse
para distintos parámetros bajo el mismo candidato. Estas verificaciones no
certifican equivalencia científica completa.

El evaluador GE reutiliza el snapshot cuando recibe otra vez la misma cohorte
sin nuevos candidatos; un cambio de cohorte sin evaluaciones nuevas recalcula
los ranks sobre el archivo compartido. Una prueba instrumenta llamadas al
ranker para asegurar este comportamiento y evitar trabajo histórico duplicado.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-ge-final-audit.json` | PASS: 1,074 aprobadas, 8 omitidas; 90.53% líneas (6,764/7,240), 81.74% ramas (1,952/2,388) |
| `uv run mohh search ge run configs/ge-smoke.json --output-dir /tmp/llm-mohh-ge-rejection-smoke-v2` y `uv run mohh search ge verify /tmp/llm-mohh-ge-rejection-smoke-v2` | PASS: run configurado y artefactos verificados |
| `uv run ruff check src scripts tests`; `uv run ruff format --check src scripts tests`; `uv run mypy`; `git diff --check` | PASS: formato (279 archivos), Mypy (185 módulos) |

El gate de ramas de 85% permanece incumplido. Los módulos de generación,
orquestación y población GE miden 62, 151 y 132 líneas. El smoke usa una
configuración sintética reducida y no sustituye la comparación contra el ciclo
de búsqueda original.

### Diagnóstico de agotamiento de descendencia

Cuando la regeneración acotada no completa una generación, `OffspringGenerationError`
expone la generación, el número esperado y producido, los intentos y los
rechazos por mapping inválido, validación funcional y duplicado respecto a los
padres. La excepción sigue siendo un fallo explícito de la búsqueda; no asigna
fitness artificial ni oculta que el presupuesto de reintentos fue insuficiente.
Una prueba fuerza el agotamiento con mappings inválidos y verifica cada campo.

Verificación de este cambio: 1,334 pruebas aprobadas y 7 omitidas; Ruff,
formato de 328 archivos y Mypy de 220 módulos pasan. No se recalculó cobertura
para este cambio puntual; la última medición integral disponible es 89.78% de
líneas y 80.92% de ramas, por debajo de los objetivos de ramas del proyecto.

## Adaptador OpenAI compatible para vLLM

Se añadió `OpenAICompatibleProvider` para endpoints de chat completions usados
por vLLM. Resuelve rutas base con o sin `/v1`, envía el modelo y los parámetros
configurados y conserva modelo reportado, identidad de respuesta, tokens,
latencia, solicitud e intento mediante los contratos compartidos. No introduce
una dependencia de cliente ni acopla el proveedor a LLaMEA o al ranking. Los
campos de protocolo no pueden sobrescribirse desde parámetros de inferencia.
El modelo devuelto por el servidor puede diferir del alias solicitado; se acepta
solo si el hash efectivo de la respuesta la vincula con la solicitud original.

La prueba usa un transporte HTTP simulado; valida request/response, fallos,
timeouts y URLs malformadas. No demuestra conexión a un servidor vLLM real ni
autenticación de endpoints protegidos. Verificación: 40 pruebas de proveedor y
replay aprobadas, Ruff y Mypy (221 módulos) pasan.

## Validación local — evaluación final y snapshots GE — 2026-12-04

El checkpoint GE conserva una sola población MOEA inicial y sus objetivos por
instancia, junto con los decision sets y conteos de cada candidato. El hash del
snapshot incluye dtype, forma y bytes; los datos se validan antes de publicar
el ranking. La restauración comprueba los snapshots al reanudar o verificar.

La evaluación final consolida resultados de varios MOEAs dentro del mismo
marco, valida cobertura entre candidatos, configuraciones, evaluadores,
repeticiones e instancias, y conserva identidades separadas de generador,
operador y evaluador. Los arrays iniciales se deduplican por contenido en el
artefacto crudo (`final-observations-8`). Una instancia con escala degenerada
queda marcada con diagnóstico y no invalida las demás; se conservan las
observaciones crudas. El presupuesto nominal se liga al límite de generación
del callback, y la evaluación con varios presupuestos comprueba continuidad de
la misma ejecución y de su cohorte inicial. `FinalEvaluationPlan` permite
declarar la matriz esperada completa —incluidos evaluadores y configuraciones—,
enlaza cada instancia por SHA-256 y sus ajustes efectivos por `config_id`. El
plan queda persistido como `raw/final-evaluation-plan.json`; el lector offline
lo reconstruye y lo utiliza para verificar los marcos asociados.

El cambio de manejo para escalas degeneradas se identifica como protocolo
`final-hv-v3` y snapshots `final-frame-v5`; los snapshots se calculan con el
orden canónico de observaciones, de modo que permutar la entrada no cambia la
identidad científica. El codec del evaluador GE se separó en módulos para
matrices iniciales y decision sets: el módulo principal bajó de 390 a 220
líneas sin cambiar el payload. El lector offline valida y reconstruye esquemas
7 y 8; también verifica offline los artefactos de marcos y planes.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q` | PASS: 1,184 aprobadas, 8 omitidas |
| `uv run pytest -q --cov=mohh --cov-branch --cov-report=json:/tmp/llm-mohh-coverage-final5.json` | PASS: 1,184 aprobadas, 8 omitidas; líneas 90.0111% (7,504/8,074), ramas 81.37% (2,228/2,738) |
| `uv run ruff check src/mohh tests` | PASS |
| `uv run ruff format --check src/mohh tests` | PASS: 292 archivos |
| `uv run mypy src/mohh` | PASS: 195 módulos fuente |
| `git diff --check` | PASS |
| Diferencial final contra Morales `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1` | PASS: 5 pruebas, incluyendo 2–4 objetivos, mediana y empates |
| Evaluación real reducida con Ollama `qwen2.5-coder:7b-instruct` | PASS: 3 pruebas, sin API de pago |

El umbral de cobertura de ramas de 85% sigue pendiente. La matriz estricta se
valida cuando el experimento proporciona un `FinalEvaluationPlan`; sin ese
contrato, la cobertura solo puede inferirse de las observaciones recibidas. La
comparación diferencial cubre el protocolo final sintético, no la ejecución
completa de búsqueda GE frente al ciclo histórico.

## Persistencia de decision sets GE — 2026-12-04

El contrato de evaluación conserva las soluciones exactas por candidato e
instancia y los conteos `weak_non_dominated`, `unique_solutions` y
`strong_non_dominated`. El checkpoint general pasó a `ge-checkpoint-12`, el
estado del evaluador a `ge-historical-evaluator-6`, la identidad del protocolo
a `ge-search-5` y el manifiesto GE a `ge-run-4`. El manifiesto referencia el
checkpoint; no duplica las matrices. El verificador comprueba el esquema nuevo,
la cobertura completa de candidatos/instancias y la consistencia de los conteos.

| Comprobación | Resultado |
|---|---|
| Pruebas GE focalizadas (`test_permutation_evaluation`, `test_ge_historical_evaluator`, `test_ge_search`, `test_checkpoints`, `test_cli_ge`, `test_cli_ge_resume`) | PASS: 167 aprobadas |
| `uv run ruff check src scripts tests`; `uv run ruff format --check src scripts tests`; `uv run mypy` | PASS: formato (281 archivos), Mypy (186 módulos) |
| Smoke `configs/ge-smoke.json` + `mohh search ge verify` | PASS |
| Copia serializada de un checkpoint de smoke | 5,655 bytes; 5.354 ms de escritura en una medición local |
| Suite completa con cobertura | PASS: 1,088 aprobadas, 8 omitidas; 93.18% líneas, 81.30% ramas |
| Differential final Morales y pruebas de evaluación final | PASS: 34 aprobadas |

La medición corresponde a un checkpoint con 8 candidatos y 14 filas totales de
decision sets; el estado del evaluador ocupó 3,077 bytes. Es una muestra pequeña,
no un benchmark de escalabilidad. Cada snapshot posterior vuelve a serializar
el histórico acumulado, por lo que el costo total de disco crece con generaciones
y candidatos; medir configuraciones grandes antes de caracterizarlas. El gate
de ramas de 85% sigue pendiente; no se excluyeron módulos ni se relajaron
umbrales.

La verificación de artefactos de lectura acepta las combinaciones históricas
contrastadas en el historial (`ge-checkpoint-9/ge-search-1`,
`ge-checkpoint-10/ge-search-2`, `ge-checkpoint-11/ge-search-4`) y la actual
(`ge-checkpoint-12/ge-search-5`). Las versiones antiguas usan una ruta de
verificación de solo lectura; la carga normal para reanudar exige la versión
actual. Los checkpoints anteriores a la versión 9 aún no tienen lector de
migración en este incremento.

# Ejecuciones GE/LLaMEA y bloqueo de sandbox — 2026-12-06

La suite completa pasa (`1,515 passed, 13 skipped`), junto con Ruff, formato,
Mypy (`250` módulos fuente) y `git diff --check`. GE se ejecutó de punta a punta
con `configs/ge-smoke.json`; `mohh search ge verify` devolvió `OK` y publicó el
artefacto de operador `eff1ec31cd64d95d09eeb472066bf05b91d38749c4e470e8728963fc62861639`.

En este host Bubblewrap no puede inicializar namespaces
(`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`). Por ello el
smoke LLaMEA y la evaluación final usaron un adaptador Docker local, no
certificado ni incorporado como backend de producción. Con aislamiento Docker,
LLaMEA completó una iteración con el modelo local `qwen2.5-coder:7b-instruct`:
propuesta `1dbb8f812969c191ef3198f3edce7f8ba8ee20a54fa4ae8ffd62c8d8887ba7b4`
y scores `(1.0, 1.5)`. La evaluación final del marco común procesó cuatro
candidatos (GE, LLaMEA, CX y PMX), cuatro observaciones y cuatro marcos. Los
marcos `all`, `llamea_vs_classics` y `llamea_vs_ge` se publicaron; el marco
`ge_vs_classics` quedó diagnosticado como `invalid_zero_width_scale` en ambos
objetivos. El resultado no se declara aceptado: el adaptador Docker es evidencia
local y el caso degenerado requiere revisión.

## Perfil MOEA/D canónico — 2026-12-08

Se consolidó un perfil común para `moead` en búsqueda y evaluación final:
`N = |w| = 50`, `mu = lambda = 50`, `elite_size = 15`, `generations = 300`,
`neighbors = 10`, `prob_neighbor_mating = 0.9`, `crossover_probability = 1.0`,
mutación apagada por defecto y solo opcional. Los pesos usan Riesz energy con
semilla canónica `1`, cardinalidad independiente del número de objetivos y
proyección al símplex unitario. La ASF/Tchebycheff usa
`max_i |f_i - z_i| / w_i` con `w_i = max(w_i, 10^{-6})`.

La evaluación final dejó de aceptar representantes `Middle` y `Worst`; solo
`Best` forma parte del protocolo final. Las 31 semillas canónicas `0..30` se
persisten en JSON como `moead_profile` y `canonical_final_experiment_seeds`.
NSGA-II y SMS-EMOA tienen pruebas de captura por presupuestos dentro del mismo
marco común.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q` | PASS: `1583` aprobadas, `129` omitidas |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS |
| `uv run mypy` | PASS |
| `mohh search ge run configs/ge-smoke.json` y `verify` | PASS; artefacto GE con `moead_profile` |
| `mohh evaluate final run configs/validation/final-full-smoke.json` con Docker | PASS: `completed`, `48` observaciones y `12` frames |
| Cobertura registrada | `92.43%` líneas, `79.55%` ramas en `/tmp/opencode/coverage-profile2.json` |

Quedan pendientes la fidelidad completa de trayectoria GE (RNG, población
histórica, regeneración), la certificación de un sandbox de producción, el gate
de cobertura de ramas `>=85%` y la aceptación formal del roadmap.

## Defaults GE y LLM canónicos — 2026-12-08

Se fijaron defaults de búsqueda en el perfil compartido y en los contratos de
config:

| Parámetro | Valor |
|---|---:|
| `ge.population_size` | 50 |
| `ge.generations` | 30 |
| `ge.offspring_size` | 50 |
| `ge.elite_size` aislada | 15 |
| `llamea.iterations` | 1500 |

Cuando los descendientes llenan la población (`offspring_size ==
population_size`), los representantes de élite usan hasta 15 operadores en
lugar de cero. Las pruebas y configs de smoke conservan valores pequeños
explícitos para evitar regresiones lentas.

| Comprobación | Resultado |
|---|---|
| `uv run pytest -q` | PASS: `1742` aprobadas, `129` omitidas |
| `uv run ruff check src scripts tests` | PASS |
| `uv run ruff format --check src scripts tests` | PASS |
| `uv run mypy` | PASS |
| `mohh search ge run configs/ge-smoke.json` y `verify` | PASS en `/tmp/opencode/ge-default-smoke` |
| Cobertura registrada | `92.90%` líneas, `81.03%` ramas en `/tmp/opencode/coverage-defaults.json` |
