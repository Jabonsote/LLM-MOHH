# Catálogo de pruebas complementario

Plan, no pruebas ejecutadas. Convención común para cada fila: **entrada/condición** = escenario descrito; **procedimiento** = ejecutar la operación indicada sobre un fixture pequeño aislado, capturar valor/estado/eventos y comparar con el resultado de la fila; **objetivo/requisito** = prefijo y referencia de sección. Los escenarios negativos deben comprobar error tipado y ausencia de efectos secundarios. Se amplía con límites y property-based/fuzz sobre valores malformados. Las rutas/fixtures concretos se fijan antes de cada incremento, con commit y hash de oráculo para SCI. Pruebas de sandbox usan entorno aislado y autorizado, nunca nodos compartidos de producción. Ninguna llama APIs reales por defecto.

## Configuración e identidad — RF-01/13/21, RNF-04/09/14; incremento 04–06

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| CFG-01 | Config completa y `validate` | Aceptada, resuelta. |
| CFG-02 | Falta campo obligatorio | Error con campo y sin ejecución. |
| CFG-03 | Campo desconocido | Error descriptivo. |
| CFG-04 | MOEA incompatible con problema | Rechazo antes de planificar. |
| CFG-05 | Presupuesto negativo/inválido | Error; límite cero según protocolo explícito. |
| CFG-06 | Instancia inexistente | Error antes de ejecución. |
| CFG-07 | Versión de esquema incompatible | Error y sin migración implícita. |
| CFG-08 | Default explícito frente a omitido | Config efectiva igual. |
| HASH-01 | Reordenar claves | `config_id` igual. |
| HASH-02 | Cambiar espacios/comentarios | `config_id` igual. |
| HASH-03 | Cambiar seed | `config_id` distinto. |
| HASH-04 | Cambiar presupuesto | `config_id` distinto. |
| HASH-05 | Cambiar instancia seleccionada | `experiment_id` distinto. |
| HASH-06 | Cambiar contenido de instancia | Hash de datos y experimento distintos. |
| HASH-07 | Backend local/clúster científicamente equivalente demostrado | Mismo `experiment_id`, runs distintos. |
| HASH-08 | Repetir mismo experimento | `run_id` único, sin sobrescritura. |
| HASH-09 | Credenciales en entorno de proveedor | No aparecen en payload, hashes persistidos ni logs. |
| HASH-10 | Resolver dos veces misma config | Identidad efectiva idéntica. |
| HASH-11 | Vectores oficiales RFC 8785, Unicode/números y valores fuera de dominio | Canonicalización conforme o rechazo explícito sin coerción. |
| HASH-12 | Trabajo idéntico en orden distinto | `task_id` idéntico; seed derivada sin dependencia circular. |

## Científicas — RF-03–10/14–16/21, RNF-12; incrementos 01,07–19

Condición inicial de todas: referencia fijada, dataset con hash y configuración/semillas observadas; ejecutar original y nuevo o fixture previamente capturado, con tolerancia solo si el protocolo lo autoriza.

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| SCI-01 | Instancia mQAP y permutación conocidas | Objetivos idénticos al original. |
| SCI-02 | Parejas y estados RNG para CX/PMX | Descendencia y propiedades equivalentes. |
| SCI-03 | MOEA/D pequeño bajo condiciones originales | Frente, estado y evaluaciones equivalentes según oráculo. |
| SCI-04 | Frentes, historia y cohorte original | Ranking y score por instancia idénticos. |
| SCI-05 | Scores empatados y RNG controlado | Fitness, selección y reemplazo equivalentes. |
| SCI-06 | Cooperativo con un MOEA, mismo contexto | Scores, orden, estado y selección individuales idénticos. |
| SCI-07 | Cohorte común con varios MOEAs | Cada ranking individual coincide con su oráculo. |
| SCI-08 | Rankings y agregación aprobada | Resultado conforme a ejemplos independientes. |
| SCI-09 | Llegan candidatos y cambia/no cambia nadir | Actualizaciones y scores originales correctos. |
| SCI-10 | HV exactamente iguales y distintos | Empates individuales por media de posiciones, orden original. |
| SCI-11 | Buscar y luego evaluar final | Estados, marcos e indicadores separados. |
| SCI-12 | Frente 2D de protocolo HV final | Resultado de referencia. |
| SCI-13 | Frente K objetivos aprobado | Resultado equivalente al protocolo autorizado. |
| SCI-14 | Cambiar datos de uno de cuatro marcos | Los otros marcos conservan resultados. |
| SCI-15 | Vacío/NaN/infinito/error original | Mismo comportamiento documentado, sin coerción silenciosa. |
| SCI-16 | Mismo contenido/ID en train y test | Contaminación detectada; excepciones explícitas. |

## Extensibilidad — RNF-01/02/11; incrementos 02–23

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| EXT-01 | Adaptador MOEA ficticio y registro, ejecutar GE | Funciona sin editar GE. |
| EXT-02 | Mismo adaptador, ejecutar LLaMEA simulado | Funciona sin editar LLaMEA. |
| EXT-03 | Instancia nueva en formato soportado con manifiesto | Carga sin editar Python. |
| EXT-04 | Problema ficticio, registro y pruebas | Componentes independientes no modificados. |
| EXT-05 | Problema ficticio con tres objetivos | Contrato procesa K=3. |
| EXT-06 | Problema binario y operador compatible | Sin asumir permutación; incompatibles rechazados. |
| EXT-07 | Agregador ficticio registrado | Sin modificar MOEAs ni ranking original. |
| EXT-08 | Proveedor LLM ficticio | Inyección sin modificar búsqueda. |
| EXT-09 | Backend ficticio | Contrato local de ciclo de vida pasa. |
| EXT-10 | Indicador ficticio | Registro/análisis sin editar algoritmos. |
| EXT-11 | Método de búsqueda ficticio | Consume puerto evaluación sin modificar MOEA/ranking. |
| EXT-12 | Import prohibido/ciclo deliberado | Gate arquitectónico falla; limpio pasa. |

## Persistencia y recuperación — RF-19/21, RNF-08/09/14; incrementos 06,13,22–23

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| PER-01 | Guardar y cargar configuración | Roundtrip de config efectiva. |
| PER-02 | Guardar y cargar resultado | Datos/identidades equivalentes. |
| PER-03 | Validar cada manifiesto | Conforme a versión de esquema. |
| PER-04 | Alterar byte de artefacto | `verify` detecta corrupción. |
| PER-05 | Resultado sin parte obligatoria | No se acepta como completo. |
| PER-06 | Dos runs mismo experimento | IDs distintos y ninguna sobrescritura. |
| PER-07 | Workers escriben concurrentemente | Shards íntegros, un resultado aceptado por tarea/run. |
| PER-08 | Cortar proceso durante escritura | Último estado comprometido legible o fallo explícito. |
| PER-09 | Simular disco lleno | Error visible, sin resultado parcial aceptado. |
| PER-10 | Corromper checkpoint | Rechazo por hash/esquema. |
| PER-11 | Interrumpir tras gen. 5 y recuperar hasta 10 | Coincide con 10 continuas bajo determinismo/replay. |
| PER-12 | Reanudar con tareas ya aceptadas | No volver a ejecutarlas ni contarlas dos veces. |
| PER-13 | Checkpoint de versión incompatible | Error o migración explícita aprobada. |
| PER-14 | Reconstruir reporte solo de artefactos | Mismos indicadores y procedencia. |

## Infraestructura — RF-13/17–19, RNF-06–08/10; incrementos 10,20–22

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| INF-01 | Tareas locales secuenciales | Resultados válidos y trazables. |
| INF-02 | Mismas tareas locales paralelas | Se respetan límite y resultados válidos. |
| INF-03 | Secuencial/paralelo protocolo determinista | Resultados científicos equivalentes. |
| INF-04 | JobSpec válido a adaptador SLURM simulado | Recursos/argumentos correctos y sin inyección. |
| INF-05 | Scheduler inaccesible | Error registrado sin resultado aceptado. |
| INF-06 | Scheduler rechaza job | Estado fallido y presupuesto reconciliado. |
| INF-07 | Simular walltime agotado | Intento interrumpido y recuperable. |
| INF-08 | Terminar worker inesperadamente | Fallo detectado, limpieza y política de reintento. |
| INF-09 | Cancelar experimento activo | Hijos cancelados y estado auditado. |
| INF-10 | Exceso de tareas | Concurrencia global nunca supera límite. |
| INF-11 | Workers que solicitan subworkers | No hay sobresuscripción no autorizada. |
| INF-12 | Reconciliar jobs interrumpidos/duplicados | Un resultado aceptado, nuevos intentos identificados. |
| INF-13 | Local y clúster autorizado, mismo protocolo | Equivalencia científica demostrada o diferencia declarada. |
| INF-14 | CPU/RAM/tiempo inválidos | Rechazo antes de envío. |

## Seguridad y LLM — RF-05/11–13, RNF-05; incrementos 14–16

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| SEC-01 | Operador intenta leer credenciales | Acceso denegado; secreto ausente de salida. |
| SEC-02 | Acceso a archivo externo | Denegado. |
| SEC-03 | Conexión saliente | Bloqueada. |
| SEC-04 | Crear procesos no autorizados | Bloqueados o limitados y terminados. |
| SEC-05 | Bucle infinito | Timeout y limpieza. |
| SEC-06 | Exceder RAM controlada | Límite aplicado, coordinador disponible. |
| SEC-07 | Salida excesiva | Canal acotado y fallo controlado. |
| SEC-08 | Intento de escribir fitness/resultados | Denegado y resultado no aceptado. |
| SEC-09 | Intento de modificar código confiable | Denegado. |
| SEC-10 | Estructuras inválidas | Validación falla antes de evaluar. |
| SEC-11 | Prompt injection en respuesta | Tratado como datos, sin herramientas/credenciales. |
| SEC-12 | Respuesta incompleta/malformada | Error controlado y presupuesto contabilizado. |
| SEC-13 | Secreto simulado en flujo de logs | Detección/redacción conforme política. |
| SEC-14 | Sandbox no inicia o aislamiento falla | Fail-closed, no ejecutar operador. |
| SEC-15 | Archivo/checkpoint malicioso o pickle | Rechazo sin ejecución/deserialización insegura. |
| LLM-01 | Timeout simulado | Estado incierto, política de retry/costo registrada. |
| LLM-02 | Rate limit simulado | Reintento acotado y contabilizado. |
| LLM-03 | Credenciales inválidas | Error explícito sin secreto en logs. |
| LLM-04 | Cuota de consultas agotada | Ninguna consulta adicional. |
| LLM-05 | Cuota de tokens agotada | Ninguna consulta adicional según política. |
| LLM-06 | Reintentos simulados | Cada intento/costo potencial registrado. |
| LLM-07 | Replay de respuesta capturada | Mismo flujo sin proveedor; ausencia produce error. |

## End-to-end — RF-01–21 según flujo; incrementos 10–25

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| E2E-01 | Config → CX/PMX → MOEA | Frentes y manifiestos válidos. |
| E2E-02 | Config → GE → ranking individual | Operador final y trayectoria reproducibles. |
| E2E-03 | Config → LLaMEA simulado → individual | Operador y fitness trazables. |
| E2E-04 | Config → GE → cooperativo aprobado | Ranking y selección trazables. |
| E2E-05 | Config → LLaMEA simulado → cooperativo | Mismo evaluador compartido, salida verificable. |
| E2E-06 | Generación → evaluación final | Cuatro marcos y comparación verificables. |
| E2E-07 | Ejecutar → interrumpir → reanudar → reporte | Equivalencia determinista y reporte íntegro. |
| E2E-08 | Misma config local y SLURM autorizado | Equivalencia solo si protocolo la garantiza. |
| E2E-09 | MOEA ficticio nuevo → registro → ejecución | Flujo completo sin modificar búsqueda. |
| E2E-10 | Instancia nueva → manifiesto → ejecución | Flujo completo sin cambiar código. |

Además de T01–T28 existentes: fuzzear configuración y parsers con límites; ejecutar mutación principalmente sobre ranking, agregación, identidad, presupuestos, checkpoint y estados; registrar mutantes equivalentes y supervivientes. Benchmarks usan fixtures controlados y no sustituyen regresión científica. Arquitectura/seguridad en CI según entorno disponible; las pruebas reales de SLURM/sandbox permanecen gates de entorno/release, no se declaran aprobadas por mocks.

## Gramáticas, mapper y operadores — RF-03/04/13/21, RNF-01/02/05/12; incrementos 01,08,12,15

La convención de entrada/procedimiento del inicio se aplica a cada fila. Para MAP/PRI/OPR usar referencia Morales fijada, entorno y RNG capturados, entradas pequeñas y comparar también excepción, aliasing y estado RNG cuando corresponda.

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| GRM-01 | Cargar BNF original y comparar reglas | Mismas producciones y orden. |
| GRM-02 | Referencia a no terminal inexistente | Error descriptivo. |
| GRM-03 | Primitiva ausente del registro | Error antes de búsqueda. |
| GRM-04 | Inicio inexistente o BNF vacío | Rechazo descriptivo. |
| GRM-05 | Ciclo sin derivación terminal | Detectado sin bucle infinito. |
| GRM-06 | Gramática recursiva productiva | Aceptada. |
| GRM-07 | Reordenar alternativas de una regla | Identidad experimental distinta. |
| GRM-08 | Registrar primitiva y producción | Funciona sin editar mapper. |
| GRM-09 | Cambiar BNF o incorporar gramática | Nuevo espacio, sin editar Python ni GE. |
| GRM-10 | Argumento de estrategia incompatible | Rechazo antes de iniciar búsqueda. |
| MAP-01 | Mismo genoma/gramática/config que original | Fenotipo idéntico. |
| MAP-02 | Trazar expansión y consumo | Mismo orden y codones usados. |
| MAP-03 | Genoma corto, fronteras de wraps | Resultado y contadores del oráculo. |
| MAP-04 | Profundidades en/sobre límite | Mismo comportamiento original. |
| MAP-05 | Genoma inválido y vacío | Mismos valores o excepciones observados; no convertir NaN silenciosamente. |
| MAP-06 | Expandir producción unitaria | Consume codón igual que original. |
| MAP-07 | Árboles de distintas ramas | Conteo de nodos/depth igual al oráculo. |
| PRI-01 | Primitivas activas y padres controlados | Salidas, mutaciones y aliasing equivalentes. |
| PRI-02 | Primitivas aleatorias con estado RNG guardado | Salida y estado posterior equivalentes. |
| PRI-03 | Composición anidada con retornos tupla | Semántica `verify_inputs` y orden equivalentes. |
| OPR-01 | Interpretar fenotipo admisible | Misma salida que original con RNG fijado. |
| OPR-02 | Fenotipo que retorna tupla/array, natural/real | Dos descendientes según original. |
| OPR-03 | Adaptador pymoo con matriz pequeña | Dimensiones/salida equivalentes, límites caracterizados. |
| OPR-04 | Expresión no autorizada | Rechazo seguro sin ejecución arbitraria. |
| E2E-GRM-01 | BNF modificado → GE → MOEA → persistencia | Flujo funcional, hash de gramática y procedencia guardados; primitivas confiables o sandbox validado. |

## Split 80/20 y compatibilidad CLI — RF-01/04/05/15/17/21; incrementos 07,12,16,19,23

| ID | Entrada y operación | Resultado esperado |
|---|---|---|
| DATA-01 | Ejecutar GE y LLaMEA con un manifiesto | Misma lista ordenada de train y mismo hash del split. |
| DATA-02 | Split con solapamiento de ID/contenido o alias ambiguo | Detección y bloqueo o excepción científica explícita. |
| DATA-03 | Cambiar bytes de instancia | Verificación de hash falla. |
| DATA-04 | Manifiesto 80/20 del universo fijado | Conteos y criterio de redondeo acordados, sin asumir universo distinto. |
| DATA-05 | Cambiar afiliación de una instancia | `split_sha256` e identidad experimental distintos. |
| DATA-06 | Espía de evaluación de fitness y ranking | Ninguna instancia test es accesible durante búsqueda. |
| DATA-07 | Inspeccionar prompts/feedback y ajuste | Test no interviene. |
| DATA-08 | Agregar instancia al dataset físico | Split histórico no cambia sin nueva versión. |
| DATA-09 | Planificar local y clúster | Misma lista y hashes. |
| CLI-01 | `mohh-generate` con defaults o flags heredados | Config resuelta equivalente al original. |
| CLI-02 | `--models MOEAD,NSGAII` individual | Dos búsquedas independientes. |
| CLI-03 | Misma lista con `--ranking global` | Una búsqueda cooperativa, solo con estrategia aprobada. |
| CLI-04 | `mohh-evaluate` con models/solvers distintos | Models selecciona operadores, solvers MOEAs de evaluación. |
| CLI-05 | `mohh-run` sin `--full` | Error previo a cualquier ejecución. |
| CLI-06 | `mohh-run --full` con overrides compartidos | Mismo mapeo de overrides a generación/evaluación. |
| CLI-07 | `--eval-budgets 10k:6,30k:18` | Etiquetas/enteros traducidos, snapshots originales caracterizados. |
| CLI-08 | Importar `*_operators.txt` Best/Middle/Worst con `:` en expresión | Orden y expresión preservados, sin ejecutar ni alterar archivo. |
| CLI-09 | Comandos nuevo/heredado equivalentes | Mismos casos de uso y config científica resuelta, no código duplicado. |

## Ranking compartido y feedback LLaMEA — RF-04–11/21; incrementos 11,12,14,16,18

En todas las filas usar fixtures mínimos, referencia Morales fijada, respuestas LLM simuladas o registradas y snapshot identificable; ninguna llamada real. Individual/global usa mismo evaluador y el split 80/20 aprobado, sin sustituir instancias del baseline histórico.

| ID | Entrada y procedimiento | Resultado esperado |
|---|---|---|
| LL-GE-01 | Misma semántica de operador, semillas, población inicial, MOEA e instancia desde ambos métodos | Frentes, HV y contadores equivalentes. |
| LL-GE-02 | Resultados crudos/cohorte/estado idénticos desde GE y LLaMEA | Ranking y fitness científica idénticos. |
| LL-GE-03 | Resolver split para ambas búsquedas | Mismo manifiesto y lista efectiva train; test reservado. |
| LL-GE-04 | Inyectar evaluador espía en ambas búsquedas | Ambas invocan el mismo contrato/implementación configurada. |
| LL-RANK-01 | Incorporar candidato a cohorte controlada | Rankings de todos los comparados recalculados en snapshot común. |
| LL-RANK-02 | Agregar frente que modifica el punto de referencia | Recalcular los valores HV históricos según el procedimiento de búsqueda fijado y registrar un snapshot nuevo. |
| LL-RANK-03 | Comparar fitness de dos snapshots incompatibles | Comparación prohibida o recálculo en cohorte aprobada. |
| LL-RANK-04 | Seleccionar con ranks 1 y 2 en mismo snapshot | Preferir 1, incluyendo adaptador de maximización. |
| LL-RANK-05 | Empates exactos de HV | Promedio de posiciones según original. |
| LL-RANK-06 | Cooperativo con un MOEA, mismo estado y cohorte | Fitness, orden y selección equivalentes a individual. |
| LL-RANK-07 | Consultar best-so-far histórico | No comparar con score actual sin snapshot común. |
| LL-FB-01 | Feedback desactivado y evaluador espía | Evaluación y selección siguen funcionando. |
| LL-FB-02 | Formatear feedback desde snapshot conocido | Texto enlazado al snapshot correcto, sin recálculo. |
| LL-FB-03 | Examinar todos los mensajes LLM | Ninguna instancia test ni sus resultados. |
| LL-FB-04 | Activar/desactivar feedback con resultados fijos | Fitness/snapshot no cambian. |
| LL-FB-05 | Auditar prompt sin feedback | Sin scores en resúmenes, historia, memoria ni señales derivadas. |
| LL-REG-01 | Fixtures de adaptaciones aprobadas de cluster | Equivalencia al protocolo histórico identificado, no confundir con baseline Morales. |
| LL-E2E-01 | LLaMEA individual con feedback y LLM simulado | Ranking, selección y feedback trazables. |
| LL-E2E-02 | LLaMEA individual sin feedback | Ranking/selección activos, sin fuga de score al prompt. |
| LL-E2E-03 | LLaMEA global con feedback y agregación aprobada | Snapshots por MOEA y global correctos. |
| LL-E2E-04 | LLaMEA global sin feedback y agregación aprobada | Misma política científica, sin feedback. |
| LL-E2E-05 | Interrumpir LLaMEA con replay y recuperar | Misma trayectoria determinista bajo respuestas registradas. |
| LL-PAIR-01 | Padre/hijo y frentes conocidos en I instancias, sin fallos | Fitness del ranking común equivale a `(W+2L+1.5T)/I` y selección a `W>L`, si se aprueba política pareada. |
| LL-PAIR-02 | HV padre/hijo empatados exactamente en todas las instancias | Ambos rank 1.5; conservar padre si se aprueba esa regla. |
| LL-PAIR-03 | Hijo rechazado deja puntos no dominados nuevos | Archivo conserva puntos; cohorte siguiente excluye hijo y nadir refleja historia. |
| LL-PAIR-04 | Padre cacheado bajo otro presupuesto, seed o inicialización | Prohibir reutilización de resultados incompatibles. |
| LL-PAIR-05 | Tres MOEAs, iguales instancias, victorias mixtas | Con agregación candidata aprobada, media M×I y mayoría global correctas, sin mezclar archivos; un MOEA recupera individual. |
| LL-PAIR-06 | Instancia sin frente o NaN y presupuesto agotado | Registrar fallo y aplicar solo política aprobada; no comparar como empate silencioso. |
| LL-REG-02 | Frente vacío de un solo participante y otro válido en evaluación batch histórica | Caracterizar si se excluye por candidato y si el participante único recibe rank 1; registrar denominadores y error. |
| LL-REG-03 | Marco degenerado frente a error en `_evaluate_code` | Distinguir exclusión de instancia para toda la cohorte de fallo global de candidato, conforme a oráculo de cluster. |
| LL-REG-04 | Incumbente reevaluado y descendiente rechazado | Contrastar score del objeto, `best_so_far.json` y snapshot; no interpretar puntuación guardada como actual sin evidencia. |
| LL-REG-05 | Frentes donde referencia normalizada 1.1 y nadir crudo difieren | Comparar ambos protocolos con oráculos; conservar ejemplo únicamente si demuestra diferencia numérica u ordinal. |
