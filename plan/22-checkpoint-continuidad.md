# Checkpoint de continuidad — 2026-12-06

## Estado del repositorio

- Rama: `desarrollo/caracterizacion-01`.
- HEAD: `f31f2c1`.
- El árbol de trabajo contiene cambios sin commit en la evaluación final,
  muestreo inicial, clasificación de fallos LLaMEA y reanudación de celdas
  parciales. Preservarlos; no se creó commit ni se hizo push.
- No incluir `.artifacts/`, `coverage-current.json`, `coverage.json` ni
  `coverage.xml` en commits.
- En el incremento de reanudación: 25 pruebas focalizadas aprobadas, Ruff y
  formato limpios, Mypy en 238 módulos fuente y `git diff --check` aprobados.
  La suite completa no se repitió; las condiciones de la última suite completa
  están registradas en `docs/validation/local-validation.md`.
- Reporte: `docs/validation/local-validation.md`; progreso formal: 0/26
  incrementos aceptados.
- Auditoría ampliada de LLaMEA y marco común:
  `plan/23-auditoria-llamea-y-marco-comun.md`.

## Trabajo realizado en la etapa

- Configuración estricta del caso de uso de evaluación final, preflight de
  dataset/split/solvers/matriz y composición configurable de candidatos y
  evaluadores.
- Parser, contratos, resolución de instancias, evaluadores y validación
  separados en módulos pequeños.
- Orquestador de evaluación refactorizado de 257 a 95 líneas. Ejecución de
  celdas: 143 líneas. Persistencia de evidencia por ejecución: 49 líneas.
- Identidad explícita de método generador, modelo/solver generador, operador,
  representante, solver evaluador, mutación, probabilidades, instancia,
  repetición y presupuesto.
- Validación de emparejamiento de población inicial y resultados por
  configuración.
- Evidencia serializada por ejecución y presupuesto, incluidos estados de
  checkpoint `captured` y `not_captured`.
- Checkpoints parciales integrados de punta a punta: observaciones disponibles
  persisten, el run queda `partial` y no se emiten snapshots incompletos.
- Procedencia de software capturada automáticamente en nuevas corridas.
- Feedback activo se agrega al prompt efectivo; configuración de feedback que
  no puede llegar al proveedor se rechaza. Falta verificar el test de no fuga.
- GE publica los representantes `Best/Middle/Worst` como artefactos
  content-addressed; el verificador enlaza representante, candidato, fenotipo y
  hash, y rechaza contenido alterado o no indexado.
- La CLI final acepta directorios de artefactos GE/LLaMEA. El almacén común
  verifica hashes y límites de ruta; GE usa primitivas confiables y LLaMEA se
  resuelve como fuente inerte para el adaptador aislado.
- Candidatos distintos pueden compartir un `operator_artifact_id`; solo el
  `candidate_id` debe ser único.
- Los runs parciales ahora se pueden reanudar mediante
  `mohh evaluate final resume RUN_DIR --output-dir OUTPUT_DIR`. Se valida la
  configuración, el plan, los artefactos, estados, checkpoints e identidades
  antes de ejecutar. Solo se reutilizan celdas completas; las incompletas se
  repiten completas con su semilla original y un número de intento nuevo.
- Los intentos previos se conservan para auditoría; las observaciones del
  intento incompleto no se mezclan con el nuevo. La reanudación crea un run
  independiente, conserva lineage y no modifica la fuente. Se admiten runs
  legacy sin número de intento y parciales sin observaciones.
- `llamea-result.json` conserva ahora política, snapshot, valores, motivo y
  etapa/causa de reparación de cada feedback. Pruebas activas, deshabilitadas y
  de reintento confirman persistencia; el prompt activo incluye el ID del
  snapshot, y el deshabilitado no incluye scores. Siguen pendientes priors
  fuertes, estrategias `create/refine` y filtraciones indirectas por historial.
- Strong priors: `strong_priors` es una lista opcional de rutas relativas
  validadas. El candidato inicial y los priors se evalúan en una cohorte;
  se selecciona el score mínimo con desempate estable y se persisten hashes,
  scores, snapshot y costo. El seleccionado se vuelve a evaluar como
  `llamea:initial`, sin reutilizar el score previo. Screening/reanudación y
  estrategias `create/refine` siguen pendientes.
- Prueba CLI run/resume de extremo a extremo: 3 celdas reutilizadas, 1
  reintentada y run completado. El ejecutor de sandbox se sustituyó por un doble
  determinista; esto no certifica Bubblewrap ni continúa el estado interno del
  MOEA. Validación focalizada: 25 pruebas; Ruff, formato, Mypy en 238 módulos
  fuente y `git diff --check` pasan.
- El ciclo LLaMEA productivo y la comparación integral con Morales siguen
  pendientes. Progreso formal: 0/26 incrementos aceptados.

## Qué falta de la propuesta original

### A. Evaluación final y protocolo científico

- Terminar de integrar los cuatro marcos con operadores GE/LLaMEA reales y todos
  los representantes/configuraciones requeridos.
- Separar de manera estable identidad de candidato, artefacto del operador,
  configuración de evaluación, ejecución, observación y snapshot.
- Ligar `operator_artifact_id` al hash del código/artefacto que se ejecuta;
  impedir que un resolver asocie el mismo ID a contenido diferente.
- La reanudación de runs `partial` ya repite la celda incompleta con su semilla
  original y conserva las completas. No reanuda el estado interno del solver;
  falta demostrar equivalencia experimental y continuar la comparación
  integral con Morales.
- Registrar resultados inválidos por marco/instancia/presupuesto degenerado sin
  omitirlos silenciosamente ni perder resultados válidos de otras instancias.
- Asegurar que una ejecución capture varios presupuestos sin repetir búsquedas;
  fijar semántica de `n_gen`, `n_eval`, presupuesto no alcanzado y estado final.
- Se encontró un corpus externo candidato de 4 instancias × 31 repeticiones,
  con 105 permutaciones válidas de 30 elementos por población. Las funciones
  generadoras coinciden con la referencia, pero la copia no conserva Git,
  lockfile ni manifiesto de ejecución; el usuario decidió esperar evidencia
  completa. No importar el corpus ni atribuirle equivalencia oficial.
- Verificar igualdad de poblaciones iniciales efectivas conforme a cada
  protocolo, incluidos tamaños y objetivos; el sampler sembrado actual es una
  variante, no una reproducción demostrada de Morales.
- Caracterizar inválidos/duplicados GE con el oráculo: el original rechaza
  mappings inválidos y fenotipos repetidos en inicialización; en offspring
  rechaza inválidos y duplicados contra los padres, pero no entre hermanos.
  La política local coincide cuando se activa, aunque RNG, defaults y límites
  de reintento difieren; falta validar trayectorias antes de afirmar equivalencia.
- Completar pruebas diferenciales contra el checkout fijado de Morales para
  consolidado, `comprobate`, límites, normalización, referencia HV, mediana
  superior, casos degenerados y persistencia. La prueba existente de funciones
  finales no prueba el algoritmo de búsqueda completo.
- Completar procedencia con backend/versión/configuración efectiva de cada
  solver y comprobar reanálisis en el entorno registrado.
- Verificar exportación `.pof` o formato interoperable y reconstrucción offline
  de resultados individuales y agregados.

### B. GE y caracterización gramatical

- Completar la prueba diferencial del ciclo GE frente a Morales: inicialización,
  selección, cruce, mutación, regeneración, inválidos, duplicados, reemplazo,
  semillas y orden de evaluación.
- Resolver explícitamente la política de mapping inválido y medir su efecto;
  todavía no se acepta una política científica definitiva.
- Validar que las semillas alcanzan realmente inicialización, variación y MOEA
  de manera reproducible, conservando el emparejamiento experimental.
- Completar métricas históricas de Morales: pareto set/front, soluciones únicas,
  weak/strong non-dominated, momento de cálculo y persistencia real.
- Completar caracterización estática/dinámica propuesta: métricas por símbolo,
  probabilidades, matriz de reproducción, terminación, dependencias, diversidad
  fenotípica/semántica, localidad, neutralidad, ripple, random walk, bloat,
  inicializadores alternativos y transformaciones gramaticales.
- Validar que la instrumentación no modifica decisiones, RNG ni orden lógico.

### C. LLaMEA, modelos y ejecución segura

- Implementar y persistir un ciclo de búsqueda LLaMEA de producción que use el
  ranking histórico compartido; el smoke actual no basta.
- Recuperar y verificar los proveedores realmente soportados (incluidos Ollama y
  vLLM), endpoints, parámetros, retries/timeouts, uso/costo de tokens, respuestas,
  prompts, priors, historial, feedback y reanudación.
- Añadir exportación versionada/content-addressed de código de operador y
  genealogía de LLaMEA.
- Definir IPC/proxy para ejecutar operadores generados dentro del sandbox y
  validar límites, timeout, memoria, red, filesystem, protocolo y errores.
- Integrar generación, extracción, validación, semántica, MOEA, selección,
  feedback y exportación end-to-end, usando modelo local pequeño y sin llamadas
  de pago.
- No ejecutar código generado en el proceso coordinador ni permitir que el
  proveedor LLM conozca ranking/evaluadores.

### D. Caracterización compartida, persistencia y estadísticas

- Usar un mismo evaluador semántico para operadores clásicos, GE y LLaMEA:
  validez, clones, distancias, herencia, reproducibilidad, firmas y recursos.
- Persistir todos los datos originales, poblaciones/cohortes pre y post
  reemplazo, archivos históricos, nadir, ranking, genealogía, costos, recursos,
  prompts y respuestas suficientes para reanalizar sin repetir MOEA/LLM.
- Completar checkpoints y equivalencia continua frente a reanudada, incluido
  estado RNG y trabajos interrumpidos.
- Implementar análisis estadístico con unidad experimental correcta,
  intervalos, tamaños de efecto, corrección múltiple y datos individuales.
- Generar reportes verificables por gramática, modelo, experimento y marco;
  separar métricas exploratorias del fitness y de la evaluación final.

### E. Roadmap de sistemas pendiente

- Cerrar GE y LLaMEA antes de aceptar NSGA-II/SMS-EMOA como métodos generadores.
- Completar ranking cooperativo, evaluación final integral y comparación de los
  cuatro marcos sobre el conjunto real reducido solicitado.
- Completar paralelismo, SLURM y recuperación distribuida solo después de
  estabilizar los flujos secuenciales y demostrar equivalencia.
- Ejecutar benchmarks pequeños con datos reales y perfiles reducidos; después
  justificar experimentos completos. No usar el test para diseño o feedback.
- Superar gate de cobertura de ramas del 85% (actual 81.47%) y mantener el gate
  de líneas del 90% sin inflar pruebas ni excluir código crítico.
- Revisar complejidad de `final_plan_validation.py`,
  `final_observation_validation.py` y otros módulos grandes; priorizar recortar
  responsabilidades reales sin fragmentación artificial.

## Siguiente secuencia al reanudar

1. Revalidar estado, suite, cobertura, Ruff, formato, Mypy, arquitectura y
   `git diff --check` sobre el árbol al reanudar.
2. Verificar diferencialmente semillas y poblaciones iniciales; registrar la
   política observada de mappings inválidos/duplicados GE y resolver sus
   desviaciones de RNG, defaults y reintentos antes de afirmar equivalencia.
3. Las fallas de generación LLaMEA ya se checkpointan. Ahora los errores del
   evaluador se clasifican con etapa e IDs, preservan el último checkpoint
   completo y no asignan fitness. Definir recuperación solo tras clasificar
   errores transitorios y comprobar que el MOEA no dejó efectos parciales.
4. Implementado: reanudación por celda del caso `partial`, con CLI, validación
   de evidencia y lineage. La recuperación no restaura el estado del solver.
5. Implementado parcialmente: feedback activo/inactivo con metadata y
   reintentos; screening conjunto de priors con persistencia de scores y
   selección. La recuperación de un screening `failed`/`interrupted` valida
   identidad, hashes y contexto, crea un run con lineage y reinicia la cohorte
   completa sin reutilizar scores parciales. `KeyboardInterrupt` se registra
   como `interrupted`; los runs con screening terminado o estado `running` no
   se reanudan. Siguen pendientes estrategias `create/refine`, filtraciones
   indirectas y reanálisis de cada comparación.
6. Completo en parte: GE/LLaMEA exportados se resuelven desde artefactos
   verificados y la evaluación final usa intérprete GE confiable o adaptador
   LLaMEA aislado. Falta validar IPC/sandbox extremo a extremo y el ciclo de
   producción completo.
7. Probar evaluación final reducida con instancias reales reservadas y menos
   repeticiones/presupuestos, separada del entrenamiento.
8. Ejecutar comparación diferencial autorizada de búsqueda y evaluación final
   contra Morales; actualizar evidencia reproducible.
9. Cerrar cooperación histórica por MOEA/instancia y equivalencia single-MOEA.
10. Solo después ampliar caracterización y métodos evaluadores restantes.

## Porcentaje y criterio de avance

- Estado formal del roadmap: **0/26 incrementos aceptados (0%)**. No cambiar
  este valor hasta satisfacer sus criterios de aceptación y registrar evidencia.
- Estimación orientativa de la línea de trabajo de evaluación final: **~75%** en
  la composición, normalización y persistencia básica; falta resolver artefactos
  generados reales, protocolo completo y diferencial.
- Meta global del sistema: **no se declara un porcentaje de terminación**. Los
  incrementos tienen tamaño y dependencia distintos y falta cerrar los flujos
  GE/LLaMEA end-to-end; promediar tareas daría una precisión ficticia.
