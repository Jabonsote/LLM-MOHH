# Checkpoint de continuidad — 2026-12-05

## Estado del repositorio

- Rama: `desarrollo/caracterizacion-01`.
- Último commit local: evaluación parcial, procedencia y auditoría LLaMEA.
- Cambios posteriores sin commit: ninguno intencional; artefactos de cobertura
  locales no versionados permanecen en el árbol.
- No incluir `.artifacts/`, `coverage-current.json`, `coverage.json` ni
  `coverage.xml` en commits.
- Última suite completa: 1,266 aprobadas y 7 omitidas; líneas 90.16%, ramas
  81.51%; Ruff, formato y Mypy sobre 215 módulos pasan.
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
- El uso de operadores GE/LLaMEA por medio de la CLI sigue bloqueado hasta tener
  artefactos fiables y un resolvedor que verifique su contenido.

## Qué falta de la propuesta original

### A. Evaluación final y protocolo científico

- Terminar de integrar los cuatro marcos con operadores GE/LLaMEA reales y todos
  los representantes/configuraciones requeridos.
- Separar de manera estable identidad de candidato, artefacto del operador,
  configuración de evaluación, ejecución, observación y snapshot.
- Ligar `operator_artifact_id` al hash del código/artefacto que se ejecuta;
  impedir que un resolver asocie el mismo ID a contenido diferente.
- Añadir interrupción/reanudación al caso `partial` y comprobar que continúa
  procesando celdas independientes tras un checkpoint faltante.
- Registrar resultados inválidos por marco/instancia/presupuesto degenerado sin
  omitirlos silenciosamente ni perder resultados válidos de otras instancias.
- Asegurar que una ejecución capture varios presupuestos sin repetir búsquedas;
  fijar semántica de `n_gen`, `n_eval`, presupuesto no alcanzado y estado final.
- Verificar igualdad de poblaciones iniciales efectivas conforme a cada
  protocolo, incluidos tamaños y objetivos; el sampler actual es una variante,
  no una reproducción demostrada de Morales.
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
2. Verificar diferencialmente semillas y poblaciones iniciales; cerrar política,
   reintentos y contabilidad de mappings GE inválidos.
3. Añadir transiciones de fallo LLaMEA: preservar incumbente, registrar errores
   de candidato/infraestructura y continuar sin asignar fitness ficticio.
4. Añadir interrupción/reanudación y continuidad de celdas al caso `partial`.
5. Completar strong priors, create/refine, feedback activo/inactivo y
   persistencia de cada comparación en el mismo snapshot.
6. Diseñar artefactos de operador content-addressed y resolver seguro; conectar
   GE/LLaMEA exportados con sandbox IPC, sin ejecutar código en el coordinador.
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
