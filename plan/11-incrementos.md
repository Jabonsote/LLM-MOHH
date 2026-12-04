# Roadmap incremental operativo

Complementa las fases 00–12 de `05-fases.md`; no cambia su objetivo de fidelidad ni su Definition of Done. **Estado: 0/26 incrementos aceptados**. La auditoría está iniciada y parcialmente documentada, no aprobada. Cada fila es un incremento verificable de extremo a extremo en su alcance. Aplican siempre: requisito y contrato, prueba previa, implementación mínima, verificación, docs rastreadas cuando se aprueben, métricas disponibles, rollback sin pérdida de resultados, y commit independiente únicamente al comenzar desarrollo y cuando se solicite.

Esta es la **única secuencia operativa**; `05-fases.md` agrupa puertas de aceptación. Estado inicial de todos los incrementos: pendiente, sin commit asociado; el progreso y commits reales se anotan en `13-riesgos-seguimiento.md`. La existencia de evidencias parciales no aprueba el incremento 00.

Archivos indicados son tentativos. `P` indica requisitos previos; los tests se detallan en `12-catalogo-pruebas.md` y los T originales en `06-trazabilidad.md`. Los IDs de prueba no indican que existan ya. Riesgo y rollback comunes: si hay diferencia científica, detener, conservar evidencia y deshabilitar o revertir el commit del incremento; nunca borrar históricos. En todos los incrementos aplicar gates apropiados de `10-calidad-arquitectura.md`, registrando métricas reales si existen.

| Nº / fase original | P; funcionalidad, archivos y contrato previstos | Verificación y criterio de aceptación; riesgo / rollback particular |
|---|---|---|
| 00 / 0 | Referencias fijadas; auditar código, licencias, versiones, datos y scheduler; `docs/audit/` | Evidencia por commit/línea, defaults y derechos; riesgo commit histórico no confirmado; no cerrar sin resolver o registrar bloqueo. |
| 01 / 0–1 | P00; requisitos, casos de uso y capturas controladas del original; `docs/`, `tests/fixtures/` | SCI-01–05/09/10/15 y GRM/MAP/PRI/OPR contra oráculo, repetir y documentar ambiente; fixture insuficiente bloquea porte. |
| 02 / 0–2 | P01; arquitectura, contratos de dominio, mapa de imports y decisiones; `docs/architecture/` | EXT planificado, reglas sin ciclos verificables cuando haya código; sin frameworks prematuros. |
| 03 / 2 | P02; packaging/CI mínimo, `pyproject.toml`, lock y workflow | instalación limpia, lint, tipos, tests y arquitectura; fallo CI bloquea siguiente incremento. |
| 04 / 2 | P03; configuración validada y esquemas iniciales, `configuration/`, `schemas/` | CFG-01–08, defaults y validaciones; rollback esquema sin afectar datos existentes. |
| 05 / 2 | P04; identidad y JCS versionados, `experiments/identity.py` | HASH-01–10 y vectores JCS, secretos excluidos; riesgo parámetros operativos con efecto científico. |
| 06 / 2 | P05; persistencia mínima de manifiestos/artefactos, puerto de almacenamiento | PER-01–06 y escrituras seguras; no inventar garantía atómica del filesystem. |
| 07 / 3 | P01,06; problema/instancias mQAP, manifiesto de datos y contrato general | SCI-01/16, DATA-01–09, EXT-03–06; identificar alias duplicado y resolver la procedencia del split 80/20 antes de aprobarlo; baseline original separado. |
| 08 / 3 | P07; operadores CX/PMX y compatibilidad de representación | SCI-02, propiedades y oráculo con RNG; riesgo convenciones de operadores. |
| 09 / 4 | P08; adaptador MOEA/D, resultado con frente/recursos y presupuesto generacional | SCI-03, T03/T14 y EXT-01; riesgo versión pymoo y evaluación inicial. |
| 10 / 4,11 | P06–09; planificador y ejecutor local secuencial, CLI `validate/plan/run/verify` | E2E-01, INF-01/14; flujo mínimo sin ranking ni LLM, tareas y manifiestos íntegros. |
| 11 / 5 | P01,09–10; ranking original con estado e historial, `ranking/original`, evaluador individual | SCI-04/05/09/10/15 y T04 contra oráculo; baseline idéntico es puerta obligatoria. |
| 12 / 8 | P11; implementar incrementalmente parser BNF, registro de primitivas, mapper, intérprete seguro y GE con evaluador individual; contratos de `14-gramaticas-ge.md` | GRM-01–08, MAP-01–07, PRI-01–03, OPR-01–04, E2E-GRM-01, E2E-02/SCI-05; expresión no confiable solo con aislamiento apropiado, usar fixtures confiables hasta 15. |
| 13 / 8,11 | P12; checkpoints y reanudación local, RNG y estado histórico | PER-07–13 y E2E-07; 10 generaciones continuo vs interrumpido/reanudado; no reanudar con estado incompatible. |
| 14 / 9 | P06; puerto LLM, simulador, límites y replay; no ejecutar código | LLM-01–07 y contratos, sin llamadas reales; timeout con costo incierto registrado. |
| 15 / 7 | P06,10; aislamiento real de código no confiable; coordinador y worker | SEC-01–15 en entorno controlado, fail-closed, sin pickle; si falla deshabilitar backend. |
| 16 / 9 | P11,13–15; LLaMEA individual y feedback, evaluación compartida | E2E-03, selección/actualización padres y replay; no confundir transformación cluster con original. |
| 17 / 4 | P09; NSGA-II/SMS-EMOA u otro adaptador, contrato de capacidades | EXT-01/02, SCI-07 y presupuestos; diferencias de MOEA evaluadas separadamente. |
| 18 / 6 | P11,17; identidad cooperativa de un MOEA primero; múltiples solo tras estrategia y fallos aprobados | SCI-06–10, E2E-04/05 cuando existan GE/LLaMEA; riesgo comparabilidad y contexto. |
| 19 / 10 | P08,11 y protocolo HV aprobado; evaluación final, cuatro marcos | SCI-11–14, E2E-06; no mezclar marco final con ranking de búsqueda. |
| 20 / 11 | P10,13; paralelismo local con presupuesto global | INF-02/03/10/11 y PER-07; no atribuir determinismo si orden asíncrono cambia resultados. |
| 21 / 11 | P20; adaptador SLURM, planificación y pruebas reales autorizadas | INF-04–09/13/14 y E2E-08; sin aislamiento validado se bloquea código no confiable. |
| 22 / 11 | P13,21; reconciliación y recuperación entre procesos/trabajos | INF-12, PER-08–13, duplicados e incertidumbre LLM; rollback deshabilita reintentos no seguros. |
| 23 / 10,12 | P19; análisis/reportes e importador histórico solo lectura; adaptar CLI heredada a casos de uso ya implementados | PER-14, CLI-01–09, RF-15/20; compatibilidad parcial se entrega conforme maduren generación/evaluación, resultado histórico no se sobrescribe. |
| 24 / 12 | P20; benchmarking de recursos y métricas reales por versión | datos reproducibles, speedup, overhead y dispersión; umbral de regresión tras baseline. |
| 25 / 12 | P00–24 y aprobaciones científicas/seguridad; validación integral | catálogo, CI, preflight de entorno, licencia y aceptación; experimentos de tesis bloqueados hasta cierre. |

## Definition of Done: 14 comprobaciones

1. Requisito y trazabilidad identificados. 2. Contratos y precondiciones definidos. 3. Responsabilidad delimitada y extensible. 4. Unitarias aprobadas. 5. Integración aplicable aprobada. 6. Regresión científica aprobada o explícitamente no aplicable. 7. Esquemas y formatos actualizados. 8. Complejidad y mantenibilidad medidas o con medición programada justificada. 9. Reglas arquitectónicas verificadas. 10. Seguridad y recursos evaluados. 11. Documentación actualizada. 12. Sin secretos ni sobreescritura de históricos. 13. Dependencias justificadas. 14. Commit independiente trazable en fase de desarrollo solicitada.

## Puertas transversales

La fase 01 original de caracterización precede a código científico, aunque su documentación y captura se dividan en incrementos 00–01. Fase 06 original no autoriza M>1 sin decisión científica; su identidad de un MOEA puede verificarse temprano. Fase 07 original es obligatoria antes de cualquier código no confiable, incluso si el orden incremental prueba GE previamente con operadores confiables. Fase 11 original se reparte entre 10, 13 y 20–22. Los 13 hitos originales solo se marcan completados tras integrar sus incrementos, pruebas y criterios correspondientes.

## Siete entregas verticales

| Entrega | Incrementos indispensables | Demostración y gate |
|---|---|---|
| 1. Clásica reproducible | 00–10 | mQAP → CX/PMX → MOEA/D → artefactos/manifiesto; E2E-01 y hashes. |
| 2. Ranking de referencia | 01, 09–11 | Frentes → consolidado/punto de referencia/HV → ranking del procedimiento observado; SCI-04/05. |
| 3. GE individual | 12–13 | BNF → mapper → evaluación/ranking → generaciones y recuperación; E2E-02 y PER-11. |
| 4. LLaMEA individual | 14–16 | LLM simulado → sandbox → ranking común → selección; LL-E2E-01/02/05. |
| 5. Cooperativa | 17–18 | MOEAs independientes y agregación aprobada; identidad con un MOEA, LL-RANK-06. |
| 6. Evaluación final | 19 y 23 | Test reservado, clásicos, cuatro marcos HV y reporte; SCI-11–14. |
| 7. Ejecución distribuida | 20–22 | Local/SLURM, límites, interrupción y recuperación; INF-10–13 y PER-07–13. |

La entrega 6 requiere también las salidas de las entregas 3–5 que se quieran comparar; no exigir LLaMEA cooperativa para verificar una comparación clásica parcial. Cada entrega requiere configuración, ejecución, pruebas, manifiesto y verificación de artefactos. El punto de parada es 00: preparar y completar auditoría, no iniciar implementación por defecto.
