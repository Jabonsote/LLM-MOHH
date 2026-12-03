# Requisitos, pruebas y trazabilidad

Todos los requisitos RF-01–RF-21 y RNF-01–RNF-14 del encargo se mantienen; esta tabla asigna verificación y fase, sin afirmar que ya estén implementados. La evidencia para todos los comportamientos científicos debe incluir referencia al commit, configuración y fixture de oráculo.

| Requisitos funcionales | Verificación / aceptación | Fase |
|---|---|---|
| RF-01 problemas/instancias | T01; carga y objetivos idénticos, datos identificados | 03 |
| RF-02 registro MOEAs | T10; adaptador nuevo sin cambiar búsqueda | 04 |
| RF-03 operadores clásicos | T02 y salidas con RNG contra oráculo | 03 |
| RF-04 GE | T08 y trayectoria de referencia | 08 |
| RF-05 LLaMEA | T09/T28 con LLM simulado | 09 |
| RF-06 evaluación individual | T03/T14 con seeds y presupuesto | 04–05 |
| RF-07 ranking original | T04 con estado, empates y selección | 05 |
| RF-08 múltiples MOEAs | T06: cohorte idéntica y estados separados | 06 |
| RF-09 ranking global | T05/T07; identidad y estrategia aprobada | 06 |
| RF-10 agregación configurable | T11, sin cambios de MOEA | 06 |
| RF-11 feedback | T09: on/off con proveedor simulado | 09 |
| RF-12 código aislado | T17–T22, denegación por defecto | 07 |
| RF-13 presupuestos | T14/T15/T27 y contabilidad global | 04, 07, 11 |
| RF-14 indicadores | T12: comparación de HV con oráculo | 10 |
| RF-15 comparación clásicos | T13 con grupos y entradas explícitas | 10 |
| RF-16 cuatro marcos | T13: independencia, K objetivos y referencia | 10 |
| RF-17 local | T28 y ejecución controlada | 11–12 |
| RF-18 clúster | T26 en scheduler real autorizado | 11 |
| RF-19 reanudación | T24/T25 sin duplicar tareas ni costos | 11 |
| RF-20 análisis/exportación | T13 y reconstrucción desde artefactos | 10–12 |
| RF-21 reproducibilidad histórica | fixtures con commit, seeds, configuración y datos | 01–12 |

| No funcional | Criterio verificable | Fase |
|---|---|---|
| RNF-01 modularidad | T10, MOEA sin editar búsqueda | 04, 12 |
| RNF-02 extensibilidad | T11, agregación sin editar MOEA | 06, 12 |
| RNF-03 mantenibilidad | revisión de responsabilidades/dependencias y contratos | 02–12 |
| RNF-04 reproducibilidad | manifiesto, seeds, lock, hashes y replay | 01, 11–12 |
| RNF-05 seguridad | T17–T22 por entorno; fail-closed | 07, 11 |
| RNF-06 portabilidad | T26, mismo protocolo y datos | 11 |
| RNF-07 escalabilidad | T27 con límite global y sin pools ilimitados | 11–12 |
| RNF-08 tolerancia a fallos | T16/T24, recuperación determinista posible | 09, 11 |
| RNF-09 trazabilidad | cada salida enlazada a config, código y fuente | 01, 11–12 |
| RNF-10 eficiencia | T14/T15/T27 y contabilidad de recursos/costo | 04, 09, 11 |
| RNF-11 testabilidad | mocks y tests de contratos aislados | 02–12 |
| RNF-12 fidelidad | T03/T04/T05/T12 con oráculos | 01, 04–06, 10 |
| RNF-13 dependencias mínimas | inventario, justificación, lock y auditoría | 00, 02, 12 |
| RNF-14 integridad | T24/T25, escrituras atómicas e históricos inmutables | 11–12 |

## Matriz T01–T28: alcance de prueba

| IDs | Escenarios y resultado |
|---|---|
| T01–T03 | mQAP; propiedades y equivalencia CX/PMX; MOEA/D contra original bajo condiciones capturadas. |
| T04 | Todas las etapas del ranking individual, empates, historia, scores y selección contra oráculo. |
| T05 | Cooperativo con un MOEA idéntico al individual para cohorte, estado, score, orden, RNG y selección. |
| T06–T07 | Independencia por MOEA y agregador aprobado sobre ejemplos calculados externamente. |
| T08–T11 | GE y LLaMEA en ambos modos; adaptador MOEA y agregador ficticios sin modificar componentes existentes. |
| T12–T13 | HV histórico y aislamiento de los cuatro marcos, casos K y degenerados. |
| T14–T16 | Límites de evaluaciones y consultas; timeout/reintento de API simulada. |
| T17–T22 | Bucle, RAM, filesystem, credenciales, red y manipulación de resultados en sandbox real; probar también hijos y limpieza. |
| T23–T25 | LLM malformado; interrupción/reanudación; escrituras concurrentes e idempotencia. |
| T26–T28 | Local frente a clúster bajo mismo contexto; CPU/memoria y concurrencia; E2E con LLM simulado. |

Además: propiedades, contratos, inyección de fallas y prompt injection; auditoría estática y dependencias. Marcar pruebas que requieren scheduler/sandbox real como integración específica del entorno, sin fingir que mock demuestra aislamiento. Pruebas habituales sin consultas reales ni ejecuciones largas.
