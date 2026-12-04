# Calidad continua, contratos y aptitud arquitectónica

## Ciclo por incremento

1. Vincular requisito, fixture y aceptación; identificar evidencia histórica y restricciones de seguridad.
2. Definir precondiciones, salida, invariantes y prueba fallida TDD; para legado capturar primero comportamiento real mediante characterization testing, sin corregirlo implícitamente.
3. Implementar un cambio pequeño completo; probar contratos, propiedades y regresión relacionada. No crear abstracciones hipotéticas ni herramientas redundantes.
4. Ejecutar gates locales aplicables; revisar diff, complejidad, seguridad y trazabilidad. Documentar cambios y excepciones justificadas.
5. Commit independiente y trazable cuando el usuario solicite desarrollo/commits; CI y revisión antes de integrar. Ninguna fase se aprueba si hay regresión científica sin explicar.

## Reglas arquitectónicas verificables

```mermaid
flowchart LR
  CLI --> EXP[experiments]
  EXP --> SEARCH[search]
  EXP --> EVAL[evaluation]
  SEARCH --> PORT[contratos de evaluación]
  EVAL --> RANK[ranking]
  EVAL --> MOEAPORT[contrato MOEA]
  ADAPT[adaptadores] --> MOEAPORT
  INFRA[infrastructure] --> PORT
```

Dirección de la flecha = importa/depende del contrato; el ensamblador conecta implementaciones. `experiments → evaluation`, `evaluation → ranking`, `evaluation → contrato MOEA` y `search → contrato evaluation` permitidos. Prohibidos: `core → infrastructure`, `moea → proveedores LLM`, `ranking → SLURM`, `problems → GE`, `indicators → CLI`, `GE → MOEA/D concreto`, `LLaMEA → SLURM concreto`; ciclos entre paquetes = 0. Una prueba con importación prohibida intencional debe demostrar que el gate falla. `import-linter` o equivalente verifica contratos estáticos y `pydeps` genera grafo real por hito; inspeccionar imports dinámicos, entry points y plugin registries con pruebas de integración, pues un grafo estático no garantiza ausencia de acoplamiento o duplicación lógica. Comparar grafo real con conceptual, sin reportar datos sintéticos como medición.

## Patrones solo cuando resuelven necesidad

Strategy: protocolos/agregaciones; Adapter: MOEA/LLM/ejecutor; Factory + Registry: ensamblar por nombre validado en composición, con error descriptivo y duplicados rechazados; DI: inyectar dependencias; Repository: persistencia intercambiable; State machine: transiciones e intentos; Observer: eventos sin dependencia del dominio al logger; Composite: evaluar múltiples MOEAs bajo presupuesto común. Facade y Null Object solo si aportan un caso de uso y semántica verificable. No obligar a crear clases o frameworks para cada patrón.

`ProblemSpec` declara representación, dimensiones, K objetivos/direcciones, restricciones y capacidades. `Problem.evaluate` y `is_feasible`; operadores declaran representaciones y aridad; adaptadores MOEA declaran capacidades (restricciones, K, selección/operador y presupuestos). El validador cruza capacidades antes de planificar; no imponer permutaciones ni dos objetivos al núcleo. Extensión: MOEA = adaptador + registro de composición + tests; problema = implementación + registro + tests; instancia compatible = datos/manifiesto; ranking/indicador/LLM/backend = estrategia o adaptador + registro/tests; búsqueda nueva = módulo/registro/tests. Ensayos ficticios EXT-01–10 y búsqueda nueva deben demostrarlo sin editar lógica de otros componentes, no solo importar un protocolo.

## Métricas propuestas y definición

| Medida | Objetivo inicial / tratamiento |
|---|---|
| SLOC | Monitorizar por módulo, sin umbral global. |
| Tamaño | Objetivo módulo/función/clase/CLI: 100/20/60/50 líneas; revisión a 150/30/100/100. Aplicar `21-plan-ingenieria-software-clean-code.md`. |
| Ciclomática/cognitiva/anidamiento | Objetivo CCN/cognitiva/anidamiento: 5/7/2; revisión a 10/15/3. Fijar herramienta y fórmula; no confundir métricas. |
| Parámetros | Objetivo 4, revisión a 5; justificar excepciones de contratos públicos. |
| Maintainability Index | ≥65 según fórmula/herramienta elegida; indicador orientativo. |
| Duplicación | ≤3%, definir tokens, alcance y exclusiones; fragmentos generados/datos fuera del denominador. |
| Ciclos | 0; fan-in/fan-out y dependencias directas/transitivas monitorizar. |
| Cobertura | ≥90% líneas, ≥85% ramas, ≥95% líneas del núcleo científico; definir alcance/denominador y excluir solo código no ejecutable justificado. |
| Mutación y seguridad | Medir supervivientes de mutantes no equivalentes y hallazgos; sin objetivo numérico inventado antes del baseline. |

Metas iniciales, no normas universales ni mediciones actuales. Cualquier excepción registra ruta, valor, motivo, responsable y revisión; no dividir código artificialmente. Si la herramienta de cognitiva/duplicación no está disponible, registrar como no medida, no inferir. Definir qué hacer con proyectos iniciales minúsculos y suites sin ramas antes de activar gates globales.

## Herramientas y frecuencia

Inicio: uv, pytest/pytest-cov, ruff y mypy; añadir `import-linter` cuando existan paquetes, y análisis de dependencias/seguridad por necesidad. Evaluar Radon para MI/ciclomática/Halstead, Lizard si aporta comparación necesaria, deptry para dependencias, vulture como señal no automática, pydeps para grafo, jscpd solo si coste/entorno Node está justificado, mutmut para ranking/identidad/presupuestos/checkpoints, bandit y pip-audit, gitleaks; py-spy/memray bajo demanda. Justificar dependencias, versiones, plataforma y licencia; no instalar todo al inicio.

| Frecuencia | Gate |
|---|---|
| Cambio | formato/lint y unitarias relevantes; TDD local. |
| Commit | tipado, unitarias y contratos; reportar excepciones documentadas. |
| PR/integración | regresión científica disponible, integración, arquitectura/ciclos, cobertura, análisis estático, dependencias y secretos. No asumir que exista PR o que CI pueda hacer pruebas de clúster real. |
| Programado | mutación, fuzz, benchmarks y suites extensas. |
| Release/pre-experimento | E2E, integridad, seguridad real aislada y clúster autorizado, preflight de permisos, recursos y reproducibilidad. |

Métricas y gates reales guardan JSON con commit completo, dirty, fecha, herramienta/versión, comando, configuración, entorno y alcance; gráficos históricos derivados de esos registros. Ya hay mediciones de cobertura, tamaño de código y complejidad ciclomática de la implementación en `docs/validation/local-validation.md` y `13-riesgos-seguimiento.md`. Siguen pendientes mediciones actuales y reproducibles de complejidad cognitiva, duplicación, fan-in/fan-out y ciclos. Cobertura no sustituye oráculos ni mutación. Falta de herramienta u oráculo crítico se muestra como pendiente, no como aprobación.

## Rendimiento y regresión

Medir tiempo candidato/ranking/generación, RSS, CPU, evaluaciones, consultas/tokens/costo, overhead de aislamiento/serialización, tamaño y throughput. Registrar máquina, versión, carga, semillas, dataset y configuración; repetir y publicar dispersión. `S(p)=T(1)/T(p)` y `E(p)=S(p)/p`; comparar p=1,2,4… hasta saturación con trabajo equivalente, control de afinidad y sin anidamiento. Establecer umbrales de regresión después de medir variabilidad, no inventarlos. Benchmarks pequeños en entornos controlados; jamás agotar recursos en nodos compartidos de producción.
