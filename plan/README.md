# Plan local de la nueva plataforma MOHH

Estado: planificación basada en inspección estática, no implementación ni certificación de las fases. Fecha: 2026-12-02. El proyecto existente ya contiene documentación previa; este plan la complementa y prevalece cuando aquella dice que no se han fijado los commits o que se desconoce el empate del ranking.

1. [Referencias y auditoría](01-auditoria.md).
2. [Ranking y protocolo científico](02-ranking.md).
3. [Arquitectura y contratos](03-arquitectura.md).
4. [Seguridad, datos y ejecución](04-infraestructura.md).
5. [Roadmap paso a paso](05-fases.md).
6. [Pruebas, requisitos y trazabilidad](06-trazabilidad.md).
7. [Decisiones y preguntas abiertas](07-decisiones.md).
8. [Identidad, configuración y estándares de datos](08-identidad-datos.md).
9. [Orquestación, recuperación y reproducibilidad](09-orquestacion.md).
10. [Calidad continua y arquitectura verificable](10-calidad-arquitectura.md).
11. [Roadmap incremental complementario](11-incrementos.md).
12. [Catálogo de pruebas ampliado](12-catalogo-pruebas.md).
13. [Riesgos, progreso y seguimiento](13-riesgos-seguimiento.md).
14. [Gramáticas, mapper, primitivas y métricas observadas en el código de referencia](14-gramaticas-ge.md); [grafo de imports DOT](14-reference-imports.dot) y [SVG](14-reference-imports.svg).
15. [Dataset 80/20 y compatibilidad CLI](15-dataset-cli.md).
16. [Auditoría LLaMEA y ranking compartido](16-llamea-ranking-compartido.md).
17. Distribución conceptual nueva: [SVG](17-arquitectura-propuesta.svg), [PNG](17-arquitectura-propuesta.png) y [fuente DOT](17-arquitectura-propuesta.dot). Para comparar: [imports medidos en el checkout de referencia](14-reference-imports.svg). El nuevo diagrama muestra interacciones funcionales previstas; no es un grafo de imports medidos.
18. [Cierre de auditoría, perfiles y primer incremento](18-auditoria-cierre.md); [grafo de imports de cluster](18-cluster-imports.svg).

La secuencia operativa única son los 26 incrementos del documento 11; las 13 fases de `05-fases.md` agrupan puertas científicas y de aceptación. Prevalecen caracterización antes de portar y sandbox antes de ejecutar código generado. Las decisiones y contratos aprobados se documentarán también en el repositorio rastreado durante el desarrollo, sin publicar este plan.

**Estado de Git verificado posteriormente:** 29 archivos de `plan/` ya están rastreados y publicados en `origin/main` (`460bb8cd7844820172e3617e5894709f39dae180`). `.git/info/exclude` excluye nuevos archivos no rastreados, pero no retira ni oculta los existentes. No se han eliminado archivos ni reescrito historiales. Cualquier cambio posterior de archivos rastreados es local hasta que se haga un commit y push; no publicar sin autorización. Las copias de referencias y cachés se mantienen ignoradas.

**Puertas científicas:** caracterizar primero el comportamiento individual real, incluyendo estado histórico y selección; demostrar después la equivalencia de la modalidad cooperativa de un MOEA. Una estrategia cooperativa multialgoritmo requiere decisión científica explícita.

**Alcance de la evidencia:** las referencias se identifican por commit; los hallazgos no prueban que esa revisión sea la versión empleada en cada experimento histórico. Las copias de auditoría `plan/ref-cluster/` y `plan/ref-llamea-1.4.0/` están dentro del workspace; `ref-cluster` es sparse y no incluye todos los resultados. La inspección previa de Morales usó un checkout temporal: antes de los oráculos disponer de una copia verificable dentro del workspace y revisar licencias. No versionar ni publicar estas copias de terceros.
