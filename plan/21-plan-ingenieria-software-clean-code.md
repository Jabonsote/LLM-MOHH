# Plan adicional de ingeniería de software y Clean Code

## Propósito

Este documento es una regla transversal obligatoria para todos los incrementos
de LLM-MOHH. Prioriza código corto, cohesivo, explícito, testeable y preparado
para extensiones futuras sin construir abstracciones especulativas.

## Reglas de diseño

- Monolito modular; composición antes que herencia.
- Dependencias dirigidas hacia contratos del dominio.
- Un módulo tiene una responsabilidad real y un dueño claro del estado.
- Funciones puras para matemáticas, validación, hashes y transformaciones.
- Clases solo para estado, ciclo de vida, recursos o polimorfismo real.
- Sin `utils.py`, `manager.py` o módulos de responsabilidades mezcladas.
- Sin estado global mutable, singletons, monkey patching o metaprogramación.
- Sin `eval`, `exec` o carga arbitraria en el proceso confiable.
- Imports explícitos, sin wildcard ni ciclos.
- Errores tipados, guard clauses y mensajes accionables.
- Entradas inmutables o copiadas cuando exista riesgo de aliasing.
- Defaults resueltos antes de identidad, ejecución o persistencia.

## Contratos y extensibilidad

Cada extensión debe indicar contrato, capacidades, registro, configuración,
pruebas, seguridad y procedencia. El punto de composición selecciona
implementaciones; los algoritmos no resuelven nombres ni construyen
infraestructura directamente.

Un nuevo problema, operador, MOEA, indicador, fitness, proveedor, backend o
reporte no debe modificar componentes ajenos, salvo evolución versionada de un
contrato. Usar suites de contrato reutilizables y pruebas negativas de
compatibilidad.

## Presupuesto de complejidad

Objetivos: módulo 100 líneas, función 20, clase 60, CLI 50, CCN 5,
anidamiento 2 y cero ciclos internos. Umbrales de revisión: 150, 30, 100,
100, CCN 10 y anidamiento 3. Las excepciones requieren cohesión, motivo,
pruebas y registro; nunca se reducen líneas eliminando documentación o
fragmentando artificialmente.

## Pruebas y gates

Cada cambio sigue: prueba previa, implementación mínima, unitarias, contrato,
integración, regresión científica, arquitectura, seguridad y medición. CI debe
ejecutar pytest, cobertura de líneas/ramas, Ruff, formato, Mypy y arquitectura.
La cobertura objetivo es 90% de líneas, 85% de ramas y 95% del núcleo
científico, con alcance declarado. Complejidad, duplicación, tamaños,
dependencias y ciclos se miden con herramientas fijadas y reportes asociados a
commit.

## Ciencia y reproducibilidad

No mezclar ranking de búsqueda con evaluación final. No cambiar semántica
histórica durante refactorizaciones. Registrar semillas, estados RNG,
presupuesto solicitado/efectivo, versiones, hashes, dataset, configuración,
MOEA, operador, protocolo y errores. Los resultados históricos son inmutables.

Toda ejecución publica primero un artefacto temporal, verifica estructura y
hashes y después realiza una publicación exclusiva cuando el filesystem lo
garantice. No afirmar durabilidad distribuida sin prueba.

## Seguridad

Separar código confiable, extensiones externas y código generado. Validación
AST o subprocess no equivale a sandbox. Si no existe aislamiento real de red,
filesystem, credenciales, procesos, CPU, RAM, tiempo y salida, la ejecución se
rechaza. El worker nunca calcula ni escribe directamente fitness o resultados
aceptados.

## Observabilidad y persistencia

Usar eventos estructurados versionados, no `print` dispersos. Cada evento tiene
identidad, run, entidad, secuencia, timestamp, contexto, datos y artefactos.
Separar serialización, esquema, hash, manifiesto, publicación y verificación.
No añadir bases de datos, Parquet, plugins o dependencias hasta que exista una
necesidad y una prueba que las justifique.

## Flujo de entrega

Para cada incremento:

1. Revisar plan, dependencias y estado Git.
2. Definir pruebas y contrato.
3. Implementar código mínimo y cohesivo.
4. Ejecutar pruebas, gates y smoke reproducible.
5. Medir tamaños, complejidad y cobertura.
6. Actualizar documentación rastreada.
7. Crear commit pequeño con emoji y mensaje descriptivo.
8. Hacer `git push` a la rama de desarrollo.
9. Registrar limitaciones, bloqueos y siguiente actividad.

No detener el desarrollo por un bloqueo localizado. No marcar aceptado un
incremento que solo tenga archivos, mocks o documentación sin flujo funcional.
