# Plan de caracterización, análisis y trazabilidad científica de gramáticas GE y generación LLM

## Propósito

Esta línea transversal caracteriza gramáticas GE, mapeo, diversidad,
semántica, evolución, generación LLM, feedback, recursos y costos. No sustituye
los 26 incrementos existentes. Ninguna métrica aislada determina la calidad de
una gramática u operador.

## Principios

- Separar validez sintáctica, funcional, diversidad, calidad y costo.
- Tratar umbrales como referencias experimentales, no leyes universales.
- Conservar datos individuales, prompts, respuestas y artefactos originales.
- Distinguir análisis exploratorio de evidencia confirmatoria.
- No cambiar silenciosamente mapper, ranking, inicialización o protocolo.
- Fallar cerrado ante código LLM no aislado.
- No usar test para diseñar gramáticas, prompts o búsqueda.
- Registrar commit, configuración, semillas, versiones, hashes y estado dirty.

## Identidad y artefactos

Cada gramática registra `grammar_id`, nombre, versión, SHA-256, padre, símbolo
inicial, representación, registro de primitivas, mapper, intérprete,
transformaciones, commit, fecha y descripción. La identidad efectiva incluye
también wrapping, límites, inicialización y configuración experimental.

Conservar BNF, metadata, AST, métricas, dependencias, genotipos, mapeos,
trazas, fenotipos, bancos semánticos, ejecuciones, firmas, genealogía,
operadores, prompts, requests, attempts, responses, feedback, costos, ranking,
recursos y reportes. No crear directorios sin productor, esquema y pruebas.

## Análisis estático

Implementar un `GrammarAnalyzer` independiente de GE y MOEA. Medir símbolos,
terminales, alternativas, producciones, duplicados, unidades, vacías,
alcanzabilidad, productividad, recursividad directa/indirecta, ciclos,
dependencias, tamaño, profundidad mínima, codones mínimos y primitivas
alcanzables.

Para cada producción calcular:

```text
delta(p) = nonterminals_generated(p) - 1
```

Con probabilidades explícitas calcular matriz de reproducción, radio espectral
y probabilidad teórica de terminación por punto fijo, registrando tolerancia,
iteraciones, convergencia y supuestos. Contrastar siempre con el mapper real.

## Probabilidad y mapeo

Caracterizar el sesgo de `codon % alternatives`, entropía, entropía
normalizada, variación total, Jensen-Shannon, frecuencias observadas e
intervalos. Analizar wrapping, longitud, posición, profundidad y reutilización
de codones mediante frecuencias conjuntas, información mutua y permutaciones.

El mapper instrumentado registra identidad, genotipo, codones, posiciones,
wraps, pasos, profundidad, nodos, fenotipo, tiempo, estado y motivo de fallo.
Los estados permitidos son `VALID`, `CODON_EXHAUSTION`, `WRAP_LIMIT`,
`DEPTH_LIMIT`, `NODE_LIMIT`, `STEP_LIMIT`, `NONPRODUCTIVE_RULE`,
`UNDEFINED_SYMBOL`, `TYPE_ERROR`, `INVALID_PHENOTYPE` e `INTERNAL_ERROR`.
La instrumentación no altera decisiones ni el RNG científico.

## Muestreo y semántica

Caracterizar inicialmente RND y la inicialización histórica. Las variantes
PTC2, Grow, Full y Ramped Half-and-Half son tratamientos separados.
Registrar intentos, válidos, inválidos, únicos, profundidad, nodos, codones,
wrapping, diversidad genotípica/fenotípica/semántica, cobertura y tiempo.

Usar un banco reproducible de padres para CX, PMX, OX, GE y LLaMEA. Medir
descendientes válidos, excepciones, aliasing, mutación de padres, clones,
novedad, distancias de permutación, herencia y estocasticidad. Las firmas
semánticas solo prueban indistinguibilidad en el banco usado.

Caracterizar neutralidad, localidad, ripple effect, random walk, fitness plana,
genealogía, bloat y codones inactivos. No añadir penalizaciones al fitness
original sin aprobar otro protocolo.

## Transformaciones

Las transformaciones de balance, inlining, desvinculación, compactación,
reducción, probabilidades y tipos son opcionales, versionadas y externas al
mapper. Cada una registra origen, destino, hashes, parámetros, reglas,
justificación y si pretende preservar lenguaje, probabilidades, mapeo,
localidad o semántica. La equivalencia solo se afirma con evidencia acotada.

## Trazabilidad LLM

Registrar proveedor, modelos solicitado/informado, revisión, parámetros,
tokens, seed, formato, prompts, feedback, commit y configuración efectiva.
Cada solicitud lógica e intento conserva candidato, prompt completo, contexto,
latencia, estado, error, tokens, costo y reintento, sin credenciales.

Separar el embudo de solicitud, respuesta, extracción, parsing, validación,
seguridad, ejecución, factibilidad, novedad, evaluación, ranking, selección y
exportación. Clasificar errores de proveedor, generación, ejecución y
experimento. Medir complejidad, similitud, novedad, genealogía, feedback y
costo por operador válido, único y aceptado.

El feedback se versiona como F0–F8. En modo sin feedback no se filtran fitness,
HV, ranking, historial, Best/Middle/Worst ni señales derivadas. Feedback solo
proyecta snapshots: no reevalúa ni altera fitness, ranking o datos test.

## Presupuestos y estadística

Distinguir intentos, candidatos, válidos, únicos, evaluaciones MOEA, consultas,
tokens, tiempo, CPU, memoria y costo. No tratar una generación GE como una
consulta LLM equivalente. Registrar curvas anytime por generaciones,
candidatos, evaluaciones, tiempo, consultas, tokens y costo.

La unidad experimental debe distinguir semillas, ejecuciones, instancias,
MOEAs, modelos y generaciones. Evitar pseudorreplicación con agregación por
ejecución, bootstrap jerárquico o modelos mixtos. Reportar intervalos, tamaños
del efecto y correcciones por comparaciones múltiples.

## Subincrementos C01–C15

1. Identidades, hashes y esquemas.
2. Semántica de CX, PMX y OX.
3. Análisis estático de gramáticas.
4. Instrumentación del mapper.
5. Muestreo, validez y diversidad.
6. Variación, selección y genealogía.
7. Localidad, neutralidad, random walk y bloat.
8. Inicializadores alternativos.
9. Transformaciones gramaticales.
10. Requests, responses, prompts, tokens y costos LLM.
11. Complejidad, similitud y novedad de código LLM.
12. Feedback y auditoría de fugas.
13. Estadística reproducible.
14. Reportes y comparaciones.
15. Validación integral, overhead y reproducibilidad.

## Integración con incrementos

| Incrementos | Caracterización |
|---|---|
| 04–06 | configuración, identidad, esquemas y persistencia |
| 07–10 | instancias, bancos, eventos y recursos |
| 11–13 | ranking, gramática, GE, genealogía y checkpoints |
| 14–16 | prompts, proveedores, feedback y costos |
| 17–19 | MOEAs, cooperación e indicadores finales |
| 20–25 | concurrencia, recuperación, estadística y validación |

## Definition of Done

Un componente requiere objetivo científico, unidad experimental, métrica,
denominadores, política de faltantes, datos originales preservados, esquema,
pruebas unitarias/integración/regresión, independencia de instrumentación,
overhead medido, seguridad, procedencia, documentación y commit. Estados:
`INVALID`, `VALID_UNCHARACTERIZED`, `CHARACTERIZED`,
`EXPERIMENTALLY_EVALUATED`, `ACCEPTED_FOR_EXPERIMENT`,
`REJECTED_FOR_EXPERIMENT` e `INCONCLUSIVE`.
