# Matriz de extensibilidad actual

Esta matriz refleja únicamente componentes existentes en el checkout. Una
categoría pendiente no se considera satisfecha por tener un nombre previsto
en `plan/`.

| Categoría | Contrato | Registro | Prueba de extensión | Regresión | Estado |
|---|---|---|---|---|---|
| Problema mQAP | `MQAP.evaluate` y dimensiones | directo en composición | `tests/test_problems.py`, `tests/test_kc.py` | 75 tests | IMPLEMENTED_AND_TESTED |
| Instancia KC | manifiesto de dataset + hash | manifiesto | `scripts/mqap/build_manifest.py` sobre 80/20 | `dataset-verify` | IMPLEMENTED_AND_TESTED |
| Operadores CX/PMX/OX | `Operator` interno + adaptador pymoo | `OPERATORS` | `tests/test_classical.py`, demo | demo CX/PMX | IMPLEMENTED_AND_TESTED |
| Representación permutación | pre/poscondiciones de operadores | implícito en mQAP | propiedades sintéticas | demo | PARTIAL |
| MOEA/D | adaptador pymoo | composición directa | demo reducido | 75 tests | PARTIAL |
| Configuración | `DemoConfig` | selección directa | `tests/test_configuration.py` | demo | PARTIAL |
| Persistencia | manifiesto y hash | almacenamiento local | `tests/test_demo.py` | integridad | PARTIAL |
| Indicadores | funciones de `fronts.py` | no existe | tests matemáticos del prototipo | pendiente protocolo | PARTIAL |
| Ranking Morales | no implementado | no existe | arnés separado, sin oráculo ejecutado | no aplica | NOT_IMPLEMENTED |
| Gramática/primitivas GE | no implementado | no existe | no disponible | no aplica | NOT_IMPLEMENTED |
| Búsqueda GE/LLaMEA | no implementado | no existe | no disponible | no aplica | NOT_IMPLEMENTED |
| Otros MOEAs | no implementado | no existe | no disponible | no aplica | NOT_IMPLEMENTED |
| Cooperación/agregación | no implementado | no existe | no disponible | decisión científica pendiente | BLOCKED |
| Proveedor LLM/sandbox | no implementado | no existe | no disponible | seguridad pendiente | BLOCKED |
| Ejecución paralela/SLURM | no implementado | no existe | no disponible | infraestructura pendiente | NOT_IMPLEMENTED |

## Evidencia de acoplamiento

- Agregar OX no requirió modificar el problema, el adaptador de MOEA/D, la
  persistencia ni el ranking; solo el registro, la configuración del prototipo
  y sus pruebas.
- Agregar una instancia KC no requiere editar Python: el generador de
  manifiestos descubre archivos del split y `dataset-verify` comprueba hashes.
- El cálculo mQAP puede probarse sin importar pymoo; `PymooMQAP` es el único
  adaptador que conoce `ElementwiseProblem`.
- La equivalencia científica con Morales sigue sin demostrarse. Las pruebas
  sintéticas y de contrato no se contabilizan como caracterización.

## Puertas aún necesarias

La siguiente extensión de producción debe ser un contrato tipado de resultado
MOEA/D y su adaptador independiente. Después podrán introducirse registros de
problemas, operadores y MOEAs mediante composición, sin crear registros para
categorías que todavía no tienen implementación real.
