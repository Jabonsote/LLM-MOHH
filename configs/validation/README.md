# Configuraciones de validación local

Estas configuraciones son fixtures rápidos y no sustituyen las configuraciones
de investigación. El prototipo implementado actualmente solo expone un
experimento sintético MOEA/D; por eso no puede expresar población MOEA/GE,
instancias train/test, repeticiones, LLaMEA ni workers del protocolo completo.

Las restricciones del contrato actual son:

- `partitions` controla las direcciones Das-Dennis y determina la población
  efectiva de MOEA/D.
- `neighbors` debe estar entre 2 y `partitions + 1`.
- `generations` es un presupuesto generacional; el manifiesto registra además
  las evaluaciones efectivas.
- `seed` se fija para reproducibilidad.

`smoke.json` usa el mínimo práctico del demo. `integration.json` aumenta
generaciones y direcciones, y cambia a PMX. Ninguno debe usarse para resultados
científicos ni modifica `configs/demo.json`.
