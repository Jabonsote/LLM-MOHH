# Configuraciones de validación local

Estas configuraciones son fixtures rápidos y no sustituyen las configuraciones
de investigación ni los marcos de evaluación final.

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

## Búsqueda LLaMEA local

`llamea-local-experiment.json` configura una iteración de LLaMEA con Ollama,
Bubblewrap, NSGA-II y una instancia sintética de cuatro elementos. El modelo,
endpoint, parámetros de inferencia, presupuesto y límites de aislamiento se
pueden editar en ese JSON. El operador inicial está en
`llamea-local/initial.py`.

```bash
mohh search llamea validate configs/validation/llamea-local-experiment.json
mohh search llamea run configs/validation/llamea-local-experiment.json \
  --output-dir results/llamea-local
```

La validación no contacta al proveedor. La ejecución sí utiliza el modelo local
declarado. El ejemplo usa datos sintéticos y no representa una evaluación en
instancias reservadas ni resultados científicos.
