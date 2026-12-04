# Captura del ranking de referencia

Este arnés prepara una captura pequeña del ranking implementado en el
repositorio de referencia, commit `e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1`.
Todavía no existe ningún fixture
científico capturado ni se ha ejecutado la referencia: los permisos aplicables
están pendientes. Los tests de `tests/test_capture_rank.py` comprueban el arnés,
no la equivalencia científica.

Una vez confirmada la autorización para ejecutar el código de referencia y
conservar los resultados sintéticos, preparar un checkout limpio dentro de
`plan/` y un entorno aislado con sus dependencias bloqueadas. Entonces ejecutar:

```bash
python scripts/characterization/capture_rank.py \
  --reference plan/ref-morales \
  --python /ruta/al/python-del-entorno \
  --output tests/fixtures/morales-rank.json \
  --permission-confirmed
```

El comando comprueba el commit y que el checkout no tenga cambios ni archivos
no rastreados; calcula tres ejemplos pequeños en dos procesos secuenciales y
compara sus resultados, versiones y estados RNG. Solo entonces crea un archivo
nuevo con hash y nunca sobrescribe uno existente. La bandera es una declaración
explícita del operador, no una comprobación legal ni un mecanismo de aislamiento.
El intérprete y las dependencias deben estar verificados por separado.

Durante el desarrollo, una prueba con un paquete sintético incompleto resolvió
`mohh` desde el entorno Python instalado y ejecutó su función de ranking, sin
confirmar previamente su procedencia ni los permisos correspondientes. No se
guardó un fixture de ese resultado y se desconoce la identidad exacta de ese
paquete instalado. El arnés comprueba ahora el origen del paquete antes de
importarlo; la prueba sintética incluye un `__init__.py` propio. El resultado
accidental no se utiliza como evidencia científica.

La referencia original no se paraleliza. Las futuras caracterizaciones de
MOEA/D usarán instancias sintéticas y presupuestos reducidos, registrando los
parámetros efectivos; deben preservarse las restricciones de población y
direcciones de referencia. La salida no representa un experimento histórico.
