# deploy/slurm-cluster

Ejecución en cluster (SLURM) para GE y evaluación final con uso de varios nodos/núcleos.
`deploy/slurm` se mantiene para flujos de workstation / una sola máquina.

| Script | Rol |
| --- | --- |
| `ge-node.slrm` | Array job: una réplica GE independiente por tarea, en su propio nodo (`MOHH_SEED = SEED_BASE + id de tarea`) |
| `ge-multinode.slrm` | UNA corrida GE distribuida sobre N nodos: un coordinador y workers de evaluación |
| `llamea-workers.slrm` | Workers CPU-only de una corrida LLaMEA, compartiendo la cola en LUSTRE |
| `llamea-multinode.slrm` | UNA corrida LLaMEA en una asignación combinada; opcional si hay GPU por nodo |
| `submit-ge.sh` | Lanzador GE: calcula el job desde el cluster, registra el `sbatch` exacto, `DRY_RUN=1` |
| `final-multinode.slrm` | UNA evaluación final sobre N nodos (un shard por nodo), merge opcional |
| `submit-final.sh` | Lanzador evaluación final, `DRY_RUN=1`, `status` |
| `lib/ixachi.sh` | Helpers compartidos (logs, módulo + conda, sizing de workers, provenance) |

## 1) Cargar el módulo e instalar (una vez por entorno)

En el **nodo de login** (trabaja desde la raíz del repo en LUSTRE):

```bash
cd /LUSTRE/javier.ramirez/LLM-MOHH
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate ./.conda-env
```

Si no existe `.conda-env`, créalo y actívalo así:

```bash
cd /LUSTRE/javier.ramirez/LLM-MOHH
module load python/miniforge
eval "$(conda shell.bash hook)"
conda create -y -p ./.conda-env python=3.12
conda activate ./.conda-env
```

Luego instala el paquete en ese entorno (no existe extra `dev`):

```bash
python -m pip install -e .
python -c "import mohh; print('ok')"
```

Los scripts de `deploy/slurm-cluster/*` cargan el módulo y activan el entorno vía `lib/ixachi.sh`. Hilos BLAS: cada worker usa 1 hilo (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) y `MOHH_WORKERS` según la asignación.

**Lanzar GE (ejemplo):**

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate ./.conda-env
CONFIG=configs/train-100-ge.json OUTPUT=results/ge-one MOHH_SEED=0 sbatch deploy/slurm-cluster/ge-node.slrm
```

Nota: `deploy/slurm-cluster/ge-node.slrm` lanza una réplica GE en un nodo (búsqueda). La evaluación final se hace aparte con `submit-final.sh` (ver sección 2C).

## 2) Búsqueda GE + evaluación final

### A) Búsqueda GE en nodos individuales (recomendado)

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate ./.conda-env
CONFIG=configs/train-100-ge.json OUTPUT=results/ge-one MOHH_SEED=0 sbatch deploy/slurm-cluster/ge-node.slrm
```

Más opciones:

```bash
# Varias réplicas como array (ej. 12, máximo 6 a la vez)
CONFIG=configs/train-100-ge.json OUTPUT=results/ge-replicas SEED_BASE=0 \
  bash deploy/slurm-cluster/submit-ge.sh replica 6 12
```

### B) GE distribuido sobre varios nodos (una sola corrida)

```bash
# Ver comandos sin enviar
DRY_RUN=1 bash deploy/slurm-cluster/submit-ge.sh ge 2

# Enviar: 2 nodos, una sola trayectoria científica
bash deploy/slurm-cluster/submit-ge.sh ge 2
```

El proceso rank 0 conserva la búsqueda GE, el archivo histórico y el ranking.
Los demás procesos solo consumen las colas de evaluaciones por generación.
El checkout compartido debe contener `src/mohh/cluster/experimental/distributed`.

### C) Búsqueda LLaMEA distribuida

```bash
DRY_RUN=1 bash deploy/slurm/submit-pipeline.sh llm
FINAL_EVAL=0 bash deploy/slurm/submit-pipeline.sh llm
```

Es una sola corrida LLaMEA en dos nodos: un nodo `gpu` con un único servidor
vLLM/proceso de búsqueda y un nodo `ixachi` CPU-only con 52 workers. Ambas
asignaciones usan la misma cola compartida en LUSTRE. Esto evita pedir una
GPU por cada nodo y evita `QOSMaxGRESPerUser` en Ixachi. `LLM_REPLICAS` debe
permanecer en `1`.

El launcher envía dos jobs coordinados y muestra sus IDs. El worker puede
iniciar antes y esperar a que el coordinador cree las colas; si el coordinador
falla, deja `STOP` para liberar el worker.

```bash
squeue -u "$USER" -o "%.18i %.24j %.10T %.6D %.8C %R"
tail -f results/llm-search/seed-42/progress.status.txt
tail -f results/llm-search/seed-42.vllm-server.log
```

### D) Evaluación final (tras tener artefactos de operadores)

```bash
CONFIG=results/final-eval/final.json OUTPUT=results/final-eval \
ARTIFACT_DIRS="results/ge-replicas results/llm-search" NODES=12 MERGE=1 \
bash deploy/slurm-cluster/submit-final.sh
```

Flujo clásico equivalente en `deploy/slurm/` (job array + encadenado): ver `deploy/slurm/submit-pipeline.sh` y los `*.slrm` ahí si ya lo usas.

## 3) Búsqueda LLaMEA + evaluación final

Búsqueda LLaMEA con los scripts de `deploy/slurm/` y pipeline encadenado:

```bash
CONFIG_LLM=configs/llamea/long-run.json \
CONFIG_GE=configs/ge/long-run.json \
CONFIG_FINAL=configs/evaluation/final.json \
./deploy/slurm/submit-pipeline.sh
```

Solo LLaMEA:

```bash
CONFIG=configs/llamea/long-run.json OUTPUT=results/llm-search MOHH_SEED=0 \
  sbatch deploy/slurm/llamea-search.slrm
```

Luego, con artefactos de LLaMEA y GE, lanza la evaluación final con `deploy/slurm-cluster/submit-final.sh` o el flujo final de `deploy/slurm/`.

### Comprobaciones rápidas

```bash
bash deploy/slurm-cluster/submit-ge.sh status
bash deploy/slurm-cluster/submit-final.sh status
squeue -u "$USER"
```

## Sizing (núcleos)

No hay números fijos en el código: los scripts leen la asignación SLURM.
- GE en nodo individual (`ge-node.slrm`): usa `SLURM_CPUS_ON_NODE` y deja `MOHH_WORKERS` = cores del nodo menos reserva (~5%), con `OMP_NUM_THREADS=1`.
- GE distribuido (`ge-multinode.slrm`): `-c` = `SLURM_CPUS_PER_TASK`, 1 tarea = 1 proceso; workers = tareas − 1 coordinador. Nada hardcodeado.
- LLaMEA multinodo: `llamea-gpu.slrm` es el único coordinador/vLLM en un nodo GPU y `llamea-workers.slrm` lanza un proceso por core en un nodo `ixachi`; ambos comparten la cola en LUSTRE.
- Evaluación final multinodo (`final-multinode.slrm`): 1 shard por nodo, `srun --ntasks=N --ntasks-per-node=1`, `MOHH_WORKERS = SLURM_CPUS_PER_TASK` (núcleos del nodo). Escalas con `NODES` (y la partición disponible).

En la práctica, una corrida GE o LLaMEA conserva un solo proceso de búsqueda
entre generaciones; el paralelismo multinodo se aplica a las evaluaciones
independientes de cada generación/iteración. Las réplicas independientes solo
existen en el modo explícito `replica`, fuera del launcher científico
predeterminado.

## Logs y resultados

- SLURM: `logs/mohh-ge-*.out|.err`, `logs/mohh-ge-multi-*.out|.err`, `logs/mohh-final-multinode-*.out|.err`
- Registro de envío: `logs/submissions-<timestamp>.log`
- Provenance por corrida: `results/.../provenance/provenance.txt`
- Monitor: `squeue -u $USER`, `sacct -j <jobid> --format=JobID,State,Elapsed,AllocNodes,AllocCPUS`

## Referencia rápida: submit-pipeline.sh (deploy/slurm)

Encadena búsquedas y evaluación final con dependencias:

```bash
CONFIG_GE=configs/train-100-ge.json \
CONFIG_LLM=configs/llamea/cluster-100-experiment.json \
./deploy/slurm/submit-pipeline.sh all
```

El modo `all` envía, en una sola orden, una búsqueda GE y una búsqueda
LLaMEA sin réplicas. Después crea un job final dependiente para cada búsqueda:
GE final depende del job GE; LLaMEA final depende simultáneamente del worker
CPU y del coordinador GPU. Cada job final construye su `final.json` a partir
del operador que acaba de producir la búsqueda, divide las 48 instancias test
en dos shards, ejecuta el merge y genera el análisis. Los valores globales son
31 repeticiones, seeds 0--30 y 48 instancias test. Los resultados se escriben
en `results/ge-search`, `results/ge-final`, `results/llm-search` y
`results/llm-final`.

Ver también `docs/CLUSTER.md` para detalles del clúster (nodos, particiones, SMT).
