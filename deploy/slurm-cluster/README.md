# deploy/slurm-cluster

Cluster execution for the GE search: many nodes / many tasks per job.
`deploy/slurm` stays for workstation and single-node runs.

| Script | Role |
| --- | --- |
| `ge-multinode.slrm` | ONE GE run spread over N nodes, one task per process, rank 0 coordinates |
| `ge-node.slrm` | Array job: one independent GE replica per task on its own node, seed = `SEED_BASE + task id` |
| `submit-ge.sh` | Launcher: sizes the job from the cluster, logs the exact `sbatch` line, `DRY_RUN=1` |
| `lib/ixachi.sh` | Shared helpers (logging, module + conda activation, worker sizing, provenance) |

## Usage (login node)

```bash
# One GE run over 4 nodes, 4 tasks per node, 1 replica
bash deploy/slurm-cluster/submit-ge.sh ge 4 1

# Same, 2 independent replicas (job array, one GE run per array task)
bash deploy/slurm-cluster/submit-ge.sh ge 4 2

# 12 single-node replicas, at most 6 running at once
bash deploy/slurm-cluster/submit-ge.sh replica 6 12

# See the sbatch lines without submitting
DRY_RUN=1 bash deploy/slurm-cluster/submit-ge.sh ge 4 2

# My jobs
bash deploy/slurm-cluster/submit-ge.sh status
```

Environment overrides: `CONFIG` (default `configs/train-100-ge.json`),
`OUTPUT_MULTI` / `OUTPUT_REPLICA`, `TASKS_PER_NODE`, `NODE_CORES` (read from
`sinfo` when unset), `PARTITION`, `TIME_GE`, `SEED`, `DRY_RUN`.

## Sizing

Nothing is hardcoded: `-c` (cores per task) is `NODE_CORES / TASKS_PER_NODE`,
tasks are `NODES * TASKS_PER_NODE`, and inside the job every count is read from
`SLURM_CPUS_PER_TASK` / `SLURM_NTASKS_PER_NODE` / `SLURM_CPUS_ON_NODE`. One task
is one process with `OMP_NUM_THREADS=1` (and one BLAS thread).

## Distributed GE

`ge-multinode.slrm` necesita el backend en `src/mohh/cluster/experimental/distributed` (módulo experimental, fuera del flujo normal):
rank 0 runs `python -m mohh.cluster.experimental.distributed.coordinator <queue_dir>
--config ... --output-dir ... --workers N`, the other ranks run
`python -m mohh.cluster.experimental.distributed.worker <queue_dir>`. All ranks share the
queue directory `$OUTPUT/queue`. If the backend is not installed the job stops
with `ERROR: python module 'mohh.cluster.experimental.distributed.worker' is not available`,
not a traceback.

## Logs and results

- SLURM logs: `logs/mohh-ge-multi-<jobid>.out|.err`, `logs/mohh-ge-node-<arrayjobid>_<taskid>.out|.err`
- Submission log: `logs/submissions-<timestamp>.log` (exact sbatch command or job id)
- Per run: `results/.../provenance/provenance.txt` (git sha, nodes, tasks, cpus, seed)
- Monitor: `squeue -u $USER`, `sacct -j <jobid> --format=JobID,State,Elapsed,AllocNodes,AllocCPUS`,
  `tail -f $(ls -t logs/mohh-ge-multi-*.out | head -1)`

The environment is the project `.conda-env` activated after
`module load python/miniforge` (see `docs/CLUSTER.md`).

---

## Final evaluation across N nodes (one shard per node)

The final evaluation is 31 repetitions x 5 solvers x test instances x
candidates independent cells, sharded by instance
(`scripts/analysis/final_shards.py`). The final CLI runs a whole config per
process, so a node is not directly addressable: `final-multinode.slrm` submits
ONE job with `-N <nodes>`, launches N concurrent processes with
`srun --ntasks=N --ntasks-per-node=1`, and each process runs one shard with
every core of its node (`MOHH_WORKERS` = that node's `SLURM_CPUS_PER_TASK`).

| Script | Role |
| --- | --- |
| `final-multinode.slrm` | ONE final-evaluation job over N nodes: prepares the shards from `CONFIG` (when given), one shard per node, optional merge |
| `submit-final.sh` | Launcher: sizes the job from the cluster, logs the exact `sbatch` line, `DRY_RUN=1` |

### Usage (login node)

```bash
# 12 nodes, one shard per node, merged at the end of the job
CONFIG=results/final-eval/final.json OUTPUT=results/final-eval \
ARTIFACT_DIRS="results/ge-search results/llm-search" NODES=12 MERGE=1 \
bash deploy/slurm-cluster/submit-final.sh

# See the sbatch line without submitting
DRY_RUN=1 CONFIG=results/final-eval/final.json OUTPUT=results/final-eval \
ARTIFACT_DIRS="results/ge-search" NODES=12 MERGE=1 \
bash deploy/slurm-cluster/submit-final.sh

# My jobs
bash deploy/slurm-cluster/submit-final.sh status
```

Environment overrides: `CONFIG`, `OUTPUT`, `ARTIFACT_DIRS`, `NODES`, `MERGE`,
`SHARD_DIR`, `MERGED_OUT`, `NODE_CORES` (read from `sinfo` when unset),
`PARTITION`, `TIME_FINAL`, `MOHH_WORKERS`, `DRY_RUN`.

### What the job does

1. `python scripts/analysis/final_shards.py $CONFIG --shards $NODES --out-dir $SHARD_DIR`
   when `CONFIG` is given (`$SHARD_DIR` defaults to `$OUTPUT/shards`).
2. Checks that `final-shard-00.json`..`final-shard-<N-1>.json` all exist and
   stops with a clear `ERROR: missing K of N shard file(s)` listing them
   otherwise.
3. `srun --ntasks=N --ntasks-per-node=1 --cpus-per-task=<node cores> bash <this script> --node`:
   each process runs `mohh evaluate final validate` and then
   `mohh evaluate final run <shard> --output-dir $OUTPUT/shard-<NN>
   --operator-artifact-dir ...` with `MOHH_WORKERS` set to its node's cores.
4. With `MERGE=1`: `python scripts/analysis/merge_final_shards.py $OUTPUT --out $MERGED_OUT`
   (default `$OUTPUT/merged`); it refuses to merge into a directory that
   already holds a merged run, since that would read back as a shard.

Results: `$OUTPUT/shard-<NN>/` (one per node, plus
`provenance/provenance.txt`), `$OUTPUT/merged/` when merged, logs in
`logs/mohh-final-multinode-<jobid>.out|.err`, submission log in
`logs/submissions-<timestamp>.log`. Analyze the merged tree with
`python scripts/analysis/analyze_pofs.py $OUTPUT/merged --out $OUTPUT/analysis`.

The single-node/array variant (`deploy/slurm/final-evaluation.slrm`) remains for
smaller runs; this one is for the full sweep on the whole cluster.

