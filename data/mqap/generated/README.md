# mQAP dataset

The multiobjective quadratic assignment problem (mQAP) minimizes, for a
permutation `π` of `n` facilities over `n` locations,

```
f_k(π) = Σ_{i,j} F_k[i, j] · D[π(i), π(j)],    k = 1..K
```

with one distance matrix `D` and `K` flow matrices `F_k`.

## Layout

```
data/mqap/
  kc/original/          22 original Knowles–Corne instances (.txt)
  generated/
    train/              100 synthetic instances used for training
    test/               22 synthetic instances reserved for final testing
    test/hard/          6 hard instances (dimension and size stress)
```

## Original KC instances (22)

`kc/original/` holds the original Knowles–Corne files: 8 instances of
`n = 10, K = 2`, 8 of `n = 20, K = 2` and 6 of `n = 30, K = 3`, mixing the
`uni` (uniform) and `rl` (real-like) families. Each header records the
generator parameters (`max_distances`, `max flows`, `correlation`, `seed`,
and for `rl` the `overlap` and `A/B/M/K/m` constants).

## Generated instances

Instances are produced by `scripts/datasets/make_qap_dataset.py`, which ports
the Knowles–Corne C++ generators (`makeQAPuni.cc`, `makeQAPrl.cc`) to NumPy and
draws the parameters with **Latin hypercube sampling (LHS)** over

- `n` (facilities), integer in `[10, 100]`,
- `K` (objectives), integer in `[2, 5]`,
- `ρ` (objective correlation between the first objective and each other), in
  `[-1, 1]`.

Each family (`uni`, `rl`) has its own LHS draw:

```bash
uv run python scripts/datasets/make_qap_dataset.py \
  --samples-per-type 50 --seed 23453464 --outdir data/mqap/generated
```

The first draw uses seed `23453464`; family `t` uses `23453464 + 7919·t`, and
instance `i` of a family uses `seed + 100000·t + i`. The random stream is
NumPy's PCG64, so instances are statistically equivalent to, but not bit
identical with, the C++ output.

- `uni`: integer distances and flows uniform in `[1, 100]`; flows for `k > 0`
  are correlated with the first flow matrix through the exact probit
  transform of the C++ rejection sampler.
- `rl`: Taillard clustered location points, flows `10^((B−A)X + A)` with the C++
  defaults `A = −5, B = 5, M = 0, K = 1, m = 100, overlap = 0.7`.

Each file follows the C++ layout (header, distance matrix, one flow matrix per
objective) and a `metadata.csv` records `type, n, K, ρ, seed, file`.

## Train / test composition

- **train (100)**: the previously generated 80 instances plus 20 instances
  moved from the old test split. Their names remain unique across splits
  (`KC64-2fl-1rl-test` disambiguates one historical duplicate). **Unchanged by
  the test redesign below.**
- **test (current on disk, 22 + 6)**: 10 instances with `K = 2`, 10 with
  `K = 3` (five `uni` and five `rl` each), 2 base instances of the hard
  configuration (`n = 10`), and `test/hard/` directly below.
- **test/hard (current on disk, 6)**: `n = 10` scaled to `K = 4, 5, 8, 10`
  (dimension stress) plus `n = 200` with `K = 6, 7` (size stress, `rl`,
  `rho = -0.1609`).

Together with the 22 original KC instances, the current test split contains
50 instances.

### Proposed test redesign (46 total, pending regeneration)

- **KC (22, unchanged)**: original Knowles–Corne as above.
- **Generated `K = 2` (10)**: `n` by Latin hypercube sampling over `[10, 100]`.
- **Generated `K = 3` (10)**: `n` by Latin hypercube sampling over `[10, 100]`.
- **Generated scaled `n = 100` (4 files)**: one base instance expanded to
  `K = 4, 5, 8, 10`.

Generation and manifest steps (train is not regenerated):

```bash
uv run python scripts/datasets/make_qap_dataset.py --help
uv run python scripts/datasets/build_manifest.py data/mqap/generated out/generated.json
uv run mohh dataset-verify out/generated.json --root data/mqap/generated
```

For every generated test instance, persist one metadata row with
`class, file, family, n, K, rho, seed, sha256`; for KC rows persist the header
parameters (`n`, `K`, family, `max_distances`, `max_flows`, `overlap`, `seed`)
plus the file hash. Acceptance: 46 unique test instances, no leakage with
train, verified manifest, and no mixing of the current 50-instance definition
with the proposed 46-instance definition in one evaluation.

The hardest configuration is the smallest `n` with the largest flow complexity,
which maximizes the search space relative to the number of objectives.

## Manifests

```bash
uv run python scripts/datasets/build_manifest.py data/mqap/generated out/generated.json
uv run mohh dataset-verify out/generated.json --root data/mqap/generated
```

Manifests hash every file and reject duplicate identities and identical content
across different splits.

## Loading subsets

`mohh.dataset_sampling.select_instances` selects a deterministic subset of any
instance list: `all` (default, 100%), `random` (mini-batch of
`round(fraction·N)` with a fixed seed) or `incremental` (nested prefixes for a
growing schedule such as 0.1, 0.5, 1.0). The selection policy is recorded in the
resolved configuration so a run can be reproduced exactly.
