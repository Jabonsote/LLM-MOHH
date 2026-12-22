"""
make_qap_dataset.py

Generates a dataset of multi-objective QAP instances using random Latin
hypercube sampling (LHS) over the parameter space:

    n    : problem size (facilities/locations), integer in [10, 100]
    m    : number of objectives (flow matrices), integer in [2, 5]
    rho  : objective correlation, in [-1, 1] (between objective 1 and
           every other objective)

Two instance families are generated, matching the C++ generators in this
folder:

    uni : uniform instances      (same procedure as makeQAPuni.cc)
    rl  : real-like instances    (same procedure as makeQAPrl.cc, with the
            C++ defaults A=-5, B=5, M=0, K=1, m=100, overlap=0.7)

By default 50 LHS samples are drawn for each family, giving 100 instances
in total (50 uni + 50 rl). Each family gets its own independent LHS so
that both fully cover the parameter space.

Output files use the same text layout as makeQAPuni.cc / makeQAPrl.cc
(header line, distance matrix, then one flow matrix per objective), so
they can be read by getQAP.cc. One deliberate difference: for 'rl'
files the second header line ("correlation... A = ... B = ...") is
omitted, because getQAP.cc cannot skip it and its values would leak
into the distance matrix (a bug in the original C++ code). The
correlation and fixed rl parameters are recorded in a split-level metadata CSV
instead. A metadata CSV with the LHS parameters of every instance is
also written.

Notes on equivalence with the C++ generators:
  * Matrix entries follow the same distributions as the C++ code (uniform
    flows/distances for 'uni'; Taillard clustered points and 10^((B-A)X+A)
    flows for 'rl').
  * The C++ correl_val() rejection sampler draws from a bivariate normal
    with correlation sqrt(|c|) and uniform marginals. Here the same target
    distribution is sampled directly via the probit transform, which is
    exact and vectorizable (for c < 0 it uses val = 1 - correl_val(v, -c),
    as in the C++ code).
  * The random stream is numpy's PCG64 instead of Numerical Recipes' ran0,
    so individual instances are not bit-identical to the C++ output, but
    they are statistically equivalent.

Usage:
    python scripts/datasets/make_qap_dataset.py          # 50 uni + 50 rl, seed 23453464
    python scripts/datasets/make_qap_dataset.py --samples-per-type 100 --seed 1
    python scripts/datasets/make_qap_dataset.py --outdir ../instances
"""

import argparse
import csv
import math
import os

import numpy as np
from scipy import stats
from scipy.stats import qmc

# Fixed parameters of the rl (real-like) generator: C++ defaults
RL_A = -5
RL_B = 5
RL_M = 0
RL_K = 1
RL_m = 100
RL_OVERLAP = 0.7

# Fixed parameters of the uni (uniform) generator: C++ defaults
UNI_MAX_FLOW = 100
UNI_MAX_DIST = 100


def correlated_uniforms(v, c, rng):
    """Correlated uniform samples, equivalent to correl_val() in the C++ code.

    v : array of base uniforms in [0, 1)
    c : requested correlation in [-1, 1]
    Returns q with the same joint distribution as the C++ rejection sampler:
    a bivariate normal with correlation sign(c)*sqrt(|c|), mapped to uniform
    marginals via the cdf.
    """
    if c == 1:
        return v.copy()
    if c == -1:
        return 1.0 - v
    if c == 0:
        return rng.random(v.shape)
    rho_n = math.copysign(math.sqrt(abs(c)), c)
    z = rng.standard_normal(v.shape)
    vv = np.clip(v, 1e-12, 1.0 - 1e-12)
    return stats.norm.cdf(
        rho_n * stats.norm.ppf(vv) + math.sqrt(1.0 - rho_n * rho_n) * z
    )


def point_in_plane(M, K, m, max_points, rng):
    """Taillard'95 clustered points (port of point_in_plane in makeQAPrl.cc)."""
    pts = np.zeros((max_points, 2), dtype=np.int64)
    num = 0
    while num < max_points:
        Theta = rng.random() * 2.0 * math.pi
        R = int(rng.random() * M)
        N = int(rng.random() * K) + 1
        for _ in range(N):
            if num >= max_points:
                break
            theta = rng.random() * 2.0 * math.pi
            r = int(rng.random() * m)
            pts[num, 0] = int(R * math.cos(Theta) + r * math.cos(theta))
            pts[num, 1] = int(R * math.sin(Theta) + r * math.sin(theta))
            num += 1
    return pts


def generate_uni(n, m, rho, seed):
    """Uniform instance (procedure of makeQAPuni.cc)."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(n, k=1)
    ncells = len(iu[0])

    d = np.zeros((n, n), dtype=np.int64)
    d[iu] = 1 + (UNI_MAX_DIST * rng.random(ncells)).astype(np.int64)
    d = d + d.T

    flows = []
    r1 = None
    for k in range(m):
        f = np.zeros((n, n), dtype=np.int64)
        if k == 0:
            r1 = rng.random(ncells)
            f[iu] = 1 + (UNI_MAX_FLOW * r1).astype(np.int64)
        else:
            val = correlated_uniforms(r1, rho, rng)
            f[iu] = 1 + (UNI_MAX_FLOW * val).astype(np.int64)
        flows.append(f + f.T)
    return d, flows


def generate_rl(n, m, rho, seed):
    """Real-like instance (procedure of makeQAPrl.cc, C++ default parameters)."""
    A, B = RL_A, RL_B
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(n, k=1)
    ncells = len(iu[0])

    pts = point_in_plane(RL_M, RL_K, RL_m, n, rng)
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.sqrt((diff**2).sum(axis=2)).astype(np.int64)

    flows = []
    r1 = rng.random(ncells)
    f0 = np.zeros((n, n), dtype=np.int64)
    f0[iu] = (10.0 ** ((B - A) * r1 + A)).astype(np.int64)
    f0 = f0 + f0.T
    flows.append(f0)

    for k in range(1, m):
        r2 = rng.random(ncells)
        val = correlated_uniforms(r1, rho, rng)
        fk_corr = (10.0 ** ((B - A) * val + A)).astype(np.int64)
        draw = rng.random(ncells)
        fk_unc = np.where(f0[iu] == 0, (10.0 ** (draw * B)).astype(np.int64), 0)
        f = np.zeros((n, n), dtype=np.int64)
        f[iu] = np.where(r2 > RL_OVERLAP, fk_unc, fk_corr)
        flows.append(f + f.T)
    return d, flows


def write_instance(path, itype, n, m, rho, seed, d, flows):
    """Write one instance in the exact text layout of the C++ generators."""
    with open(path, "w", newline="\n") as f:
        if itype == "uni":
            f.write(
                "facilities = %d objectives = %d max_distances = %d max flows = %d "
                "correlation = %4.6f seed = %d\n"
                % (n, m, UNI_MAX_DIST, UNI_MAX_FLOW, rho, seed)
            )
        else:
            max_dist = int(d.max())
            max_flow = int(max(fl.max() for fl in flows))
            # Only the first header line is written: getQAP.cc cannot skip the
            # second rl header line ("correlation... A = ... B = ...") and its
            # values would leak into the distance matrix. The correlation and
            # the fixed A/B/M/K/m parameters are recorded in the split metadata.
            f.write(
                "facilities = %d objectives = %d max_distances = %d max flows = %d "
                "overlap =  %.2f seed = %d\n"
                % (n, m, max_dist, max_flow, RL_OVERLAP, seed)
            )

        for row in d:
            f.write(" ".join("%2d" % v for v in row) + "\n")
        for fl in flows:
            f.write("\n")
            for row in fl:
                f.write(" ".join("%2d" % v for v in row) + "\n")


def round_clip(x, lo, hi):
    return int(min(hi, max(lo, math.floor(x + 0.5))))


def main():
    ap = argparse.ArgumentParser(
        description="Generate a mQAP instance dataset via Latin hypercube sampling "
        "over (n, m, rho), for the 'uni' and 'rl' generator families."
    )
    ap.add_argument(
        "--samples-per-type",
        type=int,
        default=50,
        help="LHS samples per instance type (default 50 -> 100 instances total)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=23453464,
        help="base random seed (default 23453464, as in the C++ generators)",
    )
    ap.add_argument(
        "--n-min", type=int, default=10, help="minimum problem size (default 10)"
    )
    ap.add_argument(
        "--n-max", type=int, default=100, help="maximum problem size (default 100)"
    )
    ap.add_argument(
        "--m-min", type=int, default=2, help="minimum number of objectives (default 2)"
    )
    ap.add_argument(
        "--m-max", type=int, default=5, help="maximum number of objectives (default 5)"
    )
    ap.add_argument(
        "--outdir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "instances"),
        help="output directory (default: <generator folder>/instances)",
    )
    args = ap.parse_args()

    if args.n_min >= args.n_max or args.m_min >= args.m_max:
        ap.error("invalid ranges: need n-min < n-max and m-min < m-max")

    os.makedirs(args.outdir, exist_ok=True)

    generators = {"uni": generate_uni, "rl": generate_rl}
    records = []

    for t, (itype, gen) in enumerate(generators.items()):
        lhs_seed = args.seed + t * 7919
        try:  # scipy >= 1.16 renamed random_state to seed
            lhs = qmc.LatinHypercube(d=3, seed=lhs_seed)
        except TypeError:
            lhs = qmc.LatinHypercube(d=3, random_state=lhs_seed)
        samples = lhs.random(args.samples_per_type)

        for idx in range(args.samples_per_type):
            sn, sm, srho = samples[idx]
            n = round_clip(
                args.n_min + (args.n_max - args.n_min) * sn, args.n_min, args.n_max
            )
            m = round_clip(
                args.m_min + (args.m_max - args.m_min) * sm, args.m_min, args.m_max
            )
            rho = round(-1.0 + 2.0 * srho, 4)
            seed = args.seed + t * 100000 + idx

            d, flows = gen(n, m, rho, seed)
            fname = "%s_%03d_n%d_m%d_rho%.4f.txt" % (itype, idx, n, m, rho)
            fpath = os.path.join(args.outdir, fname)
            write_instance(fpath, itype, n, m, rho, seed, d, flows)

            records.append(
                {
                    "type": itype,
                    "n": n,
                    "m": m,
                    "rho": rho,
                    "seed": seed,
                    "file": fname,
                }
            )
            print("wrote %-38s n=%3d m=%d rho=%+.4f seed=%d" % (fname, n, m, rho, seed))

    output_root = os.path.dirname(os.path.normpath(args.outdir))
    split_name = os.path.basename(os.path.normpath(args.outdir))
    csv_path = os.path.join(output_root, f"{split_name}-metadata.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["type", "n", "m", "rho", "seed", "file"])
        writer.writeheader()
        writer.writerows(records)

    print("\n%d instances written to %s" % (len(records), args.outdir))
    print("metadata: %s" % csv_path)


if __name__ == "__main__":
    main()
