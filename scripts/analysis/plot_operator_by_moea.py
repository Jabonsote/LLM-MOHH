"""Generate operator-by-MOEA figures from an existing raw analysis.

This is a reporting-only script: it reads the already computed indicator CSVs
and median POFs. It never recomputes HV, Riesz, references, or statistics.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mohh.analysis.pof.io import read_pof_directory

INDICATORS = ("HV", "Riesz")


def _safe(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in text)


def _colors(names: list[str]) -> dict[str, tuple[float, float, float, float]]:
    palette = plt.get_cmap("tab10")
    return {name: palette(index % 10) for index, name in enumerate(names)}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _boxplots(values: pd.DataFrame, root: Path) -> list[Path]:
    paths: list[Path] = []
    for moea, group in values.groupby("moea", sort=True):
        candidates = sorted(group["candidate_id"].dropna().unique())
        colors = _colors(candidates)
        for indicator in INDICATORS:
            fig, ax = plt.subplots(figsize=(8, 5))
            data = [
                group.loc[group.candidate_id == c, indicator].dropna()
                for c in candidates
            ]
            artists = ax.boxplot(data, tick_labels=candidates, patch_artist=True)
            for artist, candidate in zip(artists["boxes"], candidates, strict=True):
                artist.set_facecolor(colors[candidate])
            ax.set_title(f"{indicator}: operadores dentro de {moea}")
            ax.set_xlabel("Operador")
            ax.set_ylabel(indicator)
            ax.grid(axis="y", alpha=0.25)
            path = root / moea / indicator / "boxplot-operadores.png"
            _save(fig, path)
            paths.append(path)
    return paths


def _scenario_means(values: pd.DataFrame, moea: str, indicator: str) -> pd.DataFrame:
    group = values[values.moea == moea].copy()
    group["scenario"] = (
        group["mop"].astype(str) + " | m=" + group["m"].astype(str)
        + " | N=" + group["N"].astype(str)
    )
    return group.groupby(["scenario", "candidate_id"], as_index=False)[indicator].mean()


def _summary_figures(values: pd.DataFrame, root: Path) -> list[Path]:
    paths: list[Path] = []
    for moea in sorted(values.moea.dropna().unique()):
        candidates = sorted(
            values.loc[values.moea == moea, "candidate_id"].dropna().unique()
        )
        colors = _colors(candidates)
        for indicator in INDICATORS:
            summary = _scenario_means(values, moea, indicator)
            scenarios = sorted(summary.scenario.unique())
            matrix = summary.pivot(
                index="scenario", columns="candidate_id", values=indicator
            )
            matrix = matrix.reindex(index=scenarios, columns=candidates)

            fig, ax = plt.subplots(
                figsize=(max(7, len(candidates) * 1.2), max(5, len(scenarios) * 0.3))
            )
            image = ax.imshow(
                matrix.to_numpy(dtype=float), aspect="auto", cmap="viridis"
            )
            ax.set_title(f"{indicator}: operador por escenario dentro de {moea}")
            ax.set_xlabel("Operador")
            ax.set_ylabel("Escenario")
            ax.set_xticks(range(len(candidates)), candidates, rotation=45, ha="right")
            ax.set_yticks(range(len(scenarios)), scenarios)
            fig.colorbar(image, ax=ax, label=indicator)
            heatmap = root / moea / indicator / "heatmap-operadores.png"
            _save(fig, heatmap)
            paths.append(heatmap)

            fig, ax = plt.subplots(figsize=(max(9, len(scenarios) * 0.35), 5))
            for candidate in candidates:
                data = summary[summary.candidate_id == candidate]
                positions = [scenarios.index(s) for s in data.scenario]
                ax.scatter(positions, data[indicator], s=45, alpha=0.75,
                           color=colors[candidate], label=candidate)
            ax.set_title(f"{indicator}: vista burbuja por operador dentro de {moea}")
            ax.set_xlabel("Escenario")
            ax.set_ylabel(indicator)
            ax.set_xticks(range(len(scenarios)), scenarios, rotation=75, ha="right")
            ax.legend(fontsize="small")
            ax.grid(alpha=0.25)
            bubble = root / moea / indicator / "bubble-operadores.png"
            _save(fig, bubble)
            paths.append(bubble)

        # Radar is only a visual profile; values are min-max scaled per indicator.
        profile = values[values.moea == moea].groupby("candidate_id")[
            list(INDICATORS)
        ].mean()
        profile = (profile - profile.min()) / (
            profile.max() - profile.min()
        ).replace(0, 1)
        angles = np.linspace(0, 2 * np.pi, len(INDICATORS), endpoint=False).tolist()
        angles.append(angles[0])
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        for candidate in candidates:
            row = profile.loc[candidate, list(INDICATORS)].tolist()
            row.append(row[0])
            ax.plot(angles, row, label=candidate, color=colors[candidate])
            ax.fill(angles, row, alpha=0.06, color=colors[candidate])
        ax.set_xticks(angles[:-1], INDICATORS)
        ax.set_ylim(0, 1)
        ax.set_title(f"Perfil normalizado de operadores dentro de {moea}")
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize="small")
        radar = root / moea / "radar-operadores.png"
        _save(fig, radar)
        paths.append(radar)
    return paths


def _median_pofs_by_moea(analysis: Path) -> dict[str, list]:
    pofs = read_pof_directory(analysis / "medians" / "HV")
    by_moea: dict[str, list] = {}
    for pof in pofs:
        if pof.metadata is not None:
            by_moea.setdefault(pof.metadata.moea, []).append(pof)
    return by_moea


def _front_scatter_figures(
    items: list, candidates: list[str], colors: dict, root: Path, moea: str
) -> list[Path]:
    paths: list[Path] = []
    two_d = [p for p in items if p.n_obj >= 2]
    if two_d:
        fig, ax = plt.subplots(figsize=(8, 6))
        for pof in two_d:
            candidate = pof.metadata.candidate_id
            ax.scatter(pof.points[:, 0], pof.points[:, 1], s=8, alpha=0.16,
                       color=colors[candidate], label=candidate)
        ax.set_title(f"POFs medianos HV: operadores dentro de {moea}")
        ax.set_xlabel("Objetivo 1")
        ax.set_ylabel("Objetivo 2")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            dict(zip(labels, handles)).values(),
            dict(zip(labels, handles)).keys(),
            fontsize="small",
        )
        path = root / moea / "scatter-2d-operadores.png"
        _save(fig, path)
        paths.append(path)

    three_d = [p for p in items if p.n_obj >= 3]
    if three_d:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(projection="3d")
        for pof in three_d:
            candidate = pof.metadata.candidate_id
            ax.scatter(pof.points[:, 0], pof.points[:, 1], pof.points[:, 2],
                       s=7, alpha=0.16, color=colors[candidate], label=candidate)
        ax.set_title(f"POFs medianos HV: operadores dentro de {moea}")
        ax.set_xlabel("Objetivo 1")
        ax.set_ylabel("Objetivo 2")
        ax.set_zlabel("Objetivo 3")
        path = root / moea / "scatter-3d-operadores.png"
        _save(fig, path)
        paths.append(path)
    return paths


def _parallel_front_figure(
    items: list, candidates: list[str], colors: dict, root: Path, moea: str
) -> list[Path]:
    dimensions = max((p.n_obj for p in items), default=0)
    if dimensions < 2:
        return []
    fig, ax = plt.subplots(figsize=(11, 6))
    axes = np.arange(dimensions)
    for pof in items:
        candidate = pof.metadata.candidate_id
        for row in pof.points:
            ax.plot(axes[:row.size], row, color=colors[candidate], alpha=0.08)
    ax.set_xticks(axes, [f"Objetivo {i + 1}" for i in axes])
    ax.set_title(f"Coordenadas paralelas: operadores dentro de {moea}")
    ax.set_ylabel("Valor objetivo crudo")
    handles = [plt.Line2D([], [], color=colors[c], label=c) for c in candidates]
    ax.legend(handles=handles, fontsize="small")
    path = root / moea / "parallel-coordinates-operadores.png"
    _save(fig, path)
    return [path]


def _front_figures(analysis: Path, root: Path) -> list[Path]:
    paths: list[Path] = []
    by_moea = _median_pofs_by_moea(analysis)

    for moea, items in sorted(by_moea.items()):
        candidates = sorted({p.metadata.candidate_id for p in items if p.metadata})
        colors = _colors(candidates)
        paths += _front_scatter_figures(items, candidates, colors, root, moea)
        paths += _parallel_front_figure(items, candidates, colors, root, moea)
    return paths


def _copy_cd(analysis: Path, root: Path) -> list[Path]:
    paths: list[Path] = []
    for moea in sorted(
        p.name for p in (analysis / "global-ranks").iterdir() if p.is_dir()
    ):
        source = analysis / "global-ranks" / moea / "hv-global-ranks-cd.png"
        if source.exists():
            target = root / moea / "critical-differences-operadores.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            paths.append(target)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    csv_path = args.analysis_dir / "per-run-values" / "raw-indicator-values.csv"
    values = pd.read_csv(csv_path)
    required = {"moea", "candidate_id", "mop", "m", "N", *INDICATORS}
    missing = required - set(values.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = _boxplots(values, args.output_dir)
    paths += _summary_figures(values, args.output_dir)
    paths += _front_figures(args.analysis_dir, args.output_dir)
    paths += _copy_cd(args.analysis_dir, args.output_dir)
    manifest = {
        "source": str(args.analysis_dir),
        "comparison": "candidate/operator within each MOEA",
        "indicator_values_reused": True,
        "hv_or_riesz_recomputed": False,
        "figures": [str(path.relative_to(args.output_dir)) for path in paths],
    }
    (args.output_dir / "figures-manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(paths)} figures to {args.output_dir}")


if __name__ == "__main__":
    main()
