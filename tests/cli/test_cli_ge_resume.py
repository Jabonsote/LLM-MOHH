"""End-to-end coverage for resuming persisted GE runs."""

import hashlib
import json

import pytest

from mohh.cli.main import main
from mohh.core.identity import config_id
from mohh.experiments.ge_verification import verify_run
from mohh.infrastructure.checkpoints.codec import digest, encode
from tests.cli.test_cli_ge import _configuration, _latest_checkpoint


def _interrupt_after_checkpoint(monkeypatch, checkpoint_generation=1):
    from mohh.cli import ge as cli_ge

    run = cli_ge.run_configured_ge

    def interrupt(*args, **kwargs):
        observer = kwargs["on_generation"]

        def save_then_interrupt(snapshot):
            observer(snapshot)
            if snapshot.generation == checkpoint_generation:
                raise RuntimeError("synthetic interruption")

        kwargs["on_generation"] = save_then_interrupt
        return run(*args, **kwargs)

    monkeypatch.setattr(cli_ge, "run_configured_ge", interrupt)


def _create_interrupted(tmp_path, monkeypatch, capsys, checkpoint_generation=1):
    configuration = _configuration(tmp_path)
    raw = json.loads(configuration.read_text(encoding="utf-8"))
    raw["search"]["generations"] = 3
    configuration.write_text(json.dumps(raw), encoding="utf-8")
    source = tmp_path / "interrupted"
    _interrupt_after_checkpoint(monkeypatch, checkpoint_generation)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        main(
            [
                "search",
                "ge",
                "run",
                str(configuration),
                "--output-dir",
                str(source),
            ]
        )
    capsys.readouterr()
    return source


def test_ge_cli_resume_restores_artifacts_and_continues_search(
    tmp_path, monkeypatch, capsys
):
    source = _create_interrupted(tmp_path, monkeypatch, capsys)
    before = {
        path.relative_to(source): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }
    output = tmp_path / "resumed"

    assert (
        main(["search", "ge", "resume", str(source), "--output-dir", str(output)]) == 0
    )
    capsys.readouterr()

    assert verify_run(output)
    assert not (source / "run.json").exists()
    after = {
        path.relative_to(source): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*")
        if path.is_file()
    }
    assert after == before
    result = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert result["result"]["generations"] == 3
    assert result["checkpoint"]["generation"] == 3


def test_resume_case_use_continues_from_serialized_checkpoint(
    tmp_path, monkeypatch, capsys
):
    source = _create_interrupted(tmp_path, monkeypatch, capsys)
    from mohh.experiments.ge_resume import resume_ge_run

    output = tmp_path / "api-resumed"
    result = resume_ge_run(source, output)

    assert result.search.generations == 3
    assert verify_run(output)


def test_ge_cli_publishes_and_resumes_generation_zero_checkpoint(
    tmp_path, monkeypatch, capsys
):
    source = _create_interrupted(tmp_path, monkeypatch, capsys, checkpoint_generation=0)

    from mohh.experiments.ge_resume_state import load_interrupted_run

    interrupted = load_interrupted_run(source)
    assert interrupted.snapshot.generation == 0
    assert interrupted.snapshot.variation_events == ()

    output = tmp_path / "generation-zero-resumed"
    assert (
        main(["search", "ge", "resume", str(source), "--output-dir", str(output)]) == 0
    )
    capsys.readouterr()
    assert verify_run(output)


def test_resume_migrates_pre_profile_checkpoint_to_morales(
    tmp_path, monkeypatch, capsys
):
    source = _create_interrupted(tmp_path, monkeypatch, capsys)
    config_path = source / "config.resolved.json"
    resolved = json.loads(config_path.read_text(encoding="utf-8"))
    resolved["search"].pop("variation_profile")
    config_path.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    provenance = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    source_id = config_id({"configuration": resolved, "provenance": provenance})

    for checkpoint_path in (source / "checkpoints").glob("generation-*.json"):
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        checkpoint["schema"] = "ge-checkpoint-13"
        checkpoint["identity"]["experiment_id"] = source_id
        checkpoint["identity"]["protocol_version"] = "ge-search-6"
        checkpoint["state"]["search_config"].pop("variation_profile")
        unsigned = {
            key: value
            for key, value in checkpoint.items()
            if key != "checkpoint_sha256"
        }
        checkpoint["checkpoint_sha256"] = digest(encode(unsigned))
        checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    from mohh.experiments.ge_resume_state import load_interrupted_run

    migrated = load_interrupted_run(source)
    morales = "morales-operator-distributions-v1"
    assert migrated.config.search.variation_profile == morales
    assert migrated.snapshot.search_config is not None
    assert migrated.snapshot.search_config.variation_profile == morales
    assert migrated.source_experiment_id == source_id

    output = tmp_path / "legacy-resumed"
    main(["search", "ge", "resume", str(source), "--output-dir", str(output)])
    capsys.readouterr()
    assert verify_run(output)
    assert (
        json.loads((output / "config.resolved.json").read_text())["search"][
            "variation_profile"
        ]
        == "morales-operator-distributions-v1"
    )


def test_resume_rejects_changed_checkpoint_without_consuming_source(
    tmp_path, monkeypatch, capsys
):
    source = _create_interrupted(tmp_path, monkeypatch, capsys)
    checkpoint = _latest_checkpoint(source / "checkpoints")
    checkpoint.write_text("{}", encoding="utf-8")
    before = checkpoint.read_bytes()

    with pytest.raises(SystemExit):
        main(
            ["search", "ge", "run", str(source), "--output-dir", str(tmp_path / "out")]
        )

    assert checkpoint.read_bytes() == before
    assert not (tmp_path / "out").exists()
    assert "checkpoint hash" in capsys.readouterr().err


def test_resume_falls_back_when_latest_checkpoint_is_symlinked(
    tmp_path, monkeypatch, capsys
):
    source = _create_interrupted(tmp_path, monkeypatch, capsys)
    checkpoint = _latest_checkpoint(source / "checkpoints")
    moved = checkpoint.with_suffix(".copy")
    moved.write_bytes(checkpoint.read_bytes())
    checkpoint.unlink()
    checkpoint.symlink_to(moved.name)

    from mohh.experiments.ge_resume_state import load_interrupted_run

    run = load_interrupted_run(source)
    assert run.snapshot.generation == 0


def test_resume_rejects_completed_run(tmp_path, monkeypatch, capsys):
    source = _create_interrupted(tmp_path, monkeypatch, capsys)
    from mohh.experiments.ge_resume import resume_ge_run

    (source / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="completed GE runs"):
        resume_ge_run(source, tmp_path / "out")
