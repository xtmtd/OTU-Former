"""Nested ``downstream classify`` CLI, leaf schema keys and argv tokens."""

from __future__ import annotations

import re
import shlex

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from otuformer import cli_schema
from otuformer.cli import docs_url
from otuformer.cli.main import app

RUNNER = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Help output without ANSI colour, so assertions work on any terminal."""
    return _ANSI.sub("", text)

LEAVES = (
    "downstream classify train",
    "downstream classify predict",
    "downstream classify retrieve",
    "downstream classify knn",
    "downstream classify calibrate",
    "downstream classify evaluate",
)
GROUPS = ("downstream", "downstream classify")


def executable_paths() -> list[tuple[str, ...]]:
    """Every runnable leaf path, by walking the runtime Click/Typer tree."""

    def walk(command, prefix: tuple[str, ...] = ()):
        children = getattr(command, "commands", None) or {}
        if not children:
            yield prefix
            return
        for name, child in children.items():
            yield from walk(child, prefix + (name,))

    return [path for path in walk(get_command(app)) if path]


def leaf_key(path: tuple[str, ...]) -> str:
    return " ".join(path)


# ------------------------------------------------------------------- tree

def test_downstream_precedes_update_in_root_help() -> None:
    result = RUNNER.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    commands = [
        line
        for line in _plain(result.output).splitlines()
        if re.search(r"\b(?:downstream|update)\b", line)
    ]
    assert len(commands) == 2
    assert "downstream" in commands[0]
    assert "update" in commands[1]


def test_both_parent_groups_are_help_only_and_exit_zero() -> None:
    for group in GROUPS:
        result = RUNNER.invoke(app, group.split() + ["--help"])
        assert result.exit_code == 0, result.output
        assert "classify" in _plain(result.output) or group == "downstream classify"
        # A group must never expose a leaf's feature-source requirement.
        assert "--checkpoint PATH" not in _plain(result.output)

    # A group with no leaf invocation must not run an analysis.
    for group in GROUPS:
        bare = RUNNER.invoke(app, group.split())
        # Help-only: the group prints its help and runs no analysis. Typer
        # reports a bare group invocation through its own exit path, so the
        # assertion is on the rendered help, not on the code.
        assert "--checkpoint PATH" not in _plain(bare.output)
        assert "train" in _plain(bare.output)


def test_every_leaf_resolves_and_requires_out_dir() -> None:
    for leaf in LEAVES:
        result = RUNNER.invoke(app, leaf.split() + ["--help"])
        assert result.exit_code == 0, (leaf, result.output)
        assert "--out-dir" in _plain(result.output), leaf


@pytest.mark.parametrize("leaf", LEAVES)
def test_classify_help_example_passes_cli_option_validation(leaf: str, monkeypatch) -> None:
    from otuformer.cli import downstream_support
    from otuformer.cli.constraints import validate_downstream

    name = leaf.rsplit(" ", 1)[-1]
    result = RUNNER.invoke(app, [*leaf.split(), "-h"], env={"COLUMNS": "100"})
    assert result.exit_code == 0, result.output
    output = _plain(result.output)
    assert docs_url("downstream-classify") + f"#{name}" in "".join(output.split())
    example = output.split("Example:", 1)[1].split("Docs:", 1)[0]
    example = "\n".join(line.rstrip() for line in example.splitlines())
    argv = shlex.split(example.replace("\\\n", ""))
    assert argv[:4] == ["otuformer", *leaf.split()]

    def validate_example(ctx, operation, log_file, values):
        assert operation == name
        validate_downstream(
            operation,
            downstream_support._present(values),
            explicit_options=frozenset(downstream_support._explicit(ctx, values)),
        )

    monkeypatch.setattr(downstream_support, "run_leaf", validate_example)
    example_run = RUNNER.invoke(app, argv[1:])
    assert example_run.exit_code == 0, (example_run.output, example_run.exception)


@pytest.mark.parametrize("leaf", LEAVES[:-1])
def test_checkpoint_help_lists_evaluation_transforms(leaf: str) -> None:
    result = RUNNER.invoke(app, [*leaf.split(), "-h"])
    assert result.exit_code == 0, result.output
    output = "".join(_plain(result.output).replace("│", "").split())
    assert "--eval-transform" in output
    assert "center-crop(Resize+CenterCrop)" in output
    assert "whole-specimen-pad(aspect-preservingsquarepadding)" in output


def test_leaves_expose_only_named_long_options() -> None:
    for leaf in LEAVES:
        command = get_command(app)
        for part in leaf.split():
            command = command.commands[part]
        for parameter in command.params:
            if parameter.name in {"ctx", "help"}:
                continue
            spellings = list(parameter.opts or []) + list(
                parameter.secondary_opts or []
            )
            assert spellings, (leaf, parameter.name)
            assert all(option.startswith("--") for option in spellings), (
                leaf,
                parameter.name,
                spellings,
            )


def test_legacy_root_commands_are_unchanged() -> None:
    root_names = {name for name, _ in _root_entries()}
    assert root_names == {
        "doctor",
        "pretrain",
        "finetune",
        "extract",
        "cluster",
        "annotate",
        "diversity",
        "cam",
        "export",
        "update",
        "downstream",
    }


def _root_entries():
    root = get_command(app)
    return [(name, command) for name, command in root.commands.items()]


# ------------------------------------------------------------------ schema

def test_schema_keys_are_full_leaf_paths_without_the_groups() -> None:
    schema = cli_schema.export_cli_schema()

    keys = set(schema["commands"])
    assert keys >= set(LEAVES)
    assert not keys & set(GROUPS)
    assert schema["schema_version"] == 1


def test_schema_leaf_entries_match_their_runtime_callbacks() -> None:
    schema = cli_schema.export_cli_schema()

    for leaf in LEAVES:
        entry = schema["commands"][leaf]
        assert entry["path"] == leaf
        assert entry["callback"] == "command"
        names = [item["name"] for item in entry["parameters"]]
        assert "out_dir" in names, leaf
        command = get_command(app)
        for part in leaf.split():
            command = command.commands[part]
        live = [parameter.name for parameter in command.params]
        assert names == live, leaf


def test_command_lookup_accepts_legacy_names_and_leaf_paths() -> None:
    assert "pretrain" in cli_schema.export_cli_schema("pretrain")["commands"]
    exported = cli_schema.export_cli_schema("downstream classify predict")
    assert set(exported["commands"]) == {"downstream classify predict"}


def test_group_lookup_fails_with_descendant_hint() -> None:
    for group in GROUPS:
        with pytest.raises(ValueError) as caught:
            cli_schema.export_cli_schema(group)
        message = str(caught.value)
        assert "downstream classify" in message
        assert "predict" in message


def test_executable_path_count_is_derived_from_the_runtime_tree() -> None:
    paths = executable_paths()
    schema = cli_schema.export_cli_schema()

    assert {leaf_key(path) for path in paths} == set(schema["commands"])
    assert len(paths) == len(schema["commands"])
    for group in GROUPS:
        assert tuple(group.split()) not in paths


# -------------------------------------------------------------------- argv

def test_build_argv_splits_a_leaf_key_into_separate_tokens() -> None:
    argv = cli_schema.build_argv(
        "downstream classify predict",
        {
            "head": "h.bin",
            "input_data": "q.csv",
            "embeddings": ["f.csv"],
            "feature_id": "f1",
            "out_dir": "runs/x",
        },
        executable=["otuformer"],
    )

    assert argv[:4] == ["otuformer", "downstream", "classify", "predict"]
    parsed = shlex.split(shlex.join(argv))
    assert parsed == argv


def test_proposal_card_renders_an_executable_leaf_command() -> None:
    card = cli_schema.render_parameter_card(
        "downstream classify predict",
        {
            "head": "h.bin",
            "input_data": "q.csv",
            "embeddings": ["f.csv"],
            "feature_id": "f1",
            "out_dir": "runs/x",
        },
        executable=["otuformer"],
    )

    line = next(row for row in card.splitlines() if row.startswith("Proposed command:"))
    rendered = line.split("Proposed command:", 1)[1].strip()
    assert rendered.startswith("otuformer downstream classify predict")
    assert shlex.split(rendered)[:4] == ["otuformer", "downstream", "classify", "predict"]


def test_resume_card_distinguishes_inherited_fit_defaults(tmp_path):
    command = "downstream classify train"
    params = {
        "train_data": "train.csv", "val_data": "val.csv", "embeddings": ["train.features.csv", "val.features.csv"],
        "feature_id": "f1", "resume": "head_epoch_0001.pth", "out_dir": str(tmp_path / "branch"),
        "max_epochs": 60,
    }
    validation = cli_schema.validate_parameters(command, params)
    assert validation["provenance"]["monitor"] == "omitted-inherited"
    argv = cli_schema.build_argv(command, params, executable=["otuformer"])
    assert "--monitor" not in argv
    assert argv[argv.index("--resume") + 1] == params["resume"]
    assert argv[argv.index("--max-epochs") + 1] == "60"
    with pytest.raises(ValueError, match="--resume and --overwrite"):
        cli_schema.validate_parameters(command, {**params, "overwrite": True})


# -------------------------------------------------------------- constraints

def test_each_leaf_carries_its_path_roles() -> None:
    from otuformer.cli.constraints import parameter_constraints

    expected = {
        "downstream classify train": {
            "train_data": "label_csv",
            "val_data": "label_csv",
            "input_images_dir": "images_dir",
            "out_dir": "output_dir",
        },
        "downstream classify predict": {
            "input_data": "label_csv",
            "gallery_data": "label_csv",
            "input_images_dir": "images_dir",
            "out_dir": "output_dir",
        },
    }
    for leaf, roles in expected.items():
        rules = parameter_constraints(leaf)
        for name, role in roles.items():
            assert rules[name]["path_role"] == role, (leaf, name)


def test_output_dir_requirement_covers_every_leaf() -> None:
    from otuformer.cli.constraints import validate_constraints

    for leaf in LEAVES:
        if leaf.endswith("evaluate"):
            values = {"predictions": "p.csv", "truth_data": "t.csv"}
        else:
            values = {"checkpoint": "m.pth", "input_images_dir": "images"}
        if leaf.endswith(" knn"):
            values["k"] = 5
        if leaf.endswith(" calibrate"):
            values.update({"head": "h.bin", "known_data": "k.csv", "score_method": "max-softmax", "max_known_frr": 0.1})
        unresolved = validate_constraints(leaf, values, explicit_options=frozenset())
        assert any("out-dir" in item for item in unresolved), leaf


def test_unregistered_paths_still_fail() -> None:
    from otuformer.cli.constraints import parameter_constraints, validate_constraints

    for path in ("downstream", "downstream classify", "downstream classify nope"):
        with pytest.raises(ValueError, match="unknown command"):
            parameter_constraints(path)
        with pytest.raises(ValueError, match="unknown command"):
            validate_constraints(path, {}, explicit_options=frozenset())


# ------------------------------------------------------------------ provenance

def test_execution_failure_keeps_live_output_and_log_without_success_record(
    tmp_path, monkeypatch
) -> None:
    """After preflight, the output is live and a later error leaves evidence."""
    from otuformer.downstream.classify import operations

    prediction = tmp_path / "prediction.csv"
    prediction.write_text("sample_id,candidate\nq1,alpha\n", encoding="utf-8")
    truth = tmp_path / "truth.csv"
    truth.write_text("image,label\nq1,alpha\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("old output\n", encoding="utf-8")

    def fail_after_live_setup(operation, command, values, target, prepared):
        assert target == out
        assert (target / "logs" / "downstream-classify-evaluate.log").is_file()
        (target / "partial.txt").write_text("execution started\n", encoding="utf-8")
        raise ValueError("injected execution failure")

    monkeypatch.setattr(operations, "execute", fail_after_live_setup)
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "evaluate",
            "--predictions", str(prediction), "--truth-data", str(truth),
            "--out-dir", str(out), "--overwrite",
        ],
    )

    assert result.exit_code == 2, result.output
    assert not (out / "old.txt").exists()
    assert (out / "partial.txt").read_text(encoding="utf-8") == "execution started\n"
    log = (out / "logs" / "downstream-classify-evaluate.log").read_text()
    assert "Command:" in log
    assert "injected execution failure" in log
    assert not (out / "run_provenance.json").exists()


def test_downstream_records_use_the_shared_envelope() -> None:
    from otuformer.downstream.classify.records import build_downstream_record

    record = build_downstream_record(
        command="downstream classify predict",
        operation="predict",
        artifact_type="closed_set_predictions",
        requested={"input_data": "q.csv", "out_dir": "runs/x"},
        effective={"feature_mode": "embedding_csv", "feature_id": "f1"},
        roles={"input": {"rows": 3, "id_policy": "image"}},
        artifacts=[{"path": "predictions.csv", "rows": 3}],
    )

    assert record["command"] == "downstream classify predict"
    assert record["schema_version"] == 1
    assert record["status"] == "completed"
    for field in ("split", "held_out_test", "task_head", "calibration", "thresholds"):
        assert field in record, field
        assert record[field]["status"] == "not_provided"

def test_training_controls_help_and_evaluate_boundary() -> None:
    """Train exposes the four controls; evaluate exposes no inference inputs."""
    train = _plain(RUNNER.invoke(app, ["downstream", "classify", "train", "--help"]).output)
    for flag in (
        "--lr-schedule",
        "--warmup-epochs",
        "--trainable-blocks",
        "--backbone-learning-rate",
    ):
        assert flag in train, flag
    assert "default: constant" in train.lower() or "constant" in train
    # Defaults that matter for the documented contract.
    train_params = {
        parameter.name: parameter
        for parameter in get_command(app).commands["downstream"].commands[
            "classify"
        ].commands["train"].params
    }
    assert train_params["trainable_blocks"].default == 0
    assert train_params["lr_schedule"].default == "constant"
    assert train_params["warmup_epochs"].default == 0.0
    assert train_params["backbone_learning_rate"].default is None
    assert train_params["backbone_learning_rate"].opts == ["--backbone-learning-rate"]

    evaluate = _plain(
        RUNNER.invoke(app, ["downstream", "classify", "evaluate", "--help"]).output
    )
    for flag in (
        "--checkpoint",
        "--input-images-dir",
        "--head",
        "--feature-branch",
        "--trainable-blocks",
        "--lr-schedule",
    ):
        assert flag not in evaluate, flag
