"""Nested ``downstream classify`` CLI, leaf schema keys and argv tokens."""

from __future__ import annotations

import shlex

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from otuformer import cli_schema
from otuformer.cli.main import app

RUNNER = CliRunner()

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

def test_both_parent_groups_are_help_only_and_exit_zero() -> None:
    for group in GROUPS:
        result = RUNNER.invoke(app, group.split() + ["--help"])
        assert result.exit_code == 0, result.output
        assert "classify" in result.output or group == "downstream classify"
        # A group must never expose a leaf's feature-source requirement.
        assert "--checkpoint PATH" not in result.output

    # A group with no leaf invocation must not run an analysis.
    for group in GROUPS:
        bare = RUNNER.invoke(app, group.split())
        # Help-only: the group prints its help and runs no analysis. Typer
        # reports a bare group invocation through its own exit path, so the
        # assertion is on the rendered help, not on the code.
        assert "--checkpoint PATH" not in bare.output
        assert "train" in bare.output


def test_every_leaf_resolves_and_requires_out_dir() -> None:
    for leaf in LEAVES:
        result = RUNNER.invoke(app, leaf.split() + ["--help"])
        assert result.exit_code == 0, (leaf, result.output)
        assert "--out-dir" in result.output, leaf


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

def test_downstream_records_use_the_shared_envelope() -> None:
    from otuformer.downstream.records import build_downstream_record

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