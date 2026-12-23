"""Shared CLI helpers."""

from __future__ import annotations

import shlex

import typer

from otuformer.constants import (
    FINETUNE_AUGMENTATIONS,
    ORIENTATION_POLICIES,
    PRETRAIN_AUGMENTATIONS,
    RELATIONAL_CENTER_SOURCE_CHOICES,
    RELATIONAL_PAIRING_CHOICES,
    RELATIONAL_TEACHER_VIEW_CHOICES,
)
from otuformer.cli.constraints import (
    validate_augmentation_profile,
    validate_orientation_policy,
    validate_size_option,
)

SIZE_EXAMPLES = "Common examples: 224, 384, 448 (e.g. 518 for patch-14 models)."

# Published documentation. The wheel ships only ``src/otuformer``, so a
# repository-relative path would be dead for anyone who installed via pip or
# ``otuformer update``; help text points at the GitHub URL instead.
DOCS_BASE_URL = "https://github.com/xtmtd/OTU-Former/blob/main/docs"
README_URL = "https://github.com/xtmtd/OTU-Former/blob/main/README.md"


def docs_url(name: str) -> str:
    """Published URL of a command or reference document under docs/commands/."""
    return f"{DOCS_BASE_URL}/commands/{name}.md"

# Shell-completion choices. These are the canonical shared constants, so the
# CLI, the training code, the validators, and the schema export stay in sync by
# construction instead of by a duplicated copy.
_PRETRAIN_AUGMENTATION_CHOICES = PRETRAIN_AUGMENTATIONS
_FINETUNE_AUGMENTATION_CHOICES = FINETUNE_AUGMENTATIONS
_ORIENTATION_POLICY_CHOICES = ORIENTATION_POLICIES
_RELATIONAL_TEACHER_VIEW_CHOICES = RELATIONAL_TEACHER_VIEW_CHOICES
_RELATIONAL_CENTER_SOURCE_CHOICES = RELATIONAL_CENTER_SOURCE_CHOICES
_RELATIONAL_PAIRING_CHOICES = RELATIONAL_PAIRING_CHOICES


def pretrain_augmentation_choices() -> list[str]:
    """Shell-completion choices for ``pretrain --augmentation``."""
    return list(_PRETRAIN_AUGMENTATION_CHOICES)


def finetune_augmentation_choices() -> list[str]:
    """Shell-completion choices for ``finetune --augmentation``."""
    return list(_FINETUNE_AUGMENTATION_CHOICES)


def orientation_policy_choices() -> list[str]:
    """Shell-completion choices for ``--orientation-policy``."""
    return list(_ORIENTATION_POLICY_CHOICES)


def relational_teacher_view_choices() -> list[str]:
    """Shell-completion choices for ``pretrain --relational-teacher-views``."""
    return list(_RELATIONAL_TEACHER_VIEW_CHOICES)


def relational_center_source_choices() -> list[str]:
    """Shell-completion choices for ``pretrain --relational-center-source``."""
    return list(_RELATIONAL_CENTER_SOURCE_CHOICES)


def relational_pairing_choices() -> list[str]:
    """Shell-completion choices for ``pretrain --relational-pairing``."""
    return list(_RELATIONAL_PAIRING_CHOICES)


def _parse_size(value: str, *, stage: str) -> int | None:
    """Parse ``auto`` or a positive integer size; ``None`` means auto."""
    try:
        return validate_size_option(value, stage=stage)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


def requested_display(requested: str, parsed: int | None) -> int | str:
    """Render a keyword-or-number option by the word or number requested.

    ``--global-crop-size auto`` must read ``auto`` in the run log, not the
    internal ``None`` placeholder ``_parse_size`` returns for it.
    """
    return requested if parsed is None else parsed


def _validate_augmentation(value: str | None, *, stage: str) -> None:
    """Reject an unknown augmentation profile before any training starts."""
    try:
        validate_augmentation_profile(value, stage=stage)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--augmentation") from None


def _validate_orientation_policy(value: str | None) -> None:
    """Reject an unknown orientation policy before any training starts."""
    try:
        validate_orientation_policy(value)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--orientation-policy") from None


def resolve_feature_branch(ctx: typer.Context, feature_branch: str) -> bool:
    """Map the canonical --feature-branch selector onto the weight-source flag.

    Validation lives in ``constraints.normalize_feature_branch`` so the CLI and
    the schema accept exactly the same inputs.
    """
    from otuformer.cli.constraints import normalize_feature_branch

    explicit = (
        {"feature_branch"}
        if source_is_commandline(ctx.get_parameter_source("feature_branch"))
        else set()
    )
    try:
        resolved, _ = normalize_feature_branch(
            {"use_student": False, "feature_branch": feature_branch},
            frozenset(explicit),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="feature_branch") from None
    return bool(resolved["use_student"])


def source_is_commandline(source: object) -> bool:
    """True when a parameter came from the command line.

    Compares by name so both external Click and Typer's vendored Click
    ``ParameterSource`` enums are accepted.
    """
    return getattr(source, "name", None) == "COMMANDLINE"


def format_user_command(
    ctx: typer.Context, params: dict[str, object], command: str
) -> str:
    """Rebuild the invocation that was actually typed, for the run log.

    Only command-line-sourced parameters are echoed, so a copied line reruns
    the same command instead of its defaults. A boolean flag is written as
    ``--flag`` (never ``--flag true``), matching how Typer parses it. Values are
    POSIX-shell quoted, so a path containing spaces survives the copy.
    """
    parts = ["otuformer", command]
    params_by_name = {
        param.name: param
        for param in getattr(getattr(ctx, "command", None), "params", ())
        if getattr(param, "opts", None) and param.opts[0].startswith("--")
    }
    options = {name: param.opts[0] for name, param in params_by_name.items()}
    for key, value in params.items():
        if not source_is_commandline(ctx.get_parameter_source(key)):
            continue
        option = options.get(key, f"--{key.replace('_', '-')}")
        if isinstance(value, bool):
            if value:
                parts.append(option)
            else:
                secondary = list(
                    getattr(params_by_name.get(key), "secondary_opts", ()) or ()
                )
                if secondary:
                    parts.append(secondary[0])
            continue
        if value in (None, ""):
            continue
        if isinstance(value, (list, tuple)):
            # A repeatable option replays once per element (master design §2.3:
            # the line must be copy-runnable, so it cannot render a list repr).
            for item in value:
                parts.extend([option, shlex.quote(str(item))])
            continue
        parts.extend([option, shlex.quote(str(value))])
    return " ".join(parts)
