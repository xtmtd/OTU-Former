"""Task 3 naming and help-panel conventions.

Static checks over the shipped Typer tree: the approved canonical spellings are
declared first with the legacy spellings retained as aliases, and every option
panel follows the input -> task -> runtime -> output family order from the
documentation conventions (Section 5).
"""

from __future__ import annotations

import pytest
from typer.main import get_command

from otuformer.cli.main import app

FAMILY_RANK = {
    "Input and identity": 0,
    "Input and output": 0,
    "Input data": 0,
    "Input": 0,
    "Input, output, and initialization": 0,
    "Model and feature source": 1,
    "Feature source": 1,
    "Model": 1,
    "Export contract": 2,
    "Clustering": 2,
    "Support estimation": 2,
    "Annotation display": 2,
    "Diversity metrics": 2,
    "CAM generation": 2,
    "Rejection": 2,
    "Ranking": 2,
    "Calibration": 2,
    "Discovery": 2,
    "Inference": 2,
    "Optimization": 2,
    "Validation and checkpoints": 2,
    "Augmentation": 2,
    "Evaluation and reporting": 2,
    "Sections and filtering": 2,
    "Axes and calibration": 2,
    "Skeleton": 2,
    "Preprocessing and geometry": 2,
    "Embedding output": 2,
    "Embedding evaluation and visualization": 2,
    "Spatial output and diagnostics": 2,
    "CLS objective": 2,
    "Relational targets": 2,
    "DINO targets": 2,
    "Shared regularization": 2,
    "Patch objectives": 2,
    "Optimization and teacher": 2,
    "Metric objective": 2,
    "Pseudo-label round": 2,
    "Views and augmentation": 2,
    "Runtime and reproducibility": 3,
    "Output and safety": 4,
    "Safety": 4,
    "Recovery and safety": 4,
}

ALIASED = {
    "cam": [("images_dir", "--input-images-dir", "--images-dir"),
            ("label_csv", "--input-data", "--label-csv")],
    "cluster": [("random_state", "--seed", "--random-state"),
                ("num_replicates", "--support-replicates", "--num-replicates"),
                ],
    "diversity": [("nj_bootstrap", "--support-replicates", "--nj-bootstrap"),
                  ("nj_bootstrap_mode", "--support-mode", "--nj-bootstrap-mode"),
                  ("nj_subsample_ratio", "--subsample-ratio", "--nj-subsample-ratio"),
                  ],
    "pretrain": [("lr", "--learning-rate", "--lr")],
    "finetune": [("finetune_epochs", "--max-epochs", "--finetune-epochs"),
                 ("finetune_lr", "--backbone-learning-rate", "--finetune-lr"),
                 ("metric_head_lr", "--head-learning-rate", "--metric-head-lr"),
                 ],
    "extract": [("label_csv", "--input-data", "--label-csv"),
                ],
    "downstream measure": [("visualise", "--visualize", "--visualise")],
    "downstream classify train": [("monitor", "--select-by", "--monitor")],
}


def _leaves():
    root = get_command(app)
    found = {}

    def walk(command, path=()):
        subcommands = getattr(command, "commands", None)
        if subcommands:
            for name, child in subcommands.items():
                walk(child, path + (name,))
            return
        found[" ".join(path)] = command

    walk(root)
    return found


LEAVES = _leaves()


@pytest.mark.parametrize("leaf", sorted(ALIASED))
def test_canonical_spelling_is_declared_first_with_retained_alias(leaf):
    parameters = {parameter.name: parameter for parameter in LEAVES[leaf].params}
    for name, canonical, legacy in ALIASED[leaf]:
        declarations = list(getattr(parameters[name], "opts", []) or [])
        assert declarations[0] == canonical, (leaf, name, declarations)
        assert legacy in declarations, (leaf, name, declarations)


@pytest.mark.parametrize("leaf", sorted(LEAVES))
def test_option_panels_follow_the_family_order(leaf):
    ranks = []
    for parameter in LEAVES[leaf].params:
        if not (getattr(parameter, "opts", []) or []):
            continue
        panel = getattr(parameter, "rich_help_panel", None)
        if panel is None:
            continue
        ranks.append(FAMILY_RANK[panel])
    assert ranks == sorted(ranks), f"{leaf}: panel order is {ranks}"


@pytest.mark.parametrize("leaf", sorted(LEAVES))
def test_every_option_has_a_help_panel_except_doctor_and_update(leaf):
    options = [p for p in LEAVES[leaf].params if (getattr(p, "opts", []) or [])]
    if leaf in ("doctor", "update"):
        return
    missing = [p.name for p in options if getattr(p, "rich_help_panel", None) is None]
    assert not missing, f"{leaf}: options without a panel: {missing}"
