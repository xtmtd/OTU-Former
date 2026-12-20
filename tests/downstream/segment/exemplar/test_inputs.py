"""Exemplar request, manifest and binding validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from otuformer.downstream.segment.exemplar.inputs import (
    MANIFEST_SCHEMA_VERSION,
    ExemplarInputError,
    build_exemplar_binding,
    iter_reference_prompts,
    resolve_exemplar_request,
)
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    write_calibration_fixture,
    write_mask,
    write_target_images,
)
from tests.downstream.segment.support.fixtures import write_image, write_json


def _base(tmp_path: Path, **overrides):
    values = {}
    if "input_images_dir" not in overrides:
        images = tmp_path / "images"
        values["input_images_dir"] = images
    elif overrides["input_images_dir"] is None:
        images = tmp_path / "images"
    else:
        images = Path(overrides["input_images_dir"])
    if "input_data" not in overrides and overrides.get("input_images_dir", images) is not None:
        targets, _paths = write_target_images(images)
        values["input_data"] = targets
    if "checkpoint" not in overrides:
        checkpoint = tmp_path / "ssl.pth"
        checkpoint.write_bytes(b"checkpoint")
        values["checkpoint"] = checkpoint
    if "reference_manifest" not in overrides:
        manifest, _payload = build_reference_manifest(tmp_path / "manifest")
        values["reference_manifest"] = manifest
    values.update(
        {
            "out_dir": tmp_path / "out",
            "support_type": "mask",
        }
    )
    values.update(overrides)
    return values


def _resolve(values, explicit=frozenset()):
    return resolve_exemplar_request(values, explicit)


def test_shared_regions_defaults_and_fixed_feature_recipe(tmp_path):
    request = _resolve(_base(tmp_path))
    assert request.offline is False
    assert request.checkpoint is not None and request.spatial_input is None
    assert request.feature_branch == "teacher"
    assert request.feature_norm == "backbone"
    assert request.feature_fusion == "single-stage"
    assert request.feature_aggregation == "per-layer"
    assert request.extract_size == "auto"
    assert request.support_type == "mask"
    assert request.reference_mode == "multi-shot"
    assert request.fusion_mode == "prototype"
    assert request.feature_view == "raw"
    assert request.batch_size == 32 and request.num_workers == 4 and request.cpus == 8
    assert request.connectivity == 8
    assert request.coco_representation == "both" and request.coco_mask_format == "rle"
    assert request.condition is not None
    assert request.condition.to_json() == {
        "support_type": "mask",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    assert request.manifest is not None
    assert request.manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert [reference.image_key for reference in request.manifest.references] == ["ref-a", "ref-b"]
    assert request.manifest.dataset_id == "Lucaninae-v2"
    assert request.manifest.concept == "Head"

    # Multiple sources default to concat and accept mean; per-layer rejects.
    concat = _resolve(
        _base(
            tmp_path,
            feature_layer_preset="last4",
            input_data=None,
        )
    )
    assert concat.feature_aggregation == "concat"
    mean = _resolve(
        _base(tmp_path, feature_layer_preset="last4", feature_aggregation="mean", input_data=None)
    )
    assert mean.feature_aggregation == "mean"
    with pytest.raises(ExemplarInputError, match="does not match"):
        _resolve(
            _base(tmp_path, feature_layer_preset="last4", feature_aggregation="per-layer", input_data=None)
        )
    with pytest.raises(ExemplarInputError, match="weighted-sum"):
        _resolve(
            _base(tmp_path, feature_layer_preset="last4", feature_aggregation="weighted-sum", input_data=None)
        )
    for fusion in ("same-grid", "multi-scale"):
        with pytest.raises(ExemplarInputError, match="single-stage"):
            _resolve(_base(tmp_path, feature_fusion=fusion))
    with pytest.raises(ExemplarInputError, match="mutually exclusive"):
        _resolve(_base(tmp_path, feature_layers="blocks.11", feature_layer_preset="last"))
    with pytest.raises(ExemplarInputError, match="unknown exemplar option"):
        _resolve(_base(tmp_path, region_resolution="model-view"))
    # Unknown extra values are rejected even when prediction-free.
    with pytest.raises(ExemplarInputError, match="exactly one"):
        _resolve(_base(tmp_path, checkpoint=None))
    spatial = tmp_path / "spatial"
    spatial.mkdir()
    with pytest.raises(ExemplarInputError, match="exactly one"):
        _resolve(_base(tmp_path, spatial_input=spatial))


def test_manifest_validation_and_path_safety(tmp_path):
    manifest_path, payload = build_reference_manifest(tmp_path / "manifest")
    base = _base(tmp_path, reference_manifest=manifest_path)
    # Valid baseline resolves.
    _resolve(base)

    def _rewrite(transform):
        data = json.loads(json.dumps(payload))
        transform(data)
        write_json(manifest_path, data)
        with pytest.raises(ExemplarInputError) as raised:
            _resolve(base)
        return raised.value

    error = _rewrite(lambda data: data.update(schema_version="v2"))
    assert error.code == "unsupported_manifest_version"
    error = _rewrite(lambda data: data.pop("concept"))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data.update(extra=1))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][0].update(unknown=1))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][1].update(image_key="ref-a"))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][1].update(annotation_id=1))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][0].update(image="../outside.png"))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][0].update(image="/etc/passwd"))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][0].update(width=17))
    assert error.code == "image_dimensions_mismatch"
    error = _rewrite(lambda data: data.update(species_condition="heldout"))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data["references"][0].update(box_xyxy=[0, 0, float("nan"), 1]))
    assert error.code == "invalid_manifest"
    error = _rewrite(lambda data: data.update(calibration_conditions=[]))
    assert error.code == "invalid_manifest"
    error = _rewrite(
        lambda data: data.update(
            calibration_conditions=[
                {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"},
                {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"},
            ]
        )
    )
    assert error.code == "invalid_manifest"
    error = _rewrite(
        lambda data: data.update(
            calibration_conditions=[
                {"support_type": "bad", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
            ]
        )
    )
    assert error.code == "invalid_manifest"
    # held-out-species with declared species is valid; missing species is not.
    data = json.loads(json.dumps(payload))
    data["species_condition"] = "held-out-species"
    write_json(manifest_path, data)
    _resolve(base)
    for entry in data["references"]:
        entry.pop("species", None)
    write_json(manifest_path, data)
    with pytest.raises(ExemplarInputError, match="species"):
        _resolve(base)

    # Symlink component inside the manifest directory is rejected.
    link_manifest, _ = build_reference_manifest(tmp_path / "manifest-link")
    target = tmp_path / "manifest-link" / "images" / "ref-a.png"
    outside = tmp_path / "outside.png"
    write_image(outside)
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ExemplarInputError, match="symlink"):
        _resolve(_base(tmp_path, reference_manifest=link_manifest))


def test_condition_availability_and_one_shot_iteration(tmp_path):
    manifest_path, payload = build_reference_manifest(
        tmp_path / "manifest",
        conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"},
            {"support_type": "mask", "reference_mode": "one-shot", "fusion_mode": "score"},
        ],
    )
    request = _resolve(_base(tmp_path, reference_manifest=manifest_path))
    prompts = iter_reference_prompts(request)
    assert prompts == ((request.manifest.references[0], request.manifest.references[1]),)
    one_shot = _resolve(
        _base(
            tmp_path,
            reference_manifest=manifest_path,
            reference_mode="one-shot",
            fusion_mode="score",
        )
    )
    prompts = iter_reference_prompts(one_shot)
    assert [[reference.image_key for reference in prompt] for prompt in prompts] == [["ref-a"], ["ref-b"]]
    assert [reference.annotation_key() for reference in one_shot.manifest.references] == ["1", "2"]
    assert one_shot.condition.reference_mode == "one-shot"
    with pytest.raises(ExemplarInputError, match="not declared"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                reference_mode="one-shot",
                fusion_mode="prototype",
            )
        )
    # A reference lacking the requested support is an input error.
    missing_support_manifest, _ = build_reference_manifest(
        tmp_path / "manifest-mask-only",
        keys=("ref-a",),
        supports=("mask",),
        conditions=[{"support_type": "box", "reference_mode": "multi-shot", "fusion_mode": "prototype"}],
    )
    with pytest.raises(ExemplarInputError, match="lacks the requested"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=missing_support_manifest,
                support_type="box",
            )
        )


def test_basis_option_combinations_and_path_safety(tmp_path):
    manifest_path, _ = build_reference_manifest(
        tmp_path / "manifest", keys=("ref-a",), conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ]
    )
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    images = tmp_path / "images"
    targets, _ = write_target_images(images)
    spatial = tmp_path / "spatial"
    spatial.mkdir()
    basis = tmp_path / "basis.npz"
    basis.write_bytes(b"basis")

    with pytest.raises(ExemplarInputError, match="debiased"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                checkpoint=checkpoint,
                input_images_dir=images,
                input_data=targets,
                basis_artifact=basis,
            )
        )
    with pytest.raises(ExemplarInputError, match="spatial-input debiased"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                checkpoint=checkpoint,
                input_images_dir=images,
                input_data=targets,
                feature_view="debiased",
                basis_artifact=basis,
            )
        )
    with pytest.raises(ExemplarInputError, match="checkpoint debiased"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                spatial_input=spatial,
                checkpoint=None,
                input_images_dir=None,
                input_data=None,
                feature_view="debiased",
                basis_artifact=basis,
                save_basis=tmp_path / "out-basis.npz",
            )
        )
    with pytest.raises(ExemplarInputError, match="requires an explicitly compatible"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                spatial_input=spatial,
                checkpoint=None,
                input_images_dir=None,
                input_data=None,
                feature_view="debiased",
            )
        )
    save_path = tmp_path / "saved.npz"
    ok = _resolve(
        _base(
            tmp_path,
            reference_manifest=manifest_path,
            feature_view="debiased",
            save_basis=save_path,
        )
    )
    assert ok.save_basis == save_path
    assert ok.feature_view == "debiased"
    with pytest.raises(ExemplarInputError, match="collides"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                feature_view="debiased",
                save_basis=checkpoint,
            )
        )
    out_dir = tmp_path / "basis-output"
    out_dir.mkdir()
    with pytest.raises(ExemplarInputError, match="outside the output product"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                feature_view="debiased",
                out_dir=out_dir,
                save_basis=out_dir / "basis.npz",
            )
        )
    with pytest.raises(ExemplarInputError, match="parent"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                feature_view="debiased",
                save_basis=tmp_path / "missing" / "basis.npz",
            )
        )
    with pytest.raises(ExemplarInputError, match="\\.\\."):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                feature_view="debiased",
                save_basis=tmp_path / "sub" / ".." / "basis.npz",
            )
        )
    link = tmp_path / "link-basis.npz"
    link.symlink_to(basis)
    values = _base(
        tmp_path,
        reference_manifest=manifest_path,
        spatial_input=spatial,
        checkpoint=None,
        input_images_dir=None,
        input_data=None,
        feature_view="debiased",
        basis_artifact=link,
    )
    with pytest.raises(ExemplarInputError, match="symlink"):
        _resolve(values)
    link_dir = tmp_path / "basis-link-dir"
    link_dir.symlink_to(tmp_path)
    with pytest.raises(ExemplarInputError, match="symlink"):
        _resolve(
            _base(
                tmp_path,
                reference_manifest=manifest_path,
                spatial_input=spatial,
                checkpoint=None,
                input_images_dir=None,
                input_data=None,
                feature_view="debiased",
                basis_artifact=link_dir / "basis.npz",
            )
        )


def test_calibration_truth_validation_overlap_and_species(tmp_path):
    manifest_path, _ = build_reference_manifest(
        tmp_path / "manifest",
        species=("spA", "spA"),
        conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
    )
    images = tmp_path / "images"
    targets, _ = write_target_images(images, species={"t1.png": "spA", "t2.png": "spA"})
    selection, coco = write_calibration_fixture(
        images,
        concept="Head",
        species={"cal1.png": "spA", "cal2.png": "spA"},
    )
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"x")
    base = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_manifest": manifest_path,
        "support_type": "mask",
        "feature_view": "debiased",
    }
    request = _resolve({**base, "calibration_data": selection, "calibration_coco_instances": coco})
    assert request.calibration_selection is not None
    assert [row.image_key for row in request.calibration_selection.rows] == ["cal1.png", "cal2.png"]
    assert request.validation_selection is not None
    assert request.validation_selection.image_ids == ("cal1.png", "cal2.png")
    assert request.validation_selection.truth_ids == ("1", "2")
    assert all(request.validation_selection.eligible)
    assert request.calibration_data_sha256 and request.calibration_coco_sha256

    # Partial pair and raw-only rejection.
    with pytest.raises(ExemplarInputError, match="paired"):
        _resolve({**base, "calibration_data": selection})
    raw_base = {**base, "feature_view": "raw"}
    with pytest.raises(ExemplarInputError, match="debiased"):
        _resolve({**raw_base, "calibration_data": selection, "calibration_coco_instances": coco})

    # Incompatible category is rejected; nonpositive truth is rejected.
    _bad_sel, bad_coco = write_calibration_fixture(
        images,
        concept="Head",
        keys=("bad1.png",),
        category_name="Elytron",
        prefix="bad",
    )
    with pytest.raises(ExemplarInputError, match="invalid_calibration_truth|category"):
        _resolve(
            {
                **base,
                "input_data": targets,
                "calibration_data": _write_cal_only(tmp_path, images, "bad1.png"),
                "calibration_coco_instances": bad_coco,
            }
        )
    neg_sel, neg_coco = write_calibration_fixture(
        images,
        concept="Head",
        keys=("neg1.png",),
        positive={"neg1.png": False},
        prefix="neg",
    )
    with pytest.raises(ExemplarInputError, match="calibration_not_positive|invalid_calibration|no annotations"):
        _resolve(
            {
                **base,
                "calibration_data": neg_sel,
                "calibration_coco_instances": neg_coco,
            }
        )
    # Overlap with reference image key.
    overlap_manifest, _ = build_reference_manifest(
        tmp_path / "manifest-overlap",
        keys=("cal1.png", "ref-b"),
        species=("spA", "spA"),
        conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
    )
    with pytest.raises(ExemplarInputError, match="overlap reference images"):
        _resolve(
            {
                **base,
                "reference_manifest": overlap_manifest,
                "calibration_data": selection,
                "calibration_coco_instances": coco,
            }
        )
    # Overlap with target selection.
    with pytest.raises(ExemplarInputError, match="overlap targets"):
        _resolve(
            {
                **base,
                "input_data": _target_csv_from(tmp_path, ["cal1.png"]),
                "calibration_data": selection,
                "calibration_coco_instances": coco,
            }
        )
    # Held-out species checks.
    held_manifest, _ = build_reference_manifest(
        tmp_path / "manifest-held",
        species=("spA", "spA"),
        species_condition="held-out-species",
        conditions=[
            {"support_type": "mask", "reference_mode": "multi-shot", "fusion_mode": "prototype"}
        ],
    )
    held_targets, _ = write_target_images(
        images, keys=("held1.png",), species={"held1.png": "spB"}, selection_name="held.csv"
    )
    held_sel, held_coco = write_calibration_fixture(
        images,
        keys=("calhold.png",),
        species={"calhold.png": "spB"},
        prefix="heldcal",
    )
    with pytest.raises(ExemplarInputError, match="include held-out species"):
        _resolve(
            {
                **base,
                "reference_manifest": held_manifest,
                "input_data": held_targets,
                "calibration_data": held_sel,
                "calibration_coco_instances": held_coco,
            }
        )
    same_targets, _ = write_target_images(
        images, keys=("same1.png",), species={"same1.png": "spA"}, selection_name="same.csv"
    )
    with pytest.raises(ExemplarInputError, match="share a species with references"):
        _resolve(
            {
                **base,
                "reference_manifest": held_manifest,
                "input_data": same_targets,
            }
        )


def _write_cal_only(tmp_path, images_root, key):
    from tests.downstream.segment.support.fixtures import write_csv

    return write_csv(
        tmp_path / "cal-only.csv",
        ["image", "annotation_status"],
        [[key, "complete"]],
    )


def _target_csv_from(tmp_path, keys):
    from tests.downstream.segment.support.fixtures import write_csv

    return write_csv(tmp_path / "targets-custom.csv", ["image"], [[key] for key in keys])


def test_reference_target_overlap_and_all_source_default(tmp_path):
    manifest_path, payload = build_reference_manifest(
        tmp_path / "manifest", keys=("ref-a.png", "ref-b.png")
    )
    images = tmp_path / "images"
    targets, _ = write_target_images(images)
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"x")
    # Explicit targets not including references pass.
    _resolve(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
        }
    )
    # Explicit target selection including a reference key is rejected.
    ref_targets = _target_csv_from(tmp_path, ["ref-a.png", "t1.png"])
    with pytest.raises(ExemplarInputError, match="reference image"):
        _resolve(
            {
                "out_dir": tmp_path / "out",
                "checkpoint": checkpoint,
                "input_images_dir": images,
                "input_data": ref_targets,
                "reference_manifest": manifest_path,
                "support_type": "mask",
            }
        )
    # Omitted input-data uses the all-source default before overlap checks:
    # put a file named like the reference image key under the image root.
    write_image(images / "ref-a.png", size=(16, 16))
    with pytest.raises(ExemplarInputError, match="reference image"):
        _resolve(
            {
                "out_dir": tmp_path / "out",
                "checkpoint": checkpoint,
                "input_images_dir": images,
                "reference_manifest": manifest_path,
                "support_type": "mask",
            }
        )
    # Explicit selection excludes it again.
    _resolve(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
        }
    )


def test_counts_declaration_and_truth_pairs(tmp_path):
    manifest_path, _ = build_reference_manifest(tmp_path / "manifest")
    images = tmp_path / "images"
    targets, _ = write_target_images(images)
    selection, coco = write_calibration_fixture(images, keys=("truth1.png",))
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"x")
    base = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_manifest": manifest_path,
        "support_type": "mask",
    }
    with pytest.raises(ExemplarInputError, match="paired truth data"):
        _resolve({**base, "counts_reference": "count_col"})
    with pytest.raises(ExemplarInputError, match="candidate-components"):
        _resolve(
            {
                **base,
                "counts_reference": "count_col",
                "counts_reference_semantics": "instances",
            }
        )
    with pytest.raises(ExemplarInputError, match="requires --counts-reference"):
        _resolve(
            {
                **base,
                "export_components": True,
                "counts_reference_semantics": "candidate-components",
            }
        )
    ok = _resolve(
        {
            **base,
            "truth_data": selection,
            "coco_instances": coco,
            "counts_reference": "count_col",
            "connectivity": 4,
        }
    )
    assert ok.export_components is True and ok.counts_reference == "count_col"
    assert ok.counts_reference_semantics == "candidate-components"
    assert ok.connectivity == 4
    with pytest.raises(ExemplarInputError, match="paired"):
        _resolve({**base, "truth_data": selection})
    with pytest.raises(ExemplarInputError, match="paired"):
        _resolve({**base, "coco_instances": coco})
    with pytest.raises(ExemplarInputError, match="evaluation options require"):
        _resolve({**base, "categories": ["Head"]})
    with pytest.raises(ExemplarInputError, match="connectivity"):
        _resolve({**base, "connectivity": 6})


def test_offline_request_rejects_inference_options(tmp_path):
    manifest_path, _ = build_reference_manifest(tmp_path / "manifest")
    images = tmp_path / "images"
    targets, _ = write_target_images(images)
    truth, coco = write_calibration_fixture(images, keys=("truth1.png",))
    product = tmp_path / "product"
    product.mkdir()
    base = {
        "out_dir": tmp_path / "out",
        "predictions": product,
        "truth_data": truth,
        "coco_instances": coco,
        "categories": ["Head"],
        "boundary_tolerance_px": 3,
        "connectivity": 4,
    }
    request = _resolve(base)
    assert request.offline is True and request.predictions == product
    assert request.truth_data == truth and request.coco_instances == coco
    assert request.categories == ("Head",)
    assert request.boundary_tolerance_px == 3 and request.connectivity == 4
    assert request.manifest is None and request.reference_manifest is None
    assert request.truth_data_sha256 and request.coco_instances_sha256
    for overrides in (
        {"resume": True},
        {"checkpoint": tmp_path / "ssl.pth"},
        {"reference_manifest": manifest_path},
        {"support_type": "mask"},
        {"feature_layers": "blocks.11"},
        {"export_components": True},
        {"save_basis": tmp_path / "basis.npz"},
        {"coco_representation": "merged"},
        {"device": "cpu"},
        {"batch_size": 8},
        {"cpus": 2},
        {"output_bbox_format": "xyxy"},
    ):
        with pytest.raises(ExemplarInputError, match="inactive"):
            _resolve({**base, **overrides})
    with pytest.raises(ExemplarInputError, match="needs --truth-data"):
        _resolve({"out_dir": tmp_path / "out", "predictions": product, "truth_data": truth})


def test_build_exemplar_binding_is_pure_canonical_and_role_complete(tmp_path):
    images = tmp_path / "images"
    targets, _ = write_target_images(images, keys=("t1.png", "t2.png"))
    selection, coco = write_calibration_fixture(images, keys=("cal1.png",))
    manifest_path, _ = build_reference_manifest(
        tmp_path / "manifest",
        keys=("ref-a", "ref-b"),
        species=("spA", "spA"),
    )
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    request = _resolve(
        {
            "out_dir": tmp_path / "out",
            "checkpoint": checkpoint,
            "input_images_dir": images,
            "input_data": targets,
            "reference_manifest": manifest_path,
            "support_type": "mask",
            "feature_view": "debiased",
            "calibration_data": selection,
            "calibration_coco_instances": coco,
            "export_components": True,
            "coco_representation": "components",
        }
    )
    binding = build_exemplar_binding(
        request,
        ("t2.png", "t1.png"),
        implementation_identity={"agent": "test", "revision": 1},
    )
    assert binding["operation"] == "exemplar"
    assert binding["requested_keys"] == ["t2.png", "t1.png"]
    assert binding["ids"] == ["cal1.png", "ref-a", "ref-b", "t1.png", "t2.png"]
    assert binding["source_roles"] == {
        "targets": ["t2.png", "t1.png"],
        "references": ["ref-a", "ref-b"],
        "calibration": ["cal1.png"],
    }
    assert binding["implementation_identity"] == {"agent": "test", "revision": 1}
    options = binding["options"]
    assert options["reference_condition"] == {
        "support_type": "mask",
        "reference_mode": "multi-shot",
        "fusion_mode": "prototype",
    }
    assert options["feature"]["view"] == "debiased"
    assert options["output"]["export_components"] is True
    assert options["output"]["coco_representation"] == "components"
    assert options["identities"]["checkpoint_sha256"] == request.checkpoint_sha256
    assert options["identities"]["manifest_identity"] == request.manifest.identity_digest
    assert options["identities"]["calibration_selection_digest"] == request.calibration_selection.identity["digest"]
    for excluded in ("out_dir", "device", "batch_size", "num_workers", "cpus", "overwrite", "resume"):
        assert excluded not in options
    # Canonical and deterministic; no filesystem output created.
    again = build_exemplar_binding(
        request,
        ("t2.png", "t1.png"),
        implementation_identity={"agent": "test", "revision": 1},
    )
    assert again == binding
    assert json.loads(json.dumps(binding)) == binding
    assert not (tmp_path / "out").exists()
    with pytest.raises(ExemplarInputError, match="repeats"):
        build_exemplar_binding(request, ("t1.png", "t1.png"), implementation_identity={})
    with pytest.raises(ExemplarInputError, match="overlap roles"):
        build_exemplar_binding(request, ("ref-a",), implementation_identity={})
