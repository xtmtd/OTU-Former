"""CLI and programmatic entry points agree on current segmentation defaults."""
import inspect

from typer.main import get_command

from otuformer.cli.downstream_segment import app
from otuformer.downstream.segment.head import _validate_settings
from otuformer.downstream.segment.prediction import predict_semantic


def test_training_default_is_decoder_and_linear_remains_explicit():
    command = get_command(app).commands["semantic"].commands["train"]
    options = {p.name: p for p in command.params}
    assert options["arch"].default == "decoder"
    settings = {"max_epochs": 1, "learning_rate": 0.001}
    assert _validate_settings(settings)["arch"] == "decoder"
    assert _validate_settings(settings)["upsample"] == 4
    assert _validate_settings({**settings, "arch": "linear"})["upsample"] == 1


def test_prediction_defaults_and_explicit_optouts(tmp_path, monkeypatch):
    from otuformer.downstream.segment import runtime

    command = get_command(app).commands["semantic"].commands["predict"]
    options = {p.name: p for p in command.params}
    assert options["refine_boundaries"].default == "guided"
    assert options["min_region_score"].default == 0.5
    signature = inspect.signature(predict_semantic)
    assert signature.parameters["refine"].default == "guided"
    assert signature.parameters["min_region_score"].default == 0.5
    requests = []

    def stop(operation, request, *args, **kwargs):
        requests.append(request)
        raise ValueError("capture-defaults")

    monkeypatch.setattr(runtime, "validate_request", stop)
    for overrides in ({}, {"refine_boundaries": "none", "min_region_score": 0.0}):
        import pytest
        with pytest.raises(ValueError, match="capture-defaults"):
            runtime.run_predict({"out_dir": tmp_path, **overrides})
    assert requests[0]["refine_boundaries"] == "guided"
    assert requests[0]["min_region_score"] == 0.5
    assert requests[1]["refine_boundaries"] == "none"
    assert requests[1]["min_region_score"] == 0.0


def test_runtime_default_decoder_and_guided_cache_rgb_preflight(tmp_path):
    import json
    import pytest
    import torch
    from otuformer.downstream.segment.runtime import run_train, run_predict
    from tests.downstream.segment.support.segment_runtime import _train_request
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, train, val = _cache_and_truth(tmp_path)
    run_train(_train_request(tmp_path, cache, coco, train, val))
    head = tmp_path / "fit/head.pth"
    payload = torch.load(head, map_location="cpu", weights_only=False)
    assert payload["arch"] == "decoder" and payload["upsample"] == 4
    output = tmp_path / "pred"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep")
    request = {"out_dir": output, "overwrite": True, "head": head, "spatial_input": cache, "cpus": 1}
    with pytest.raises(ValueError, match="--refine-boundaries none"):
        run_predict(request)
    assert marker.read_text() == "keep"
    outcome = run_predict({**request, "input_images_dir": tmp_path / "images"})
    assert outcome.status == "complete"
    manifest = json.loads((output / "prediction_manifest.json").read_text())
    assert manifest["provenance"]["refinement"]["mode"] == "guided"
    assert manifest["provenance"]["region_filter"]["min_region_score"] == 0.5
