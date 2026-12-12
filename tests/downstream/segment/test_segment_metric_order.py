"""CSV presentation groups attributes without changing their values."""
import csv

from otuformer.downstream.segment.evaluation import evaluate_product
import numpy as np
from tests.downstream.segment.support.segment_evaluation import _product, _fixture


def test_metric_attribute_groups_and_saved_group_distance(tmp_path):
    labels = np.zeros((8, 8), np.int32)
    labels[:, :4] = 1
    product = _product(tmp_path / "product", labels)
    truth = _fixture(tmp_path / "truth")
    out = tmp_path / "evaluation"
    evaluate_product(product, truth, out_dir=out)

    def rows(name):
        with (out / name).open() as stream:
            return list(csv.DictReader(stream))

    metrics = [row["metric"] for row in rows("metrics.csv")]
    assert metrics.index("truth_images") < metrics.index("foreground_miou")
    assert metrics.index("foreground_false_positive") < metrics.index("foreground_boundary_iou")
    assert metrics.index("boundary_iou_band_px") < metrics.index("count_kind")
    image = rows("per_image.csv")[0]
    columns = list(image)
    assert columns.index("eligible_pixels") < columns.index("foreground_miou")
    assert columns.index("false_positive") < columns.index("boundary_iou")
    assert columns.index("hd95_px") < columns.index("region_count")
    assert image["megaregion_count"] == "1"
    assert image["megaregion_distance_px"] == "5.0"
    columns = list(rows("per_class.csv")[0])
    assert columns.index("false_positive") < columns.index("boundary_precision")
    coco = [row["metric"] for row in rows("coco_metrics.csv")]
    assert coco.index("AP_large_segm") < coco.index("AR1_segm")
    assert coco[-1] == "maxDets"


def test_evaluation_uses_each_saved_prediction_distance(tmp_path):
    from otuformer.downstream.segment.artifacts import PredictionWriter, open_predictions
    from otuformer.downstream.segment.records import ImagePrediction
    from tests.downstream.segment.support.segment_evaluation import SCHEMA
    from otuformer.downstream.segment.regions import extract_regions

    labels = np.zeros((8, 8), np.int32)
    labels[1, 1] = labels[1, 5] = 1
    support = np.ones_like(labels, bool)
    writer = PredictionWriter(tmp_path / "product", task="semantic", schema=SCHEMA, provenance={"connectivity": 8})
    writer.add(ImagePrediction("a.png", labels, support, extract_regions(labels, support)), megaregion_distance_px=3)
    writer.finalize(status="complete")
    result = evaluate_product(open_predictions(tmp_path / "product"), _fixture(tmp_path / "truth"), out_dir=tmp_path / "eval")
    assert result["per_image"][0]["megaregion_count"] == 2
    assert result["per_image"][0]["megaregion_distance_px"] == 3
    assert result["per_image"][0]["region_count"] == 2
