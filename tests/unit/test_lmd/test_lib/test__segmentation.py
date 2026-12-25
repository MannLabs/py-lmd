import numpy as np
import pytest

from lmd.lib import SegmentationLoader
from lmd.lib import _segmentation as segmentation_module

# Centers of five non-touching cells, in label order (label 1 to 5)
CENTERS = np.array([[20, 20], [20, 80], [50, 50], [80, 20], [80, 80]])


@pytest.fixture
def mask() -> np.ndarray:
    mask = np.zeros((100, 100), dtype=np.uint32)
    for label, (y, x) in enumerate(CENTERS, start=1):
        mask[y - 7 : y + 8, x - 7 : x + 8] = label
    return mask


@pytest.mark.parametrize(
    ("method", "solver"),
    [("hilbert", "tsp_hilbert_solve"), ("greedy", "tsp_greedy_solve")],
)
def test_segmentation_loader__exports_shapes_in_optimized_order(
    mask: np.ndarray, monkeypatch: pytest.MonkeyPatch, method: str, solver: str
) -> None:
    """Shapes are exported in the order returned by the path optimizer."""
    # Not its own inverse, so an inverted permutation is detected
    order = [2, 0, 3, 4, 1]
    monkeypatch.setattr(segmentation_module, solver, lambda *args, **kwargs: order)

    loader = SegmentationLoader(config={"path_optimization": method, "join_intersecting": False, "threads": 1})
    collection = loader(
        mask,
        cell_sets=[{"classes": np.arange(1, 6), "well": "A1"}],
        calibration_points=np.array([[0, 0], [0, 100], [100, 100]]),
    )

    exported = np.array([(s.points.min(axis=0) + s.points.max(axis=0)) / 2 for s in collection.shapes])
    np.testing.assert_allclose(exported, CENTERS[order], atol=2)
