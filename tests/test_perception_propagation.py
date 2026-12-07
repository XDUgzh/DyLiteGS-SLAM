import numpy as np
import pytest

from dylitegs import perception


@pytest.mark.parametrize("batch_count", [0, 1, 7, 19])
def test_batch_mask_propagation_matches_existing_single_masks(batch_count):
    rng = np.random.default_rng(582)
    height, width = 23, 35
    masks = [rng.random((height, width)) > 0.75 for _ in range(batch_count)]
    if masks:
        masks[0][0:8, 0:9] = True
    backward = rng.uniform(-1.75, 2.25, (height, width, 2)).astype(np.float32)
    backward[0, 0] = [-0.5, 0.5]
    expected = [perception.propagate_mask(mask, None, backward) for mask in masks]
    actual = perception.propagate_masks(masks, None, backward)
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)
