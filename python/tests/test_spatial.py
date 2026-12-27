import numpy as np
import pytest


def test_relative_depth_constant_is_finite_and_not_metric():
    from python.spatial import normalize_depth
    result = normalize_depth(np.ones((3, 4), np.float32), (8, 6))
    assert result.shape == (6, 8)
    assert np.isfinite(result).all()
    assert result.max() == 0


def test_depth_normalization_orders_near_and_far():
    from python.spatial import normalize_depth
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    result = normalize_depth(values, (4, 3))
    assert result[0, 0] == 0
    assert result[-1, -1] == 255


def test_spatial_commands_are_validated():
    from python.control_panel import _normalize_control_command
    assert _normalize_control_command({'depth_view': 'cloud', 'pose_enabled': True}) == {'depth_view': 'cloud', 'pose_enabled': True}
    with pytest.raises(ValueError):
        _normalize_control_command({'depth_view': 'meters'})
    with pytest.raises(ValueError):
        _normalize_control_command({'pose_enabled': 'true'})


def test_note_follows_only_fresh_selected_object():
    from python.spatial import Anchor
    anchor = Anchor()
    box = {'id': 'obj-1', 'source': 'omni', 'selected': True, 'bbox': [5, 10, 20, 30]}
    assert anchor.pin('hello', [box])
    assert anchor.update([dict(box, bbox=[15, 20, 20, 30])])['bbox'][0] == 15
    assert anchor.update([]) is None
    assert anchor.update([dict(box, bbox=[25, 20, 20, 30])])['bbox'][0] == 25
