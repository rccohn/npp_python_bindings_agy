import numpy as np
import pytest
import npp

def test_device_image_allocation():
    img = npp.DeviceImage(640, 480, 1)
    assert img.width == 640
    assert img.height == 480
    assert img.channels == 1
    assert img.pitch >= 640
    assert img.data_ptr != 0
    assert img.is_owner is True
    assert img.shape == (480, 640)
    assert img.dtype == np.uint8

def test_device_image_3channel_allocation():
    img = npp.DeviceImage(640, 480, 3)
    assert img.width == 640
    assert img.height == 480
    assert img.channels == 3
    assert img.pitch >= 640 * 3
    assert img.data_ptr != 0
    assert img.shape == (480, 640, 3)

def test_roundtrip_1channel():
    orig = np.random.randint(0, 256, (240, 320), dtype=np.uint8)
    d_img = npp.DeviceImage.from_numpy(orig)
    downloaded = d_img.to_numpy()
    np.testing.assert_array_equal(orig, downloaded)

def test_roundtrip_3channel():
    orig = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
    d_img = npp.DeviceImage.from_numpy(orig)
    downloaded = d_img.to_numpy()
    np.testing.assert_array_equal(orig, downloaded)

def test_non_contiguous_numpy():
    orig = np.random.randint(0, 256, (200, 200), dtype=np.uint8)
    non_contig = orig[::2, ::2]  # strided view
    assert not non_contig.flags["C_CONTIGUOUS"]
    d_img = npp.DeviceImage.from_numpy(non_contig)
    downloaded = d_img.to_numpy()
    np.testing.assert_array_equal(non_contig, downloaded)

def test_clone():
    orig = np.full((100, 100), 42, dtype=np.uint8)
    d_img = npp.DeviceImage.from_numpy(orig)
    cloned = d_img.clone()
    assert cloned.data_ptr != d_img.data_ptr
    np.testing.assert_array_equal(cloned.to_numpy(), orig)

def test_cuda_array_interface():
    orig = np.random.randint(0, 256, (120, 160), dtype=np.uint8)
    d_img = npp.DeviceImage.from_numpy(orig)
    cai = d_img.__cuda_array_interface__
    assert cai["shape"] == (120, 160)
    assert cai["typestr"] == "|u1"
    assert cai["data"][0] == d_img.data_ptr
    assert cai["data"][1] is False
    assert cai["version"] == 3
    assert cai["strides"] == (d_img.pitch, 1)

def test_invalid_shapes_and_types():
    with pytest.raises(ValueError):
        npp.DeviceImage.from_numpy(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        npp.DeviceImage.from_numpy(np.zeros((10, 10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        npp.DeviceImage.from_numpy(np.zeros((10, 10, 4), dtype=np.uint8))
