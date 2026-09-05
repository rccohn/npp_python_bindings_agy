import cv2
import numpy as np
import pytest
import npp

@pytest.fixture
def synthetic_bgr():
    np.random.seed(42)
    # Generate structured gradient + noise image to test interpolation and edge filtering
    y, x = np.mgrid[0:256, 0:256]
    b = np.clip(x, 0, 255).astype(np.uint8)
    g = np.clip(y, 0, 255).astype(np.uint8)
    r = np.clip((x + y) // 2, 0, 255).astype(np.uint8)
    return np.stack([b, g, r], axis=2)

@pytest.fixture
def synthetic_gray(synthetic_bgr):
    return cv2.cvtColor(synthetic_bgr, cv2.COLOR_BGR2GRAY)

def test_rgb_to_gray(synthetic_bgr):
    # Test BGR -> Gray
    d_bgr = npp.DeviceImage.from_numpy(synthetic_bgr)
    d_gray = npp.rgb_to_gray(d_bgr, is_bgr=True)
    npp_gray = d_gray.to_numpy()
    cv_gray = cv2.cvtColor(synthetic_bgr, cv2.COLOR_BGR2GRAY)

    # Max diff is <= 1 due to int vs float rounding in color conversion
    max_diff = np.max(np.abs(cv_gray.astype(int) - npp_gray.astype(int)))
    assert max_diff <= 1

    # Test RGB -> Gray
    rgb = cv2.cvtColor(synthetic_bgr, cv2.COLOR_BGR2RGB)
    d_rgb = npp.DeviceImage.from_numpy(rgb)
    d_gray_from_rgb = npp.rgb_to_gray(d_rgb, is_bgr=False)
    npp_gray_from_rgb = d_gray_from_rgb.to_numpy()
    cv_gray_from_rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    max_diff_rgb = np.max(np.abs(cv_gray_from_rgb.astype(int) - npp_gray_from_rgb.astype(int)))
    assert max_diff_rgb <= 1

def test_threshold(synthetic_gray):
    d_gray = npp.DeviceImage.from_numpy(synthetic_gray)
    
    # Binary threshold
    d_bin = npp.threshold(d_gray, thresh=128, maxval=255, thresh_type="binary")
    npp_bin = d_bin.to_numpy()
    _, cv_bin = cv2.threshold(synthetic_gray, 128, 255, cv2.THRESH_BINARY)
    np.testing.assert_array_equal(cv_bin, npp_bin)

    # Binary Inverse threshold
    d_bin_inv = npp.threshold(d_gray, thresh=128, maxval=255, thresh_type="binary_inv")
    npp_bin_inv = d_bin_inv.to_numpy()
    _, cv_bin_inv = cv2.threshold(synthetic_gray, 128, 255, cv2.THRESH_BINARY_INV)
    np.testing.assert_array_equal(cv_bin_inv, npp_bin_inv)

    # Trunc threshold
    d_trunc = npp.threshold(d_gray, thresh=128, thresh_type="trunc")
    npp_trunc = d_trunc.to_numpy()
    _, cv_trunc = cv2.threshold(synthetic_gray, 128, 255, cv2.THRESH_TRUNC)
    np.testing.assert_array_equal(cv_trunc, npp_trunc)

def test_sub(synthetic_gray):
    np.random.seed(123)
    b = np.random.randint(0, 100, synthetic_gray.shape, dtype=np.uint8)
    d_a = npp.DeviceImage.from_numpy(synthetic_gray)
    d_b = npp.DeviceImage.from_numpy(b)

    d_sub = npp.sub(d_a, d_b)
    npp_sub = d_sub.to_numpy()
    cv_sub = cv2.subtract(synthetic_gray, b)
    np.testing.assert_array_equal(cv_sub, npp_sub)

def test_absdiff(synthetic_gray):
    np.random.seed(456)
    b = np.random.randint(0, 256, synthetic_gray.shape, dtype=np.uint8)
    d_a = npp.DeviceImage.from_numpy(synthetic_gray)
    d_b = npp.DeviceImage.from_numpy(b)

    d_diff = npp.absdiff(d_a, d_b)
    npp_diff = d_diff.to_numpy()
    cv_diff = cv2.absdiff(synthetic_gray, b)
    np.testing.assert_array_equal(cv_diff, npp_diff)

def test_resize(synthetic_gray):
    d_gray = npp.DeviceImage.from_numpy(synthetic_gray)
    dst_size = (128, 128)

    # Nearest neighbor
    d_resized_nn = npp.resize(d_gray, dst_size, interpolation=npp.InterpolationMode.NEAREST)
    npp_resized_nn = d_resized_nn.to_numpy()
    cv_resized_nn = cv2.resize(synthetic_gray, dst_size, interpolation=cv2.INTER_NEAREST)
    assert npp_resized_nn.shape == (128, 128)
    # Correlation between OpenCV and NPP resized images is extremely high (> 0.99)
    corr_nn = np.corrcoef(cv_resized_nn.flatten(), npp_resized_nn.flatten())[0, 1]
    assert corr_nn > 0.99

    # Linear interpolation
    d_resized_lin = npp.resize(d_gray, dst_size, interpolation=npp.InterpolationMode.LINEAR)
    npp_resized_lin = d_resized_lin.to_numpy()
    cv_resized_lin = cv2.resize(synthetic_gray, dst_size, interpolation=cv2.INTER_LINEAR)
    corr_lin = np.corrcoef(cv_resized_lin.flatten(), npp_resized_lin.flatten())[0, 1]
    assert corr_lin > 0.99

def test_warp_affine(synthetic_gray):
    h, w = synthetic_gray.shape
    center = (w // 2, h // 2)
    angle = 30.0
    scale = 0.9
    M = cv2.getRotationMatrix2D(center, angle, scale)

    d_gray = npp.DeviceImage.from_numpy(synthetic_gray)
    d_warped = npp.warp_affine(d_gray, M, (w, h), interpolation=npp.InterpolationMode.LINEAR)
    npp_warped = d_warped.to_numpy()
    cv_warped = cv2.warpAffine(synthetic_gray, M, (w, h), flags=cv2.INTER_LINEAR)

    # Verify high correlation between OpenCV CPU and NPPI GPU warp
    corr = np.corrcoef(cv_warped.flatten(), npp_warped.flatten())[0, 1]
    assert corr > 0.95

def test_warp_perspective(synthetic_gray):
    h, w = synthetic_gray.shape
    src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst_pts = np.float32([[20, 30], [w - 40, 20], [w - 10, h - 30], [30, h - 10]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    d_gray = npp.DeviceImage.from_numpy(synthetic_gray)
    d_warped = npp.warp_perspective(d_gray, M, (w, h), interpolation=npp.InterpolationMode.LINEAR)
    npp_warped = d_warped.to_numpy()
    cv_warped = cv2.warpPerspective(synthetic_gray, M, (w, h), flags=cv2.INTER_LINEAR)

    corr = np.corrcoef(cv_warped.flatten(), npp_warped.flatten())[0, 1]
    assert corr > 0.95

def test_gaussian_blur(synthetic_gray):
    d_gray = npp.DeviceImage.from_numpy(synthetic_gray)
    d_blurred = npp.gaussian_blur(d_gray, ksize=3)
    npp_blurred = d_blurred.to_numpy()

    # NPP sigma for ksize 3 is 0.4 + 1 * 0.6 = 1.0
    cv_blurred = cv2.GaussianBlur(synthetic_gray, (3, 3), 1.0, borderType=cv2.BORDER_REPLICATE)
    corr = np.corrcoef(cv_blurred.flatten(), npp_blurred.flatten())[0, 1]
    assert corr > 0.99
    # MAE is very low
    mae = np.mean(np.abs(cv_blurred.astype(float) - npp_blurred.astype(float)))
    assert mae < 2.0
