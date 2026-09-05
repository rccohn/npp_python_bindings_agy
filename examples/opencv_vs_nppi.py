import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import npp

def create_sample_image(width=1920, height=1080):
    """Create a complex synthetic image with fine patterns, gradients, and shapes."""
    y, x = np.mgrid[0:height, 0:width]
    b = np.uint8(np.sin(x / 40.0) * 127 + 128)
    g = np.uint8(np.cos(y / 40.0) * 127 + 128)
    r = np.uint8((x + y) % 256)
    img = np.stack([b, g, r], axis=2)
    # Add shapes
    cv2.circle(img, (width // 2, height // 2), min(width, height) // 4, (255, 255, 0), -1)
    cv2.putText(img, "NVIDIA NPP + OpenCV", (width // 4, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 5)
    return img

def benchmark_op(name, cv_fn, npp_fn, n_warmup=5, n_runs=30):
    # Warmup
    for _ in range(n_warmup):
        cv_res = cv_fn()
    for _ in range(n_warmup):
        npp_res = npp_fn()
        npp.sync()

    # Benchmark OpenCV
    t0 = time.perf_counter()
    for _ in range(n_runs):
        cv_res = cv_fn()
    t1 = time.perf_counter()
    cv_ms = (t1 - t0) / n_runs * 1000.0

    # Benchmark NPP
    t0 = time.perf_counter()
    for _ in range(n_runs):
        npp_res = npp_fn()
    npp.sync()
    t1 = time.perf_counter()
    npp_ms = (t1 - t0) / n_runs * 1000.0

    speedup = cv_ms / max(npp_ms, 1e-6)
    return cv_res, npp_res, cv_ms, npp_ms, speedup

def main():
    print("=" * 70)
    print("NVIDIA NPPI vs OpenCV CPU Performance Benchmark (1080p Image)")
    print("=" * 70)

    h_bgr = create_sample_image(1920, 1080)
    h_gray = cv2.cvtColor(h_bgr, cv2.COLOR_BGR2GRAY)
    h_gray2 = np.roll(h_gray, shift=15, axis=0)

    # Upload base images to GPU
    d_bgr = npp.DeviceImage.from_numpy(h_bgr)
    d_gray = npp.DeviceImage.from_numpy(h_gray)
    d_gray2 = npp.DeviceImage.from_numpy(h_gray2)

    # Affine matrix (rotation + translation)
    center = (h_bgr.shape[1] // 2, h_bgr.shape[0] // 2)
    M_affine = cv2.getRotationMatrix2D(center, 25.0, 0.95)

    # Perspective matrix
    w, h = h_bgr.shape[1], h_bgr.shape[0]
    src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst_pts = np.float32([[100, 80], [w - 150, 120], [w - 80, h - 100], [120, h - 140]])
    M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)

    ops = [
        ("rgb_to_gray",
         lambda: cv2.cvtColor(h_bgr, cv2.COLOR_BGR2GRAY),
         lambda: npp.rgb_to_gray(d_bgr, is_bgr=True)),

        ("gaussian_blur",
         lambda: cv2.GaussianBlur(h_gray, (5, 5), 1.6, borderType=cv2.BORDER_REPLICATE),
         lambda: npp.gaussian_blur(d_gray, ksize=5)),

        ("threshold",
         lambda: cv2.threshold(h_gray, 128, 255, cv2.THRESH_BINARY)[1],
         lambda: npp.threshold(d_gray, thresh=128, maxval=255, thresh_type="binary")),

        ("resize",
         lambda: cv2.resize(h_gray, (960, 540), interpolation=cv2.INTER_LINEAR),
         lambda: npp.resize(d_gray, (960, 540), interpolation=npp.InterpolationMode.LINEAR)),

        ("warp_affine",
         lambda: cv2.warpAffine(h_gray, M_affine, (w, h), flags=cv2.INTER_LINEAR),
         lambda: npp.warp_affine(d_gray, M_affine, (w, h), interpolation=npp.InterpolationMode.LINEAR)),

        ("warp_perspective",
         lambda: cv2.warpPerspective(h_gray, M_persp, (w, h), flags=cv2.INTER_LINEAR),
         lambda: npp.warp_perspective(d_gray, M_persp, (w, h), interpolation=npp.InterpolationMode.LINEAR)),

        ("sub",
         lambda: cv2.subtract(h_gray, h_gray2),
         lambda: npp.sub(d_gray, d_gray2)),

        ("absdiff",
         lambda: cv2.absdiff(h_gray, h_gray2),
         lambda: npp.absdiff(d_gray, d_gray2)),
    ]

    print(f"{'Operation':<20} | {'OpenCV (ms)':<12} | {'NPPI (ms)':<10} | {'Speedup':<10} | {'Status'}")
    print("-" * 70)

    results_for_plot = []

    for name, cv_fn, npp_fn in ops:
        cv_res, npp_res_d, cv_ms, npp_ms, speedup = benchmark_op(name, cv_fn, npp_fn)
        npp_res = npp_res_d.to_numpy()

        corr = np.corrcoef(cv_res.flatten(), npp_res.flatten())[0, 1]
        status = f"Corr: {corr:.4f}"
        print(f"{name:<20} | {cv_ms:>10.2f} ms | {npp_ms:>8.3f} ms | {speedup:>8.1f}x | {status}")
        results_for_plot.append((name, cv_res, npp_res, cv_ms, npp_ms, speedup))

    print("=" * 70)

    # Plot visual comparisons and timing charts
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    fig.suptitle("OpenCV CPU (Prototype) vs NVIDIA NPPI GPU (Production)", fontsize=16)

    for i, (name, cv_res, npp_res, cv_ms, npp_ms, speedup) in enumerate(results_for_plot[:4]):
        # Row i, Col 0: OpenCV
        axes[i, 0].imshow(cv_res, cmap="gray")
        axes[i, 0].set_title(f"OpenCV {name} ({cv_ms:.2f}ms)")
        axes[i, 0].axis("off")

        # Row i, Col 1: NPPI
        axes[i, 1].imshow(npp_res, cmap="gray")
        axes[i, 1].set_title(f"NPPI {name} ({npp_ms:.2f}ms, {speedup:.1f}x)")
        axes[i, 1].axis("off")

    for i, (name, cv_res, npp_res, cv_ms, npp_ms, speedup) in enumerate(results_for_plot[4:]):
        # Row i, Col 2: OpenCV
        axes[i, 2].imshow(cv_res, cmap="gray")
        axes[i, 2].set_title(f"OpenCV {name} ({cv_ms:.2f}ms)")
        axes[i, 2].axis("off")

        # Row i, Col 3: NPPI
        axes[i, 3].imshow(npp_res, cmap="gray")
        axes[i, 3].set_title(f"NPPI {name} ({npp_ms:.2f}ms, {speedup:.1f}x)")
        axes[i, 3].axis("off")

    plt.tight_layout()
    plot_path = "examples/nppi_vs_opencv_comparison.png"
    plt.savefig(plot_path, dpi=120)
    print(f"Visual comparison plot saved to: {plot_path}")

if __name__ == "__main__":
    main()
