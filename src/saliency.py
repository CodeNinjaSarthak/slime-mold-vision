import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter


def spectral_residual_saliency(img):
    """Compute saliency map via spectral residual method (Hou & Zhang, 2007).

    Args:
        img: np.ndarray of shape (H, W, 3) or (H, W), values in [0, 1]
    Returns:
        saliency map of shape (H, W), values in [0, 1]
    """
    if img.ndim == 3:
        gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    else:
        gray = img

    f = np.fft.fft2(gray)
    log_amp = np.log(np.abs(f) + 1e-8)
    phase = np.angle(f)

    avg_log_amp = gaussian_filter(log_amp, sigma=1.0)
    residual = log_amp - avg_log_amp

    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = gaussian_filter(sal, sigma=1.5)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal


def find_top_k_peaks(saliency, k=5, min_distance=4, border_suppress=3):
    """Find k local maxima, ignoring border regions.

    Args:
        saliency: (H, W) float array in [0, 1]
        k: number of peaks to return
        min_distance: minimum pixel distance between peaks
        border_suppress: pixels to zero at each border (suppresses FFT artifacts)
    Returns:
        (k, 2) int array of (row, col) coordinates
    """
    s = saliency.copy()
    if border_suppress > 0:
        s[:border_suppress, :] = 0
        s[-border_suppress:, :] = 0
        s[:, :border_suppress] = 0
        s[:, -border_suppress:] = 0

    local_max = maximum_filter(s, size=min_distance) == s
    coords = np.argwhere(local_max & (s > 0))
    values = s[coords[:, 0], coords[:, 1]]
    sorted_idx = np.argsort(-values)

    selected = []
    for idx in sorted_idx:
        coord = coords[idx]
        too_close = any(np.linalg.norm(coord - sel) < min_distance for sel in selected)
        if not too_close:
            selected.append(coord)
        if len(selected) >= k:
            break

    return np.array(selected) if selected else np.array([[saliency.shape[0] // 2, saliency.shape[1] // 2]])
