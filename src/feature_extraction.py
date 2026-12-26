import cv2
import numpy as np
from skimage.feature import graycoprops


def load_and_segment(image_path, size=256):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Resize while preserving the original aspect ratio
    h, w = image.shape[:2]
    scale = size / max(h, w)

    image = cv2.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA
    )

    h, w = image.shape[:2]

    if min(h, w) < 10:
        raise ValueError("Image is too narrow for GrabCut.")

    margin_x = max(1, int(w * 0.05))
    margin_y = max(1, int(h * 0.05))
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    grabcut_mask = np.zeros((h, w), dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros((1, 65), dtype=np.float64)

        # Reset the random seed before every segmentation
    cv2.setRNGSeed(42)

    cv2.grabCut(
        image, grabcut_mask, rect,
        bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT
    )

    foreground = np.isin(
        grabcut_mask, [cv2.GC_FGD, cv2.GC_PR_FGD]
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No fruit contour detected.")

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        raise ValueError("Fruit contour has zero area.")

    # Keep only the largest connected foreground region
    foreground = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(foreground, [contour], -1, 1, cv2.FILLED)

    return image, foreground, contour


def extract_features(image_path):
    image, mask, contour = load_and_segment(image_path)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Color features
    rgb_pixels = rgb[mask == 1]
    hsv_pixels = hsv[mask == 1]

    means = np.concatenate([
        rgb_pixels.mean(axis=0), hsv_pixels.mean(axis=0)
    ])
    stds = np.concatenate([
        rgb_pixels.std(axis=0), hsv_pixels.std(axis=0)
    ])

    features = {}

    for i, channel in enumerate(["R", "G", "B", "H", "S", "V"]):
        features[f"Mean_{channel}"] = means[i]
        features[f"Std_{channel}"] = stds[i]

    # 2. Texture features: 8 grayscale levels
    quantized = gray // 32
    height, width = gray.shape
    texture_values = []

    for distance in [1, 2]:
        for dy, dx in [
            (0, distance), (distance, distance),
            (distance, 0), (distance, -distance)
        ]:
            y0, y1 = max(0, -dy), min(height, height - dy)
            x0, x1 = max(0, -dx), min(width, width - dx)

            a = quantized[y0:y1, x0:x1]
            b = quantized[y0+dy:y1+dy, x0+dx:x1+dx]

            valid = (
                (mask[y0:y1, x0:x1] == 1) &
                (mask[y0+dy:y1+dy, x0+dx:x1+dx] == 1)
            )

            if not valid.any():
                continue

            counts = np.bincount(
                a[valid].astype(int) * 8 + b[valid],
                minlength=64
            ).reshape(8, 8)

            counts = counts + counts.T
            matrix = counts / counts.sum()
            glcm = matrix[:, :, None, None]

            texture_values.append([
                graycoprops(glcm, prop)[0, 0]
                for prop in [
                    "contrast", "homogeneity", "energy", "correlation"
                ]
            ])

    if not texture_values:
        raise ValueError("No valid foreground pixel pairs.")

    for name, value in zip(
        ["Contrast", "Homogeneity", "Energy", "Correlation"],
        np.mean(texture_values, axis=0)
    ):
        features[name] = value

    # 3. Shape features
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    x, y, w, h = cv2.boundingRect(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))

    features.update({
        "Area": area / (height * width),
        "Perimeter": perimeter / np.hypot(height, width),
        "Aspect_Ratio": w / h,
        "Extent": area / (w * h),
        "Solidity": area / hull_area if hull_area else 0,
        "Circularity": 4 * np.pi * area / perimeter**2
                       if perimeter else 0
    })

    return features