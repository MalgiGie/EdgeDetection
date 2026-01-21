import cv2
import numpy as np
import os
from pathlib import Path


def preprocess(img, use_gaussian=True):
    if use_gaussian:
        return cv2.GaussianBlur(img, (5, 5), 1.0)
    else:
        return img.copy()


def sobel_edge(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    mag = cv2.magnitude(gx, gy)

    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

    return mag.astype(np.uint8)


def prewitt_edge(gray):
    kx = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    ky = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.float32)

    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)

    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def roberts_edge(gray):
    kx = np.array([
        [1, 0],
        [0, -1]
    ], dtype=np.float32)

    ky = np.array([
        [0, 1],
        [-1, 0]
    ], dtype=np.float32)

    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)

    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def laplacian_edge(gray):
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return cv2.convertScaleAbs(lap)


def log_edge(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
    lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=3)
    return cv2.convertScaleAbs(lap)


def canny_edge(gray):
    return cv2.Canny(gray, 100, 200)


def main():
    folder = "original_images"
    folder_path = Path(folder)

    if not folder_path.exists() or not folder_path.is_dir():
        print(f"Folder '{folder}' does not exist!")
        return -1

    methods = {
        "sobelEdge": sobel_edge,
        "prewittEdge": prewitt_edge,
        "robertsEdge": roberts_edge,
        "laplacianEdge": laplacian_edge,
        "logEdge": log_edge,
        "cannyEdge": canny_edge
    }

    for method_name in methods.keys():
        os.makedirs(method_name, exist_ok=True)

    for entry in folder_path.iterdir():
        path_str = str(entry)

        img = cv2.imread(path_str)
        if img is None:
            continue

        filename = entry.stem
        ext = entry.suffix

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        pre = preprocess(gray)

        for method_name, method_func in methods.items():
            result = method_func(pre)

            out_filename = f"{filename}_{method_name}{ext}"
            out_path = os.path.join(method_name, out_filename)

            cv2.imwrite(out_path, result)
            print(f"Saved: {out_path}")

    print("All images processed.")


if __name__ == "__main__":
    main()