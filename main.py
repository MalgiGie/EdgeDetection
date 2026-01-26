import cv2
import numpy as np
import os
from pathlib import Path

TILE_WIDTH = 300
TILE_HEIGHT = 250


def sobel_edge(gray):
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)

    ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)
    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def prewitt_edge(gray):
    kx = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]], dtype=np.float32)

    ky = np.array([[-1, -1, -1],
                   [0, 0, 0],
                   [1, 1, 1]], dtype=np.float32)
    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def roberts_edge(gray):
    kx = np.array([[1, 0],
                   [0, -1]], dtype=np.float32)

    ky = np.array([[0, 1],
                   [-1, 0]], dtype=np.float32)

    gx = cv2.filter2D(gray, cv2.CV_32F, kx)
    gy = cv2.filter2D(gray, cv2.CV_32F, ky)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def laplacian_edge(gray):
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return cv2.convertScaleAbs(lap)


def log_edge(gray):
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return cv2.convertScaleAbs(lap)


def canny_edge(gray):
    return cv2.Canny(gray, 100, 200)



def add_label_to_image(img, label_text):
    h, w = img.shape
    banner_height = 40
    gray_value = 127

    banner = np.full((banner_height, w), gray_value, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    text_color = 0 if gray_value > 127 else 255

    text_size = cv2.getTextSize(label_text, font, font_scale, thickness)[0]
    if text_size[0] > w:
        font_scale = font_scale * (w / text_size[0]) * 0.9
        text_size = cv2.getTextSize(label_text, font, font_scale, thickness)[0]

    text_x = (w - text_size[0]) // 2
    text_y = (banner_height + text_size[1]) // 2

    cv2.putText(banner, label_text, (text_x, text_y), font, font_scale, text_color, thickness)
    return cv2.vconcat([banner, img])


def create_mosaic(image_names, methods_keys, variants_keys):
    print("\nGenerowanie mozaiki PNG...")
    mosaic_rows = []

    for img_name in image_names:
        row_images = []
        filename_stem = Path(img_name).stem

        for method in methods_keys:
            for variant in variants_keys:
                expected_filename = f"{filename_stem}_{method}_{variant}.png"
                # Pobieramy obrazki z folderów metod (zgodnie z pierwszą strukturą)
                full_path = os.path.join(method, expected_filename)

                if os.path.exists(full_path):
                    img = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
                    img_resized = cv2.resize(img, (TILE_WIDTH, TILE_HEIGHT))
                    row_images.append(img_resized)
                else:
                    blank = np.zeros((TILE_HEIGHT, TILE_WIDTH), dtype=np.uint8)
                    cv2.putText(blank, "MISSING", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
                    row_images.append(blank)

        if row_images:
            row_concat = cv2.hconcat(row_images)
            mosaic_rows.append(row_concat)

    if mosaic_rows:
        final_mosaic = cv2.vconcat(mosaic_rows)
        cv2.imwrite("mosaic_summary.png", final_mosaic)
        print("Mozaika zapisana jako: mosaic_summary.png")
    else:
        print("Nie udało się stworzyć mozaiki (brak danych).")


def main():
    folder = "original_images"
    folder_path = Path(folder)

    if not folder_path.exists() or not folder_path.is_dir():
        print(f"Folder '{folder}' does not exist!")
        return -1

    methods = {
        "Sobel": sobel_edge,
        "Prewitt": prewitt_edge,
        "Roberts": roberts_edge,
        "Laplacian": laplacian_edge,
        "LoG": log_edge,
        "Canny": canny_edge
    }

    variants_list = ["NoBlur", "Gaussian"]
    processed_images_names = []

    # NOWOŚĆ: Główny folder na grupowanie po zdjęciach
    grouped_root = "grouped_by_image"
    os.makedirs(grouped_root, exist_ok=True)

    for entry in folder_path.iterdir():
        if not entry.is_file():
            continue

        img = cv2.imread(str(entry))
        if img is None:
            continue

        processed_images_names.append(entry.name)
        filename = entry.stem

        # NOWOŚĆ: Tworzymy podfolder dla tego konkretnego zdjęcia
        current_image_group_folder = os.path.join(grouped_root, filename)
        os.makedirs(current_image_group_folder, exist_ok=True)

        gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray_raw, (5, 5), 1.0)

        variants = [
            ("NoBlur", gray_raw),
            ("Gaussian", gray_blur)
        ]

        for method_name, method_func in methods.items():
            # Upewniamy się, że folder metody istnieje (Stary sposób)
            os.makedirs(method_name, exist_ok=True)

            for variant_name, input_image in variants:
                result = method_func(input_image)

                label = f"{method_name} ({variant_name})"
                result_labelled = add_label_to_image(result, label)

                out_filename = f"{filename}_{method_name}_{variant_name}.png"

                # 1. ZAPIS - STARY SPOSÓB (Do folderu metody: np. Sobel/img.png)
                out_path_method = os.path.join(method_name, out_filename)
                cv2.imwrite(out_path_method, result_labelled)

                # 2. ZAPIS - NOWY SPOSÓB (Do folderu zdjęcia: grouped_by_image/img/img_sobel.png)
                out_path_grouped = os.path.join(current_image_group_folder, out_filename)
                cv2.imwrite(out_path_grouped, result_labelled)

                # Wypisujemy tylko jedną linię, żeby nie zaśmiecać konsoli podwójnie
                print(f"Processed: {out_filename}")

    if processed_images_names:
        create_mosaic(processed_images_names, list(methods.keys()), variants_list)

    print("\nAll images processed.")
    print(f"Results grouped by method are in folders: {', '.join(methods.keys())}")
    print(f"Results grouped by image are in folder: '{grouped_root}'")


if __name__ == "__main__":
    main()