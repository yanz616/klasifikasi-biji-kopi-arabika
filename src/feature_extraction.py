import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.feature import graycomatrix
from skimage.measure import regionprops

RAW_DIR = "data/raw"
OUTPUT_CSV = "data/processed/extracted_features.csv"
CLASSES = ["Peaberry", "Longberry", "Premium", "Defect"]


# ==============================================================================
# 1. SEGMENTASI OBJEK (Otsu pada Red Channel + Morphological Closing)
# ==============================================================================
def segment_coffee_bean(img_bgr):
    # Mengambil kanal merah (Red Channel) karena biji kopi kontras terhadap background putih
    red_channel = img_bgr[:, :, 2]

    # Metode Otsu mencari nilai ambang (threshold) optimal berdasarkan varians antarkelas
    # THRESH_BINARY_INV digunakan agar objek biji kopi menjadi putih (255) dan background hitam (0)
    _, binary = cv2.threshold(red_channel, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological Closing untuk menutup lubang kecil / menyatukan area objek biji kopi
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Mengambil kontur terbesar saja agar noise / bayangan kecil di sekitar biji hilang
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    largest_contour = max(contours, key=cv2.contourArea)
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    return clean_mask, largest_contour


# ==============================================================================
# 2. EKSTRAKSI 14 FITUR (Warna HSV, Ukuran, Bentuk, dan Tekstur GLCM)
# ==============================================================================
def extract_features(img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None

    mask, contour = segment_coffee_bean(img_bgr)
    if mask is None:
        return None

    # --------------------------------------------------------------------------
    # A. FITUR WARNA: Ruang Warna HSV (Mean Hue, Mean Saturation, Mean Value)
    # --------------------------------------------------------------------------
    # Konversi BGR ke HSV berdasarkan Cmax, Cmin, dan Delta
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Ambil hanya piksel yang berada di dalam mask objek biji kopi (mask > 0)
    obj_pixels = img_hsv[mask > 0]
    mean_h = float(np.mean(obj_pixels[:, 0]))
    mean_s = float(np.mean(obj_pixels[:, 1]))
    mean_v = float(np.mean(obj_pixels[:, 2]))

    # --------------------------------------------------------------------------
    # B. FITUR UKURAN: Area, Width, Height
    # --------------------------------------------------------------------------
    # Rumus Area: A = sum(sum(M(x,y))) -> jumlah piksel bernilai 1 (putih) pada mask biner
    binary_mask = (mask > 0).astype(np.uint8)
    area = float(np.sum(binary_mask))

    # Width (W) dan Height (H) dari dimensi bounding box yang mengelilingi objek
    x, y, w, h = cv2.boundingRect(contour)
    width = float(w)
    height = float(h)

    # --------------------------------------------------------------------------
    # C. FITUR BENTUK: Perimeter, Aspect Ratio, Circularity, Eccentricity
    # --------------------------------------------------------------------------
    # Perimeter (P): panjang keseluruhan batas/kontur objek
    perimeter = float(cv2.arcLength(contour, True))

    # Rumus Aspect Ratio: AR = W / H
    aspect_ratio = width / height if height != 0 else 0.0

    # Rumus Circularity: C = (4 * pi * A) / (P^2)
    circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter != 0 else 0.0

    # Rumus Eccentricity elips: e = sqrt(a^2 - b^2) / a
    # (a = panjang sumbu semi-mayor, b = panjang sumbu semi-minor)
    props = regionprops(binary_mask)
    if len(props) > 0:
        a = props[0].axis_major_length / 2.0
        b = props[0].axis_minor_length / 2.0
        eccentricity = float(np.sqrt(max(a**2 - b**2, 0.0)) / a) if a != 0 else 0.0
    else:
        eccentricity = 0.0

    # --------------------------------------------------------------------------
    # D. FITUR TEKSTUR: GLCM (Contrast, Correlation, Energy, Homogeneity)
    # --------------------------------------------------------------------------
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    roi_gray = img_gray[y:y+h, x:x+w]

    # Membentuk matriks probabilitas GLCM P(i,j) pada jarak=1, sudut=0 derajat
    glcm = graycomatrix(
        roi_gray,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )
    P = glcm[:, :, 0, 0]  # Matriks 2D probabilitas P(i,j)

    # Indeks tingkat keabuan i dan j (0 s.d. 255)
    levels = np.arange(P.shape[0])
    I, J = np.meshgrid(levels, levels, indexing='ij')

    # Rumus Contrast = sum( |i - j|^2 * P(i,j) )
    contrast = float(np.sum(((I - J) ** 2) * P))

    # Rumus Energy = sum( P(i,j)^2 )
    energy = float(np.sum(P ** 2))

    # Rumus Homogeneity = sum( P(i,j) / (1 + |i - j|) )
    homogeneity = float(np.sum(P / (1.0 + np.abs(I - J))))

    # Rumus Correlation = sum( ((i - mu_i)*(j - mu_j)*P(i,j)) / (sigma_i * sigma_j) )
    mu_i = np.sum(I * P)
    mu_j = np.sum(J * P)
    sigma_i = np.sqrt(np.sum(((I - mu_i) ** 2) * P))
    sigma_j = np.sqrt(np.sum(((J - mu_j) ** 2) * P))
    if sigma_i * sigma_j != 0:
        correlation = float(np.sum(((I - mu_i) * (J - mu_j) * P) / (sigma_i * sigma_j)))
    else:
        correlation = 0.0

    return {
        "mean_hue": mean_h,
        "mean_saturation": mean_s,
        "mean_value": mean_v,
        "area": area,
        "width": width,
        "height": height,
        "perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "eccentricity": eccentricity,
        "contrast": contrast,
        "correlation": correlation,
        "energy": energy,
        "homogeneity": homogeneity
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    records = []

    for label in CLASSES:
        class_dir = os.path.join(RAW_DIR, label)
        if not os.path.isdir(class_dir):
            print(f"Folder tidak ditemukan: {class_dir}")
            continue

        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for fname in tqdm(files, desc=f"Ekstraksi {label}"):
            path = os.path.join(class_dir, fname)
            feats = extract_features(path)
            if feats is not None:
                feats["filename"] = fname
                feats["label"] = label
                records.append(feats)

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSelesai! Total data terekstraksi: {len(df)} baris disimpan ke {OUTPUT_CSV}")


if __name__ == "__main__":
    main()