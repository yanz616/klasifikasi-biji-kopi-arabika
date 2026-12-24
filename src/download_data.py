import os
import shutil
import zipfile
import gdown

# ==============================================================================
# KONFIGURASI GOOGLE DRIVE
# ==============================================================================
# Ganti dengan FILE ID dari link Google Drive milikmu
FILE_ID = "19JsboheaLLp9iXCaY8hUnKJloz45c_FR"

ZIP_PATH = "data/raw.zip"
EXTRACT_DIR = "data"
CLASSES = ["Peaberry", "Longberry", "Premium", "Defect"]


# ==============================================================================
# FUNGSI CEK APAKAH DATASET SUDAH TERSEDIA DI LOKAL
# ==============================================================================
def dataset_sudah_ada():
    if not os.path.isdir(EXTRACT_DIR):
        return False
    for cls in CLASSES:
        cls_dir = os.path.join(EXTRACT_DIR, cls)
        if not os.path.isdir(cls_dir) or len(os.listdir(cls_dir)) == 0:
            return False
    return True


# ==============================================================================
# FUNGSI DOWNLOAD & EKSTRAK DATASET OTOMATIS
# ==============================================================================
def download_dan_ekstrak():
    if dataset_sudah_ada():
        print(f"Dataset sudah lengkap di '{EXTRACT_DIR}'. Proses download dilewati.")
        return

    os.makedirs("data", exist_ok=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)

    # 1. Unduh file .zip dari Google Drive
    print("Mengunduh dataset dari Google Drive...")
    output = gdown.download(id=FILE_ID, output=ZIP_PATH, quiet=False)

    if output is None or not os.path.exists(ZIP_PATH):
        print("Gagal mengunduh file. Cek kembali FILE_ID dan pastikan akses 'Anyone with the link'.")
        return

    # 2. Ekstrak file .zip ke folder data/raw
    print(f"Mengekstrak {ZIP_PATH} ke '{EXTRACT_DIR}'...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)

    # Antisipasi jika isi zip terbungkus satu folder tambahan (misal: data/raw/raw/Peaberry)
    items = [i for i in os.listdir(EXTRACT_DIR) if i != "__MACOSX"]
    if len(items) == 1:
        nested_dir = os.path.join(EXTRACT_DIR, items[0])
        if os.path.isdir(nested_dir) and any(c in os.listdir(nested_dir) for c in CLASSES):
            for item in os.listdir(nested_dir):
                shutil.move(os.path.join(nested_dir, item), os.path.join(EXTRACT_DIR, item))
            shutil.rmtree(nested_dir)

    # 3. Hapus file .zip setelah ekstraksi selesai agar penyimpanan tidak penuh
    os.remove(ZIP_PATH)
    print(f"Selesai! Dataset siap di '{EXTRACT_DIR}' dan file .zip sementara telah dihapus.")


if __name__ == "__main__":
    download_dan_ekstrak()