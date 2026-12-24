import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix
from utils import  save_confusion_matrix, save_all_evaluations_grid 

DATA_CSV = "data/processed/extracted_features.csv"
RESULTS_DIR = "results"
RANDOM_STATE = 42

SCENARIOS = {
    "skenario_60_20_20": {"train": 0.60, "val": 0.20, "test": 0.20},
    "skenario_55_25_20": {"train": 0.55, "val": 0.25, "test": 0.20},
    "skenario_70_15_15": {"train": 0.70, "val": 0.15, "test": 0.15},
}


# ==============================================================================
# RUMUS METRIK EVALUASI DARI CONFUSION MATRIX (Macro Average)
# ==============================================================================
def hitung_metrik_evaluasi(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    # Rumus Accuracy = Jumlah Prediksi Benar / Jumlah Seluruh Data
    # (jumlah elemen diagonal confusion matrix dibagi total semua elemen)
    total_data = np.sum(cm)
    prediksi_benar = np.trace(cm)
    accuracy = prediksi_benar / total_data if total_data != 0 else 0.0

    # Menghitung Precision, Recall, dan F1-Score untuk setiap kelas
    num_classes = cm.shape[0]
    precisions, recalls, f1s = [], [], []

    for c in range(num_classes):
        TP = cm[c, c]                      # True Positive kelas c
        FP = np.sum(cm[:, c]) - TP         # False Positive kelas c
        FN = np.sum(cm[c, :]) - TP         # False Negative kelas c

        # Rumus Precision = TP / (TP + FP)
        prec_c = TP / (TP + FP) if (TP + FP) != 0 else 0.0
        # Rumus Recall = TP / (TP + FN)
        rec_c = TP / (TP + FN) if (TP + FN) != 0 else 0.0
        # Rumus F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
        f1_c = (2 * prec_c * rec_c) / (prec_c + rec_c) if (prec_c + rec_c) != 0 else 0.0

        precisions.append(prec_c)
        recalls.append(rec_c)
        f1s.append(f1_c)

    # Rata-rata Macro (rata-rata dari keempat kelas)
    return float(accuracy), float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def main():
    df = pd.read_csv(DATA_CSV)
    feature_cols = [c for c in df.columns if c not in ["filename", "label"]]
    X = df[feature_cols].values

    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    class_names = list(le.classes_)

    summary = []
    all_results = []  # Untuk menyimpan hasil evaluasi semua model & skenario

    for sc_name, ratios in SCENARIOS.items():
        sc_dir = os.path.join(RESULTS_DIR, sc_name)
        os.makedirs(sc_dir, exist_ok=True)
        print(f"\n=== Menjalankan {sc_name} ===")

        # 1. Stratified Splitting: Pisahkan Test set terlebih dahulu
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=ratios["test"], stratify=y, random_state=RANDOM_STATE
        )
        # 2. Pisahkan Train dan Validation set dari sisa data
        val_rel_size = ratios["val"] / (ratios["train"] + ratios["val"])
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_rel_size, stratify=y_temp, random_state=RANDOM_STATE
        )

        # ======================================================================
        # STANDARDISASI Z-SCORE KHUSUS SVM (di-fit HANYA dari data training)
        # Rumus: z = (x - mu_train) / sigma_train
        # ======================================================================
        mu_train = np.mean(X_train, axis=0)
        sigma_train = np.std(X_train, axis=0)
        sigma_train[sigma_train == 0] = 1.0  # Hindari pembagian dengan nol

        X_train_scaled = (X_train - mu_train) / sigma_train
        X_val_scaled = (X_val - mu_train) / sigma_train
        X_test_scaled = (X_test - mu_train) / sigma_train

        # Simpan parameter scaler training untuk kebutuhan prediksi data baru
        joblib.dump({"mean": mu_train, "std": sigma_train}, os.path.join(sc_dir, "scaler_svm.pkl"))

        # Inisialisasi 3 Algoritma Klasifikasi (Random Forest, XGBoost, SVM RBF)
        models = {
            "RandomForest": (RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE), False),
            "XGBoost": (XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE), False),
            "SVM_RBF": (SVC(kernel="rbf", random_state=RANDOM_STATE), True),
        }

        for model_name, (model, use_scaled) in models.items():
            X_tr = X_train_scaled if use_scaled else X_train
            X_va = X_val_scaled if use_scaled else X_val
            X_te = X_test_scaled if use_scaled else X_test

            # Pelatihan Model
            model.fit(X_tr, y_train)

            # Evaluasi pada Validation Set
            y_val_pred = model.predict(X_va)
            val_acc, _, _, _ = hitung_metrik_evaluasi(y_val, y_val_pred)

            # Evaluasi Akhir pada Test Set menggunakan rumus eksplisit
            y_pred = model.predict(X_te)
            acc, prec, rec, f1 = hitung_metrik_evaluasi(y_test, y_pred)

            print(f"{model_name:12s} | Val Acc: {val_acc:.4f} | Test Acc: {acc:.4f} | F1: {f1:.4f}")

            # Simpan model & gambar Confusion Matrix
            joblib.dump(model, os.path.join(sc_dir, f"{model_name}.pkl"))
            save_confusion_matrix(
                y_test,
                y_pred,
                class_names,
                title=(
                    f"CM - {model_name} ({sc_name.replace('skenario_', '').replace('_', ':')})\n"
                    f"Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}"
                ),
                save_path   =os.path.join(sc_dir, f"cm_{model_name}.png")
            )

            summary.append({
                "Skenario": sc_name,
                "Model": model_name,
                "Train_Size": len(X_train),
                "Val_Size": len(X_val),
                "Test_Size": len(X_test),
                "Val_Accuracy": round(val_acc, 4),
                "Test_Accuracy": round(acc, 4),
                "Precision_Macro": round(prec, 4),
                "Recall_Macro": round(rec, 4),
                "F1_Macro": round(f1, 4),
            })
            all_results.append({
                "skenario": sc_name,
                "model": model_name,
                "y_test": y_test,
                "y_pred": y_pred,
                "acc": acc,
                "prec": prec,
                "rec": rec,
                "f1": f1,
            })

    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(RESULTS_DIR, "ringkasan_semua_skenario.csv")
    summary_df.to_csv(summary_path, index=False)
    grid_path = os.path.join(RESULTS_DIR, "semua_evaluasi_dan_cm.png")
    save_all_evaluations_grid(all_results, class_names, grid_path)
    print(f"Gambar gabungan disimpan di {grid_path}")
    print(f"\nSemua selesai! Ringkasan disimpan di {summary_path}")


if __name__ == "__main__":
    main()