import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def save_confusion_matrix(y_true, y_pred, classes, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        annot_kws={"size": 11}
    )
    plt.title(title, fontsize=11, fontweight="bold", pad=10)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def save_all_evaluations_grid(all_results, classes, save_path):
    """
    Menyimpan seluruh Confusion Matrix + metrik evaluasi (3 skenario x 3 model)
    dalam satu gambar grid 3x3.
    
    all_results: list of dict dengan keys:
    'skenario', 'model', 'y_test', 'y_pred', 'acc', 'prec', 'rec', 'f1'
    """
    scenarios = ["skenario_60_20_20", "skenario_55_25_20", "skenario_70_15_15"]
    models = ["RandomForest", "XGBoost", "SVM_RBF"]

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(16, 14))
    fig.suptitle(
        "Evaluasi & Confusion Matrix Semua Model dan Skenario",
        fontsize=18, fontweight="bold", y=0.98
    )

    for i, sc_name in enumerate(scenarios):
        for j, model_name in enumerate(models):
            ax = axes[i, j]
            # Cari hasil yang sesuai skenario & model
            res = next(r for r in all_results if r["skenario"] == sc_name and r["model"] == model_name)
            cm = confusion_matrix(res["y_test"], res["y_pred"])

            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                cbar=False, ax=ax, annot_kws={"size": 11}
            )

            # Judul tiap kotak berisi Nama Model + Skenario + Metrik Evaluasi
            title = (
                f"{model_name} | {sc_name.replace('skenario_', '').replace('_', ':')}\n"
                f"Acc: {res['acc']:.4f} | Prec: {res['prec']:.4f} | "
                f"Rec: {res['rec']:.4f} | F1: {res['f1']:.4f}"
            )
            ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

            # Label sumbu agar rapi (tidak menumpuk)
            ax.set_xlabel("Prediksi" if i == 2 else "")
            ax.set_ylabel("Aktual" if j == 0 else "")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300)
    plt.close()