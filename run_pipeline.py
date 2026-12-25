import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS = (
    "download_data.py",
    "feature_extraction.py",
    "train_evaluated.py",
)


def main() -> int:
    for script_name in SCRIPTS:
        script_path = SRC_DIR / script_name
        print(f"\n=== Menjalankan {script_name} ===")

        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            print(
                f"\nGagal menjalankan {script_name} "
                f"(exit code: {exc.returncode})."
            )
            return exc.returncode

    print("\nSemua proses selesai.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
