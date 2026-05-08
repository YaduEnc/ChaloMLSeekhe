# Yaduraj Singh | Roll No: 245UAI130
from pathlib import Path
from urllib.request import urlretrieve


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = RAW_DIR / "car_details.csv"
DATASET_URL = "https://gist.githubusercontent.com/KolliTeja/e94cb7d5189f39b70114807f63e313d4/raw/97723d1471fc2aa28477431c74b189a2174d7925/car%20details.csv"


def main() -> None:
    urlretrieve(DATASET_URL, OUTPUT_PATH)
    print(f"Dataset downloaded to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
