"""OMI の顔画像 1,004 枚から数値を取り出し、印象の点数と並べて CSV に書く。

実行: uv run python training/extract.py
"""

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_features import FaceFeatureExtractor  # noqa: E402

DATA = ROOT / "training" / "data" / "omi"
OUT = ROOT / "training" / "data" / "features.csv"


def main() -> None:
    means = pd.read_csv(DATA / "attribute_means.csv")
    extractor = FaceFeatureExtractor()
    rows = []
    missing = 0
    start = time.time()
    for stimulus in means["stimulus"]:
        features = extractor.extract_file(DATA / "images" / f"{stimulus}.jpg")
        if features is None:
            missing += 1
            continue
        rows.append({"stimulus": stimulus, **features})
    extractor.close()
    feats = pd.DataFrame(rows)
    merged = means.merge(feats, on="stimulus")
    merged.to_csv(OUT, index=False)
    print(f"{len(merged)} faces, {missing} without a face, {time.time() - start:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
