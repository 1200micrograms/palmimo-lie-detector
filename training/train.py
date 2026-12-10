"""顔の数値から OMI の印象の点数を当てる回帰を学習し、交差検証で当たり具合を測る。

当たり具合が十分な項目について、線形回帰（Ridge）の係数を models/impressions.json に書く。
アプリ側は numpy だけで点数を計算できる（scikit-learn は要らない）。

実行: uv run python training/train.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "training" / "data" / "features.csv"
OUT = ROOT / "models" / "impressions.json"

# 人種・性別・政治・魅力などの項目は使わない
TARGETS = [
    "trustworthy", "dominant", "smart", "happy", "outgoing", "alert",
    "smug", "dorky", "cute", "memorable", "well-groomed", "familiar",
]


def main() -> None:
    df = pd.read_csv(FEATURES)
    cols = [c for c in df.columns if c.startswith(("bs_", "geo_")) and c != "bs__neutral"]
    X = df[cols].to_numpy()
    cv = KFold(5, shuffle=True, random_state=0)
    out: dict[str, dict] = {"features": cols, "targets": {}}
    print(f"{len(df)} faces, {len(cols)} features")
    print(f"{'target':14s} {'ridge r':>8s} {'gbm r':>8s}  scale(min/mean/max)")
    for target in TARGETS:
        y = df[target].to_numpy()
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
        r_ridge = np.corrcoef(y, cross_val_predict(ridge, X, y, cv=cv))[0, 1]
        r_gbm = np.corrcoef(y, cross_val_predict(gbm, X, y, cv=cv))[0, 1]
        print(f"{target:14s} {r_ridge:8.3f} {r_gbm:8.3f}  {y.min():.1f}/{y.mean():.1f}/{y.max():.1f}")
        ridge.fit(X, y)
        scaler, reg = ridge[0], ridge[1]
        # 標準化をほどいて、生の数値にそのまま掛けられる係数にする
        coef = reg.coef_ / scaler.scale_
        intercept = reg.intercept_ - float(np.sum(reg.coef_ * scaler.mean_ / scaler.scale_))
        top = sorted(zip(cols, reg.coef_), key=lambda t: -abs(t[1]))[:5]
        out["targets"][target] = {
            "intercept": float(intercept),
            "coef": [float(c) for c in coef],
            "cv_r": float(r_ridge),
            "min": float(y.min()), "mean": float(y.mean()), "max": float(y.max()), "std": float(y.std()),
            "top_features": [[name, float(w)] for name, w in top],
        }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\ntrustworthy の効きが大きい数値（標準化後の係数）:")
    for name, w in out["targets"]["trustworthy"]["top_features"]:
        print(f"  {name:28s} {w:+.3f}")
    print("dominant の効きが大きい数値:")
    for name, w in out["targets"]["dominant"]["top_features"]:
        print(f"  {name:28s} {w:+.3f}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
