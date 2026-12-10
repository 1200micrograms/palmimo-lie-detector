"""顔の数値から印象の点数を計算する（models/impressions.json の Ridge 回帰の係数を使う）。

学習は training/train.py。テスト用の顔で当たり具合（相関 r）が 0.7 以上だった項目だけを使う。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "impressions.json"

# 使う項目と日本語の呼び名。
# うれしそう・外向的は表情（口角・口の開き）でほぼ決まり、実写真でも崩れにくい見込み（合成顔のテストで r=0.94 / 0.90）。
# 信頼できそうは実写真での当たり具合が弱い（r=0.44）が、笑顔で上がる向きは研究と合うので残す。
LABELS = {
    "happy": "うれしそう",
    "outgoing": "外向的",
    "trustworthy": "信頼できそう",
}

# 数値の名前 → 人に伝えるときの顔の部位
_PART_NAMES = [
    ("bs_mouthSmile", "口角"),
    ("bs_mouth", "口元"),
    ("bs_jaw", "口の開き"),
    ("bs_cheek", "頬"),
    ("bs_brow", "眉"),
    ("bs_eye", "目元"),
    ("bs_nose", "鼻"),
    ("geo_", "顔の向きと形"),
]


def part_name(feature: str) -> str:
    for prefix, name in _PART_NAMES:
        if feature.startswith(prefix):
            return name
    return "顔全体"


@dataclass
class Reading:
    """1 枚の写真の読み取り結果。"""

    scores: dict[str, float]  # 項目 → 0〜100 に丸めた点数
    z: dict[str, float]  # 項目 → 学習データの平均からの離れ具合（標準偏差の何倍か）
    contributions: dict[str, np.ndarray]  # 項目 → 数値ごとの寄与（係数×値）


class ImpressionModel:
    def __init__(self, path: Path = MODEL_PATH) -> None:
        data = json.loads(path.read_text())
        self.features: list[str] = data["features"]
        self.targets = {k: v for k, v in data["targets"].items() if k in LABELS}

    def read(self, features: dict[str, float]) -> Reading:
        x = np.array([features.get(name, 0.0) for name in self.features])
        scores, z, contributions = {}, {}, {}
        for target, t in self.targets.items():
            contrib = np.array(t["coef"]) * x
            raw = t["intercept"] + float(contrib.sum())
            scores[target] = float(np.clip(raw, 0, 100))
            z[target] = (raw - t["mean"]) / t["std"]
            contributions[target] = contrib
        return Reading(scores, z, contributions)

    def biggest_change(self, target: str, before: Reading, after: Reading) -> tuple[str, float]:
        """2 枚の間で、その項目の点数をいちばん動かした顔の部位と、その動き。"""
        diff = after.contributions[target] - before.contributions[target]
        by_part: dict[str, float] = {}
        for name, d in zip(self.features, diff):
            part = part_name(name)
            by_part[part] = by_part.get(part, 0.0) + float(d)
        part = max(by_part, key=lambda p: abs(by_part[p]))
        return part, by_part[part]
