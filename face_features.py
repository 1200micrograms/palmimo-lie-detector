"""顔写真から、印象の予測に使う数値（表情 52 項目＋顔の形の比率）を取り出す。

学習（training/）とアプリ本体（main.py）の両方がこのモジュールを使う。
"""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"

# 顔の形の比率に使う、MediaPipe の顔メッシュの点の番号
_CHEEK_L, _CHEEK_R = 234, 454  # 頬骨の幅
_FOREHEAD, _CHIN = 10, 152  # 顔の高さ
_BROW_MID, _UPPER_LIP = 9, 0  # 眉間と上唇（顔の横幅と高さの比に使う）
_JAW_L, _JAW_R = 172, 397  # 顎の幅
_MOUTH_L, _MOUTH_R = 61, 291  # 口の幅
_EYE_L = (33, 133, 159, 145)  # 外側・内側・上・下
_EYE_R = (263, 362, 386, 374)

GEOMETRY_NAMES = [
    "geo_fwhr",  # 頬骨の幅 ÷ 眉間〜上唇の高さ
    "geo_face_ratio",  # 頬骨の幅 ÷ 顔の高さ
    "geo_jaw_ratio",  # 顎の幅 ÷ 頬骨の幅
    "geo_eye_size",  # 目の縦の大きさ ÷ 頬骨の幅
    "geo_mouth_width",  # 口の幅 ÷ 頬骨の幅
]


class FaceFeatureExtractor:
    """写真 1 枚ごとに MediaPipe の顔の判定を走らせ、数値の辞書を返す。"""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def extract_rgb(self, rgb: np.ndarray) -> dict[str, float] | None:
        """RGB の画像（高さ×幅×3、uint8）から数値を取り出す。顔がなければ None。"""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        pts = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]])
        features = {f"bs_{c.category_name}": float(c.score) for c in result.face_blendshapes[0]}
        features.update(_geometry(pts))
        return features

    def extract_file(self, path: Path) -> dict[str, float] | None:
        image = mp.Image.create_from_file(str(path))
        return self.extract_rgb(image.numpy_view()[:, :, :3])


def _dist(pts: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pts[a] - pts[b]))


def _geometry(pts: np.ndarray) -> dict[str, float]:
    width = _dist(pts, _CHEEK_L, _CHEEK_R)
    eye = (_dist(pts, _EYE_L[2], _EYE_L[3]) + _dist(pts, _EYE_R[2], _EYE_R[3])) / 2
    return {
        "geo_fwhr": width / _dist(pts, _BROW_MID, _UPPER_LIP),
        "geo_face_ratio": width / _dist(pts, _FOREHEAD, _CHIN),
        "geo_jaw_ratio": _dist(pts, _JAW_L, _JAW_R) / width,
        "geo_eye_size": eye / width,
        "geo_mouth_width": _dist(pts, _MOUTH_L, _MOUTH_R) / width,
    }
