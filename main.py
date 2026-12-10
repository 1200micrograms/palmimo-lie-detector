"""顔の通訳ロボット: 顔写真から「周りにどう見えているか」を統計で読み取り、通訳して、表情を変えた差を伝える。

流れ（1 人分）:
  1. 素の顔を撮る → 印象の点数を出し、いちばん目立つ印象を「その顔は『…』と言っています」と通訳する
  2. 「いちばん信頼できそうな顔をして」と頼んで撮り直す → 点数の変化と、効いた顔の部位を伝える

点数は OMI（人が顔に付けた印象の評価）から学習した回帰で出す（impressions.py, training/）。
本人の性格や能力ではなく、「見る人がどう受け取りやすいか」の予測。

ロボットなしで試す: uv run python main.py --dry-run --images a.jpg b.jpg
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path

import numpy as np

from face_features import FaceFeatureExtractor
from impressions import LABELS, ImpressionModel, Reading

logger = logging.getLogger("kao_tsuyaku")

# 通訳の台詞: 項目ごとに（高いとき, 低いとき）
TRANSLATIONS = {
    "trustworthy": ("この人なら財布を預けてもいい", "まだあなたを信用していません"),
    "happy": ("今日はいい日だ", "何かあった？と聞いてほしい"),
    "outgoing": ("話しかけて！", "そっとしておいて"),
}

# 点数の高さ（high / mid / low）ごとの反応: （顔の画面の表情, 動き, 台詞）。台詞の {n} は点数
REACTIONS = {
    "happy": {
        "high": ("HAPPY", "dance", "うれしそう、{n}点！ 見ているこっちまで楽しくなります。"),
        "mid": ("SMILE", "nod", "うれしそう、{n}点。落ち着いた顔です。"),
        "low": ("SAD", "head_shake", "うれしそう、{n}点。何かありましたか？"),
    },
    "outgoing": {
        "high": ("LAUGH", "wave_both", "外向的、{n}点。話しかけやすい顔です。"),
        "mid": ("SMILE", "body_tilt", "外向的、{n}点。ほどよい距離感です。"),
        "low": ("SLEEPY", "backward", "外向的、{n}点。そっとしておいてほしい顔です。少し離れますね。"),
    },
    "trustworthy": {
        "high": ("SMILE", "wave", "信頼できそう、{n}点。財布を預けてもいい顔です。"),
        "mid": ("THINKING", "body_tilt", "信頼できそう、{n}点。まだ様子見です。"),
        "low": ("ANGRY", "head_shake", "信頼できそう、{n}点。もう少し様子を見させてください。"),
    },
}
# 学習データの平均から標準偏差の何倍離れたら「高い／低い」とするか
LEVEL_Z = 0.5


def level(z: float) -> str:
    return "high" if z >= LEVEL_Z else "low" if z <= -LEVEL_Z else "mid"

# 動きの長さ（秒）。歩く動きは短くする（机から落ちないように）
MOTION_SECONDS = {"backward": 1.0, "forward": 1.0, "dance": 3.0, "look_around": 2.5, "stretch": 3.5}
CHALLENGE_TARGET = "trustworthy"


class Robot:
    """Palmimo の操作をまとめる。--dry-run ではハードウェアに触らず、ログに出すだけ。"""

    def __init__(self, dry_run: bool, images: list[Path]) -> None:
        self.dry_run = dry_run
        self.images = list(images)
        if dry_run:
            from palmimo_sdk import Palmimo

            self.robot = Palmimo()
        else:
            self.robot = _build_robot()
            self.robot.connect()

    def close(self) -> None:
        if not self.dry_run:
            self.robot.disconnect()

    def say(self, text: str) -> None:
        logger.info("say: %s", text)
        handle = self.robot.say(text, lang="ja")
        if handle is not None:
            handle.join()
            if getattr(handle, "error", None):
                logger.warning("speech error: %s", handle.error)

    def face(self, name: str) -> None:
        logger.info("face: %s", name)
        try:
            self.robot.set_expression(name)
        except Exception as exc:  # 顔の画面の不調で全体を止めない
            logger.warning("set_expression failed: %s", exc)

    def move(self, motion: str, seconds: float | None = None) -> None:
        seconds = seconds or MOTION_SECONDS.get(motion, 2.0)
        logger.info("move: %s (%.1fs)", motion, seconds)
        routine = [(motion, seconds), ("idle", 0.8)]
        if self.dry_run:
            for _ in self.robot.play(routine):
                pass
        else:
            self.robot.play_realtime(routine)

    def look_up(self) -> None:
        self.robot.look(pitch=0.3, yaw=0.0)

    def capture_rgb(self) -> np.ndarray | None:
        if self.images:
            from face_features import mp

            path = self.images.pop(0)
            logger.info("capture: %s", path)
            return mp.Image.create_from_file(str(path)).numpy_view()[:, :, :3].copy()
        if self.robot.camera is None:
            logger.warning("no camera attached")
            return None
        import cv2

        frame = None
        for _ in range(3):  # 最初の数枚は露出が合っていないことがあるので捨てる
            ok, frame = self.robot.camera.read()
            if not ok:
                frame = None
        if frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _build_robot():
    """使える部品だけをつないだ Palmimo を作る（見つからない部品は省く）。"""
    from palmimo_sdk import (
        DynamixelDriver,
        FaceDisplay,
        HeadCamera,
        Palmimo,
        Speaker,
        SpeakerConfig,
        find_face_port,
    )

    parts: dict = {}
    try:
        driver = DynamixelDriver()
        driver.connect()
        driver.disconnect()
        parts["driver"] = DynamixelDriver()
    except Exception as exc:
        logger.warning("servo bus unavailable, running without legs: %s", exc)
    try:
        port = find_face_port()
        if port is not None:
            parts["display"] = FaceDisplay(port=port)
    except Exception as exc:
        logger.warning("face display unavailable: %s", exc)
    try:
        parts["camera"] = HeadCamera()
    except Exception as exc:
        logger.warning("camera unavailable: %s", exc)
    try:
        parts["speaker"] = Speaker(SpeakerConfig(lang="ja", device_name_hint="ReSpeaker"))
    except Exception as exc:
        logger.warning("speaker unavailable: %s", exc)
    return Palmimo(**parts)


def describe(reading: Reading) -> str:
    return "、".join(f"{LABELS[k]} {reading.scores[k]:.0f}" for k in LABELS)


def take_reading(bot: Robot, extractor: FaceFeatureExtractor, model: ImpressionModel,
                 countdown: int, tries: int = 3) -> Reading | None:
    for attempt in range(tries):
        for n in range(countdown, 0, -1):
            bot.say(str(n))
            time.sleep(0.2)
        rgb = bot.capture_rgb()
        features = extractor.extract_rgb(rgb) if rgb is not None else None
        if features is not None:
            reading = model.read(features)
            logger.info("scores: %s", describe(reading))
            return reading
        bot.face("THINKING")
        if attempt < tries - 1:
            bot.say("顔が見えませんでした。もう一度、カメラを見てください。")
    bot.say("うまく顔が見えませんでした。また今度にしましょう。")
    return None


def translate(bot: Robot, reading: Reading) -> None:
    """いちばん目立つ印象を通訳し、表情と動きで返す（案 D）。"""
    target = max(reading.z, key=lambda k: abs(reading.z[k]))
    line = TRANSLATIONS[target][0 if reading.z[target] >= 0 else 1]
    bot.face("THINKING")
    bot.move("body_tilt", 1.5)
    bot.say(f"読み取りました。ひとことで言うと、その顔は、『{line}』と言っています。")
    # 3 つの項目を順に、点数の高さに合わせて反応する
    for key in LABELS:
        expression, motion, text = REACTIONS[key][level(reading.z[key])]
        bot.face(expression)
        bot.say(text.format(n=f"{reading.scores[key]:.0f}"))
        bot.move(motion)


def challenge(bot: Robot, model: ImpressionModel, before: Reading, after: Reading) -> None:
    """表情を変えた前後の差を伝える（案 B）。"""
    label = LABELS[CHALLENGE_TARGET]
    b, a = before.scores[CHALLENGE_TARGET], after.scores[CHALLENGE_TARGET]
    diff = a - b
    part, _ = model.biggest_change(CHALLENGE_TARGET, before, after)
    bot.say(f"「{label}」は、{b:.0f}点から{a:.0f}点へ。")
    if diff >= 5:
        bot.face("HAPPY")
        bot.say(f"プラス{diff:.0f}点です！ いちばん効いたのは、{part}です。")
        bot.move("clap", 2.5)
    elif diff <= -5:
        bot.face("SAD")
        bot.say(f"マイナス{-diff:.0f}点。逆効果でした。いちばん響いたのは、{part}です。")
        bot.move("head_shake", 1.5)
    else:
        bot.face("THINKING")
        bot.say("ほとんど変わりませんでした。表情、変えましたか？")
        bot.move("body_tilt", 1.5)
    # 変化の大きかった他の印象も一つ添える
    others = {k: after.scores[k] - before.scores[k] for k in LABELS if k != CHALLENGE_TARGET}
    k = max(others, key=lambda x: abs(others[x]))
    if abs(others[k]) >= 8:
        sign = "上がって" if others[k] > 0 else "下がって"
        bot.say(f"ついでに、「{LABELS[k]}」も{abs(others[k]):.0f}点{sign}います。")


def run_once(bot: Robot, extractor: FaceFeatureExtractor, model: ImpressionModel, countdown: int) -> bool:
    bot.face("SMILE")
    bot.look_up()
    bot.say("こんにちは。顔の通訳ロボットです。まずは、いつもの顔でカメラを見てください。")
    before = take_reading(bot, extractor, model, countdown)
    if before is None:
        return False
    translate(bot, before)
    bot.face("IDEA")
    bot.say(f"では次は、いちばん{LABELS[CHALLENGE_TARGET]}な顔をしてください。")
    after = take_reading(bot, extractor, model, countdown)
    if after is None:
        return False
    challenge(bot, model, before, after)
    bot.face("SMILE")
    bot.say("ありがとうございました。この点数は、人が顔から受ける印象の予測で、あなたの性格とは関係ありません。")
    bot.move("bow", 3.0)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Face impression interpreter for Palmimo")
    parser.add_argument("--rounds", type=int, default=0, help="何人分くり返すか（0 なら止めるまで）")
    parser.add_argument("--countdown", type=int, default=3, help="撮影前に数える秒数")
    parser.add_argument("--pause", type=float, default=5.0, help="次の人までの秒数")
    parser.add_argument("--dry-run", action="store_true", help="ハードウェアに触らずログだけ出す")
    parser.add_argument("--images", type=Path, nargs="*", default=[], help="カメラの代わりに使う写真")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    random.seed()
    bot = Robot(args.dry_run, args.images)
    extractor = FaceFeatureExtractor()
    model = ImpressionModel()
    try:
        n = 0
        while args.rounds == 0 or n < args.rounds:
            run_once(bot, extractor, model, args.countdown)
            n += 1
            if args.images == [] and args.dry_run:
                break
            if not bot.dry_run or bot.images:
                time.sleep(args.pause)
            if bot.dry_run and not bot.images:
                break
    finally:
        extractor.close()
        bot.close()


if __name__ == "__main__":
    main()
