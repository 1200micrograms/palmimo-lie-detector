# 出典

`models/impressions.json`（顔の印象の点数を計算する係数）は、次のデータセットから学習した。
データセットのライセンスは CC BY-NC-SA 4.0 なので、この係数も同じ条件（非営利・出典表示・同じ条件で公開）で扱う。

- Peterson, J. C., Uddenberg, S., Griffiths, T. L., Todorov, A., & Suchow, J. W. (2022).
  Deep models of superficial face judgments. *PNAS*, 119(17), e2115228119.
  データ: https://github.com/jcpeterson/omi

印象の点数は、見る側が顔から受ける印象（偏りを含む）を予測したものであり、本人の性格や能力とは関係がない。

`models/face_landmarker.task` は Google の MediaPipe の配布物（Apache-2.0）。
