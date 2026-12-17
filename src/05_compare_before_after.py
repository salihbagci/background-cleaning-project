import os
import cv2
import numpy as np

FRAME_BEFORE = "data/frames/frame_00010.jpg"
FRAME_AFTER  = "outputs/cleaned_frames_v2/clean_00010.jpg"
OUT_PATH = "outputs/comparisons/before_after.jpg"

os.makedirs("outputs/comparisons", exist_ok=True)

before = cv2.imread(FRAME_BEFORE)
after  = cv2.imread(FRAME_AFTER)

if before is None or after is None:
    raise FileNotFoundError("before/after frame bulunamadı. Önce 04_remove_moving_objects.py çalıştır.")

h = min(before.shape[0], after.shape[0])
w = min(before.shape[1], after.shape[1])
before = before[:h, :w]
after  = after[:h, :w]

side = np.hstack([before, after])
cv2.imwrite(OUT_PATH, side)
print("✅ Kaydedildi:", OUT_PATH)
