import os
import cv2
import numpy as np

FRAME_PATH = "data/frames/frame_00010.jpg"  # istersen değiştir
BG_PATH = "outputs/backgrounds/background_median.jpg"  # mean/mode/runavg ile değiştir

OUT_DIR = "outputs/comparisons"
OUT_PATH = os.path.join(OUT_DIR, "compare_frame_vs_bg.jpg")

os.makedirs(OUT_DIR, exist_ok=True)

frame = cv2.imread(FRAME_PATH)
bg = cv2.imread(BG_PATH)

if frame is None:
    raise FileNotFoundError(f"Frame bulunamadı: {FRAME_PATH}")
if bg is None:
    raise FileNotFoundError(f"Background bulunamadı: {BG_PATH}")

h = min(frame.shape[0], bg.shape[0])
w = min(frame.shape[1], bg.shape[1])
frame = frame[:h, :w]
bg = bg[:h, :w]

side_by_side = np.hstack([frame, bg])
cv2.imwrite(OUT_PATH, side_by_side)

print("✅ Kaydedildi:", OUT_PATH)
