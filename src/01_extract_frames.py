import cv2
import os

VIDEO_PATH = "data/videos/video1.mp4"
OUT_DIR = "data/frames"

# Ayarlar
EVERY_N_FRAMES = 2      # 1: her frame, 2: iki frame'de bir (23sn için iyi)
MAX_FRAMES = None       # örn 300 yaparsan limitlersin

os.makedirs(OUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError(f"Video açılamadı: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"🎥 Video FPS: {fps:.2f} | Toplam frame: {total}")

idx = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if idx % EVERY_N_FRAMES == 0:
        out_path = os.path.join(OUT_DIR, f"frame_{saved:05d}.jpg")
        cv2.imwrite(out_path, frame)
        saved += 1

        if MAX_FRAMES is not None and saved >= MAX_FRAMES:
            break

    idx += 1

cap.release()
print(f"✅ Kaydedilen frame sayısı: {saved}")
print(f"📁 Klasör: {OUT_DIR}")
