import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
from scipy import stats

FRAMES_DIR = "data/frames"
OUT_DIR = "outputs/backgrounds"

# 23sn video için 200-400 frame idealdir (FPS ve EVERY_N_FRAMES'e bağlı)
MAX_USE = 300

os.makedirs(OUT_DIR, exist_ok=True)

paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))
if len(paths) == 0:
    raise RuntimeError("Hiç frame yok. Önce 01_extract_frames.py çalıştır.")

paths = paths[:MAX_USE] if MAX_USE is not None else paths
print(f"🧩 Kullanılacak frame sayısı: {len(paths)}")

frames = []
for p in tqdm(paths, desc="Frames okunuyor"):
    img = cv2.imread(p)
    if img is None:
        continue
    frames.append(img)

frames = np.stack(frames, axis=0)  # (T, H, W, C)
print("Frames shape:", frames.shape)

# 1) Median
median_bg = np.median(frames, axis=0).astype(np.uint8)
cv2.imwrite(os.path.join(OUT_DIR, "background_median.jpg"), median_bg)

# 2) Mean
mean_bg = np.mean(frames, axis=0).astype(np.uint8)
cv2.imwrite(os.path.join(OUT_DIR, "background_mean.jpg"), mean_bg)

# 3) Mode (daha ağır; ama rapor için güzel)
mode_bg = stats.mode(frames, axis=0, keepdims=False).mode.astype(np.uint8)
cv2.imwrite(os.path.join(OUT_DIR, "background_mode.jpg"), mode_bg)

# 4) Running Average (cv2.accumulateWeighted)
acc = frames[0].astype(np.float32)
alpha = 0.02
for i in tqdm(range(1, frames.shape[0]), desc="Running average"):
    cv2.accumulateWeighted(frames[i].astype(np.float32), acc, alpha)

runavg_bg = cv2.convertScaleAbs(acc)
cv2.imwrite(os.path.join(OUT_DIR, "background_runavg.jpg"), runavg_bg)

print(f"✅ Background çıktıları hazır: {OUT_DIR}")
print(" - background_median.jpg")
print(" - background_mean.jpg")
print(" - background_mode.jpg")
print(" - background_runavg.jpg")
