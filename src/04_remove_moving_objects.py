import os, glob
import cv2
import numpy as np
from tqdm import tqdm

FRAMES_DIR = "data/frames"
BG_PATH = "outputs/backgrounds/background_mode.jpg"   # istersen median da deneyebilirsin
OUT_DIR = "outputs/cleaned_frames_v2"
MASK_DIR = "outputs/masks_v2"                         # ayar yapmak için maskeleri de kaydediyoruz

# --- AYARLAR (bunlarla oynayacağız) ---
THRESH = 20            # 18-30 arası: düşük -> daha çok siler, yüksek -> daha az bozar
BLUR = 5               # 3/5/7
MORPH = 5              # 3/5/7
DILATE = 0             # 0/1/2  (çok büyütme -> zemin bozulur)
ERODE = 1              # 0/1/2  (hayaleti azaltır)
FEATHER = 21           # 0 kapalı; 7/11/15 -> yumuşak geçiş (iz azaltır)
USE_INPAINT = False    # ŞİMDİLİK KAPALI (zemini bozuyordu)
# --------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)

bg = cv2.imread(BG_PATH)
if bg is None:
    raise FileNotFoundError(f"Background bulunamadı: {BG_PATH}")

paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))
if not paths:
    raise RuntimeError("Frame yok. Önce 01_extract_frames.py çalıştır.")

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH, MORPH))

def soft_blend(f, b, mask_255):
    """mask_255: 0-255, feather uygulanmışsa yumuşak alpha üretir."""
    alpha = (mask_255.astype(np.float32) / 255.0)[..., None]  # (H,W,1)
    out = (f.astype(np.float32) * (1 - alpha) + b.astype(np.float32) * alpha)
    return out.astype(np.uint8)

for p in tqdm(paths, desc="Cleaning v2"):
    frame = cv2.imread(p)
    if frame is None:
        continue

    h = min(frame.shape[0], bg.shape[0])
    w = min(frame.shape[1], bg.shape[1])
    f = frame[:h, :w]
    b = bg[:h, :w]

    # 1) Renk farkını daha stabil almak için LAB uzayında fark
    f_lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    b_lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)
    diff = cv2.absdiff(f_lab, b_lab)
    diff_gray = diff[:, :, 0]  # L kanalı genelde yeterli
    diff_gray = cv2.GaussianBlur(diff_gray, (BLUR, BLUR), 0)

    # 2) Threshold -> hareket maskesi
    _, mask = cv2.threshold(diff_gray, THRESH, 255, cv2.THRESH_BINARY)

    # 3) Maske temizleme
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    if DILATE > 0:
        mask = cv2.dilate(mask, kernel, iterations=DILATE)
    if ERODE > 0:
        mask = cv2.erode(mask, kernel, iterations=ERODE)

    # 4) Feather (yumuşak geçiş) -> hayaleti azaltır, zemin bozulmasını azaltır
    mask_for_blend = mask
    if FEATHER and FEATHER > 0:
        mask_for_blend = cv2.GaussianBlur(mask, (FEATHER, FEATHER), 0)

    # 5) Doldurma: yumuşak blend
    cleaned = soft_blend(f, b, mask_for_blend)

    # 6) İstersen inpaint (şimdilik kapalı)
    if USE_INPAINT:
        cleaned = cv2.inpaint(cleaned, mask, 3, cv2.INPAINT_TELEA)

    out_name = os.path.basename(p).replace("frame_", "clean_")
    cv2.imwrite(os.path.join(OUT_DIR, out_name), cleaned)

    # debug: maske kaydet
    cv2.imwrite(os.path.join(MASK_DIR, out_name.replace("clean_", "mask_")), mask)

print(f"✅ Temiz frameler: {OUT_DIR}")
print(f"🧪 Maskeler: {MASK_DIR}")

