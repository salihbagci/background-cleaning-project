# Background Cleaning from Video

Classical computer vision pipeline for estimating a static background from fixed-camera video and replacing moving regions with the estimated background. Uses OpenCV, NumPy and SciPy, not a trained neural network.

## Methods
- Temporal median, mean, statistical mode and running average.
- LAB luminance difference, Gaussian smoothing and thresholding.
- Morphological opening/closing, erosion and feathered alpha blending.

## Run from repository root
```bash
python -m pip install -r requirements.txt
python src/01_extract_frames.py
python src/02_background_methods.py
python src/03_compare.py
python src/04_remove_moving_objects.py
python src/05_compare_before_after.py
```
Input: `data/videos/video1.mp4`. The scripts write sampled frames to `data/frames/`, backgrounds to `outputs/backgrounds/`, cleaned frames to `outputs/cleaned_frames_v2/`, masks to `outputs/masks_v2/` and comparisons to `outputs/comparisons/`. Use a separate working copy when regenerating existing outputs. Statistical mode can be slow and memory intensive. Existing tracked media are preserved; future generated files are ignored. Check source video rights before redistribution.

## Limitations
Static camera and sufficiently visible background assumed. Camera motion, lighting changes and persistent occlusion can produce artifacts. No quantitative ground-truth comparison or real-time performance claim is made.

Author: Salih Bağcı.
