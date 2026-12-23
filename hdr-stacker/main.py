from pathlib import Path
import cv2
import numpy as np

folder = Path(__file__).parent

SHADOWS = 0.55     # how much of the big light/dark difference is kept (lower = flatter, more HDR)
DETAIL = 1.35      # local texture (1 = unchanged)
COLOR = 1.20       # color strength (1 = unchanged)
BRIGHTNESS = 0.80  # where the brightest areas land (0 to 1)


def guided_blur(x, radius, eps):
    """Blur that keeps strong edges, so there are no glowing halos."""
    def box(v):
        return cv2.boxFilter(v, -1, (2 * radius + 1, 2 * radius + 1))
    mean = box(x)
    var = box(x * x) - mean * mean
    k = var / (var + eps)
    return box(k) * x + box(mean - k * mean)


# 1. Load every photo, darkest first
images = []
for path in sorted((folder / "photos").glob("*")):
    if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit("Could not open " + path.name)
        images.append(image)
if len(images) < 2:
    raise SystemExit("Put at least 2 photos in the photos folder")
if len({i.shape for i in images}) > 1:
    raise SystemExit("All photos must be the same size")
images.sort(key=lambda i: i.mean())
cv2.createAlignMTB().process(images, images)

# 2. Turn pixel values back into amounts of light (undo the camera's gamma)
linear = [(i.astype(np.float32) / 255) ** 2.2 for i in images]

# 3. Work out how much more light each photo got than the darkest one
exposure = [1.0]
for n in range(1, len(images)):
    a, b = images[n - 1], images[n]
    ok = (a > 20) & (a < 235) & (b > 20) & (b < 235)
    ratio = np.median(linear[n][ok] / linear[n - 1][ok]) if ok.any() else 2.0
    exposure.append(exposure[-1] * float(ratio))

# 4. Merge: each pixel trusts the photos where it is not too dark or too bright
total = np.zeros_like(linear[0])
weights = np.zeros(linear[0].shape[:2], np.float32)
for n, (image, light, t) in enumerate(zip(images, linear, exposure)):
    v = image.astype(np.float32) / 255
    w = np.clip(1 - (2 * v.max(axis=2) - 1) ** 8, 0, 1)
    if n == 0:  # darkest photo is the backup for very bright spots
        w = np.where(v.max(axis=2) > 0.5, 1.0, w)  # even if clipped, it is our best guess
    if n == len(images) - 1:  # brightest is the backup for very dark spots
        w = np.where(v.max(axis=2) < 0.5, 1.0, w)
    w = w.astype(np.float32) + 1e-6
    total += light / t * w[:, :, None]
    weights += w
hdr = total / weights[:, :, None]

# 5. Tone map: squeeze the big light differences, keep the small details
lum = hdr @ np.array([0.07, 0.72, 0.21], np.float32)
log_lum = np.log10(lum + 1e-6)
radius = max(lum.shape) // 60
base = guided_blur(log_lum, radius, 0.12)
detail = log_lum - base
low, high = np.percentile(base, [1, 99.5])
squeeze = min(1.0, SHADOWS * 3.0 / (high - low))
new_log = (base - high) * squeeze + detail * DETAIL + np.log10(BRIGHTNESS ** 2.2)
new_lum = 10 ** new_log

# 6. Put the color back and convert to a normal image
color = np.clip(hdr / (lum[:, :, None] + 1e-6), 0, 8) ** (0.9 * COLOR)
out = color * new_lum[:, :, None]
# roll off bright areas smoothly so they don't clip to white
knee = 0.6
peak = out.max(axis=2, keepdims=True)
soft = np.where(peak > knee, knee + (1 - knee) * (1 - np.exp(-(peak - knee) / (1 - knee))), peak)
out = out * soft / (peak + 1e-6)
out = np.clip(out, 0, 1) ** (1 / 2.2)

# 7. If the picture is dim overall, lift the midtones a little
middle = float(np.median(out.max(axis=2)))
out = out ** float(np.clip(np.log(0.44) / np.log(middle), 0.85, 1.0))

# 8. Set the black point so the picture doesn't look washed out
black = 0.9 * float(np.percentile(out.min(axis=2), 1))
out = np.clip((out - black) / (1 - black), 0, 1)

cv2.imwrite(str(folder / "result.jpg"), (out * 255 + 0.5).astype(np.uint8))
print("Saved result.jpg")