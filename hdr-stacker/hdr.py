"""The HDR engine. The command line (main.py) and the website both use this file."""
import cv2
import numpy as np

MAX_PIXELS = 12_000_000  # bigger photos are shrunk on the website


def keep_sharp(images, boxes):
    """Inside each box, copy the darkest (fastest) photo into all the others."""
    h, w = images[0].shape[:2]
    mask = np.zeros((h, w), np.float32)
    for x, y, bw, bh in boxes:
        center = (int((x + bw / 2) * w), int((y + bh / 2) * h))
        cv2.ellipse(mask, center, (int(bw * w / 2), int(bh * h / 2)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(h, w) / 300)[:, :, None]
    area = mask[:, :, 0] > 0.01
    result = [images[0]]
    for other in images[1:]:
        # brighten or darken the sharp photo to match this one, one color at a time
        patch = np.zeros_like(other)
        for c in range(3):
            source = images[0][:, :, c]
            table = np.zeros(256, np.float32)
            for v in range(256):
                same = other[:, :, c][area & (source == v)]
                table[v] = np.median(same) if same.size else (table[v - 1] if v else 0)
            patch[:, :, c] = cv2.LUT(source, np.maximum.accumulate(table).astype(np.uint8))
        result.append((other * (1 - mask) + patch * mask + 0.5).astype(np.uint8))
    return result


def fuse(images):
    """Blend the photos, trusting each one only where it is well exposed."""
    weights = []
    for n, image in enumerate(images):
        v = image.astype(np.float32) / 255
        gray = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
        good = np.exp(-((gray - 0.45) ** 2) / (2 * 0.2 ** 2))  # not too dark or bright
        good *= np.clip((0.98 - gray) / 0.10, 0, 1)  # ignore blown-out pixels
        good *= 0.5 + v.max(axis=2) - v.min(axis=2)  # prefer colorful pixels
        if n == 0:  # the darkest photo is the backup for very bright places
            good += 0.02 * np.clip((gray - 0.4) / 0.3, 0, 1)
        if n == len(images) - 1:  # the brightest is the backup for very dark places
            good += 0.02 * np.clip((0.4 - gray) / 0.3, 0, 1)
        weights.append(good.astype(np.float32) + 1e-6)
    total = sum(weights)
    weights = [w / total for w in weights]

    # Blend at many scales (big shapes and small details), so there are no seams
    levels = int(np.log2(min(images[0].shape[:2]))) - 3
    blended = None
    for image, weight in zip(images, weights):
        pic = [image.astype(np.float32) / 255]
        wei = [weight]
        for _ in range(levels):
            pic.append(cv2.pyrDown(pic[-1]))
            wei.append(cv2.pyrDown(wei[-1]))
        layers = [pic[i] - cv2.pyrUp(pic[i + 1], dstsize=pic[i].shape[1::-1]) for i in range(levels)]
        layers.append(pic[-1])
        layers = [layer * w[:, :, None] for layer, w in zip(layers, wei)]
        blended = layers if blended is None else [a + b for a, b in zip(blended, layers)]
    out = blended[-1]
    for layer in reversed(blended[:-1]):
        out = cv2.pyrUp(out, dstsize=layer.shape[1::-1]) + layer
    return np.clip(out, 0, 1).astype(np.float32)


def soft_blur(image, sigma):
    """A very wide blur, done on a shrunken copy because that is much faster."""
    step = int(sigma // 4)
    if step < 2:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    h, w = image.shape
    small = cv2.resize(image, (w // step, h // step), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / step)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def finish(merged):
    """Gentle automatic adjustments, based on what the merged picture looks like."""
    L, a, b = cv2.split(cv2.cvtColor(merged, cv2.COLOR_BGR2LAB))
    L = L / 100
    size = max(L.shape)

    black = min(float(np.percentile(L, 0.5)), 0.08)
    white = max(float(np.percentile(L, 99.8)), 0.90)
    L = np.clip((L - black) / (white - black), 0, 1)

    # lift shadows only as much as the scene needs
    lift = float(np.clip((0.35 - np.percentile(L, 40)) * 0.6, 0, 0.18))
    L = L + lift * np.sqrt(L) * (1 - L) ** 3

    # soft depth, without harsh edges
    L = L + 0.20 * (L - soft_blur(L, size / 60))

    # roll off the highlights so bright areas stay creamy
    knee = 0.75
    L = np.where(L > knee, knee + 0.21 * (1 - np.exp(-(L - knee) / 0.21)), L)
    L = np.clip(L, 0, 1).astype(np.float32)

    chroma = np.sqrt(a * a + b * b)
    boost = float(np.clip((30 - chroma.mean()) / 80, 0.05, 0.30))
    gain = (1 + boost * np.clip(1 - chroma / 60, 0, 1)).astype(np.float32)
    out = cv2.cvtColor(cv2.merge([L * 100, a * gain, b * gain]), cv2.COLOR_LAB2BGR)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def merge(images, boxes=()):
    """Align 3 or more photos of the same size and merge them into one."""
    if len(images) < 3:
        raise ValueError("Choose 3 or more photos")
    if len({i.shape for i in images}) > 1:
        raise ValueError("All photos must be the same size")
    images = sorted(images, key=lambda i: i.mean())  # darkest first
    cv2.createAlignMTB().process(images, images)
    if boxes:
        images = keep_sharp(images, boxes)
    return finish(fuse(images))


def shrink(image):
    """Make a photo small enough to fit in the browser's memory."""
    h, w = image.shape[:2]
    scale = (MAX_PIXELS / (h * w)) ** 0.5
    if scale >= 1:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def merge_files(files):
    """For the website: take the uploaded files as bytes, give back a JPEG as bytes."""
    images = []
    for data in files:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("One of the files is not a photo I can open")
        images.append(shrink(image))
    ok, jpeg = cv2.imencode(".jpg", merge(images), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return jpeg.tobytes()
