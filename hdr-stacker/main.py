from pathlib import Path
import sys
import cv2

from hdr import merge

folder = Path(__file__).parent


def load_photos():
    """Load every photo in the photos folder, darkest first."""
    images = []
    for path in sorted((folder / "photos").glob("*")):
        if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
            image = cv2.imread(str(path))
            if image is None:
                raise SystemExit("Could not open " + path.name)
            images.append(image)
    if len(images) < 3:
        raise SystemExit("Put 3 or more photos in the photos folder")
    if len({i.shape for i in images}) > 1:
        raise SystemExit("All photos must be the same size")
    return sorted(images, key=lambda i: i.mean())


def pick_boxes(image):
    """Let the user drag boxes around moving things. Boxes are fractions of the picture."""
    h, w = image.shape[:2]
    scale = min(1.0, 1200 / w, 800 / h)
    small = cv2.resize(image, None, fx=scale, fy=scale)
    print("Drag a box, press Enter. Repeat for more. Press Esc when done.")
    boxes = cv2.selectROIs("Box the things that should be sharp", small)
    cv2.destroyAllWindows()
    sh, sw = small.shape[:2]
    return [(x / sw, y / sh, bw / sw, bh / sh) for x, y, bw, bh in boxes]


if __name__ == "__main__":
    images = load_photos()
    boxes = []
    if "--sharp" in sys.argv:
        # line the photos up first, so the boxes are drawn in the right place
        cv2.createAlignMTB().process(images, images)
        boxes = pick_boxes(images[len(images) // 2])
    cv2.imwrite(str(folder / "result.jpg"), merge(images, boxes), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Merged {len(images)} photos -> result.jpg")
