from pathlib import Path
import cv2  # OpenCV

folder = Path(__file__).parent  # the folder this script is in
names = ["landscape_under.jpg", "landscape.jpg", "landscape_over.jpg"]

for name in names:
    image = cv2.imread(str(folder / name))  # read the photo as a grid of numbers

    if image is None:  # OpenCV gives None if it can't read the file
        print("Could not open", name)
        continue

    print(name, image.shape)  # (height, width, color channels)
    print(image[0, 0])
    small = cv2.resize(image, None, fx=0.35, fy=0.35)  # quarter size, to fit the screen
    cv2.imshow(name, small)  # open a window

cv2.waitKey(0)  # wait until you press a key
cv2.destroyAllWindows()