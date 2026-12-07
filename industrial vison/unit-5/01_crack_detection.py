import cv2, numpy as np
from tkinter import Tk, filedialog
from pathlib import Path

def main():
    Tk().withdraw()
    path = filedialog.askopenfilename(title="Choose a concrete image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
    if not path: return
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2, tileGridSize=(8,8)).apply(gray)
    blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17,17)))
    blackhat = cv2.GaussianBlur(blackhat, (5,5), 0)
    _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    result = img.copy()
    result[mask > 0] = (0,0,255)
    out = Path(path).with_name("crack_detection_result.jpg")
    cv2.imwrite(str(out), result)
    cv2.imwrite(str(out.with_name("crack_mask.png")), mask)
    print("Done! Result:", out)
    cv2.imshow("Crack detection - red marks are candidates", result)
    cv2.waitKey(0); cv2.destroyAllWindows()
if __name__ == "__main__": main()
