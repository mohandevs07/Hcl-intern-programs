# Single-image PCB screening. True template matching requires TWO images:
# a known-good reference PCB and the PCB being tested.
import cv2, numpy as np
from tkinter import Tk, filedialog
from pathlib import Path

def main():
    Tk().withdraw()
    path = filedialog.askopenfilename(title="Choose one PCB image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
    if not path: return
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)
    # Highlight unusual connected regions as visual candidates; not a
    # good-board-vs-test-board comparison.
    mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = img.copy()
    count = 0
    for c in contours:
        area = cv2.contourArea(c)
        if 20 <= area <= 5000:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(result,(x,y),(x+w,y+h),(0,0,255),2)
            count += 1
    out = Path(path).with_name("pcb_single_image_result.jpg")
    cv2.imwrite(str(out), result)
    print(f"Done! Marked {count} visual candidate regions:", out)
    print("Note: for actual PCB template matching, use a defect-free reference image too.")
    cv2.imshow("PCB visual screening candidates", result)
    cv2.waitKey(0); cv2.destroyAllWindows()
if __name__ == "__main__": main()
