# Single-image surface anomaly highlighting (not a trained defect classifier).
import cv2, numpy as np
from tkinter import Tk, filedialog
from pathlib import Path

def main():
    Tk().withdraw()
    path = filedialog.askopenfilename(title="Choose a metal/surface image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")])
    if not path: return
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, ( nine:=9, nine), 0)
    # Local contrast difference highlights texture/brightness irregularities.
    local = cv2.medianBlur(gray,  nine)
    diff = cv2.absdiff(gray, local)
    diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    result = img.copy()
    result[mask > 0] = (0,0,255)
    out = Path(path).with_name("surface_defect_candidates.jpg")
    cv2.imwrite(str(out), result)
    cv2.imwrite(str(out.with_name("surface_candidate_mask.png")), mask)
    print("Done! Candidate regions highlighted:", out)
    print("Note: this highlights irregularities; trained classification needs labelled images.")
    cv2.imshow("Surface anomaly candidates", result)
    cv2.waitKey(0); cv2.destroyAllWindows()
if __name__ == "__main__": main()
