import cv2, numpy as np
from tkinter import Tk, filedialog
from pathlib import Path

def main():
    Tk().withdraw()
    path = filedialog.askopenfilename(title="Choose a weld X-ray image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if not path: return
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None: raise ValueError("Could not read image.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.normalize(gray,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    denoised = cv2.fastNlMeansDenoising(gray,None,h=10)
    enhanced = cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(denoised)
    edges = cv2.Canny(enhanced,40,120)
    _, dark = cv2.threshold(enhanced,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    mask = cv2.bitwise_or(edges,dark)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result = cv2.cvtColor(enhanced,cv2.COLOR_GRAY2BGR)
    for c in contours:
        if cv2.contourArea(c) >= 12:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(result,(x,y),(x+w,y+h),(0,0,255),2)
    out = Path(path).with_name("weld_inspection_candidates.jpg")
    cv2.imwrite(str(out), result)
    cv2.imwrite(str(out.with_name("weld_candidate_mask.png")), mask)
    print("Done! Candidate regions marked:", out)
    print("Screening aid only; weld acceptance requires qualified NDT inspection.")
    cv2.imshow("Weld inspection candidates", result)
    cv2.waitKey(0); cv2.destroyAllWindows()
if __name__ == "__main__": main()
