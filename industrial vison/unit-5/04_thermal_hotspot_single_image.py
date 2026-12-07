import cv2, numpy as np
from tkinter import Tk, filedialog
from pathlib import Path

def main():
    Tk().withdraw()
    path = filedialog.askopenfilename(title="Choose a thermal image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    if not path: return
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None: raise ValueError("Could not read image.")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    values = gray.astype(np.float32)
    threshold = np.percentile(values, 99)
    mask = (values >= threshold).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    heat = cv2.applyColorMap(cv2.normalize(gray,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),
                             cv2.COLORMAP_INFERNO)
    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) >= 4:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(heat,(x,y),(x+w,y+h),(0,255,0),2)
    out = Path(path).with_name("thermal_hotspot_result.jpg")
    cv2.imwrite(str(out), heat)
    print("Done! Relative bright hotspots marked:", out)
    print("Important: image brightness is not calibrated temperature in Celsius.")
    cv2.imshow("Thermal hotspot candidates", heat)
    cv2.waitKey(0); cv2.destroyAllWindows()
if __name__ == "__main__": main()
