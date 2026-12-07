"""Basic X-ray weld inspection workflow: enhancement, candidate indication marking."""
import argparse, cv2, numpy as np
from pathlib import Path

def inspect(image_path, out_path, min_area=12):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(image_path)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    gray8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Workflow: normalize -> denoise -> local contrast -> edge/threshold candidates.
    denoised = cv2.fastNlMeansDenoising(gray8, None, h=10, templateWindowSize=7,
                                        searchWindowSize=21)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    edges = cv2.Canny(enhanced, 35, 110)
    _, dark = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    candidates = cv2.bitwise_or(edges, dark)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN,
                                  np.ones((3, 3), np.uint8))
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE,
                                  np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    found = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 0, 255), 2)
        found += 1
    cv2.imwrite(str(out_path), annotated)
    cv2.imwrite(str(Path(out_path).with_name(Path(out_path).stem + "_candidates.png")), candidates)
    print(f"Candidate regions marked: {found}")
    print("This is a screening aid only; radiographic acceptance requires qualified NDT personnel.")
    print("Saved:", out_path)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="X-ray weld image")
    p.add_argument("--out", default="outputs/weld_inspection.jpg")
    p.add_argument("--min-area", type=float, default=12)
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    inspect(a.image, a.out, a.min_area)
