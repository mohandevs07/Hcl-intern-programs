"""Hotspot candidate detection in a thermal image (relative-intensity method)."""
import argparse, cv2, numpy as np
from pathlib import Path

def analyze(image_path, out_path, percentile=99.0):
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(image_path)
    # Supports grayscale thermal images and colourized thermal JPEGs.
    if raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw
    values = gray.astype(np.float32)
    # Use robust percentile threshold to find unusually bright regions.
    cutoff = np.percentile(values, percentile)
    mask = (values >= cutoff).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    base = cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(base, cv2.COLORMAP_INFERNO)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < 5:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(heat, (x, y), (x+w, y+h), (0, 255, 0), 2)
        region = values[y:y+h, x:x+w]
        cv2.putText(heat, f"max={region.max():.0f}", (x, max(15, y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    cv2.imwrite(str(out_path), heat)
    cv2.imwrite(str(Path(out_path).with_name(Path(out_path).stem + "_hotspot_mask.png")), mask)
    print(f"Relative hotspot threshold (pixel intensity): {cutoff:.2f}")
    print("Note: this is relative brightness, NOT calibrated temperature in °C.")
    print("Saved:", out_path)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="outputs/thermal_hotspots.jpg")
    p.add_argument("--percentile", type=float, default=99.0)
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    analyze(a.image, a.out, a.percentile)
