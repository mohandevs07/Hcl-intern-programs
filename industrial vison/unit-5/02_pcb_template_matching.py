"""PCB inspection by aligning a tested board to a defect-free template."""
import argparse, cv2, numpy as np
from pathlib import Path

def inspect(template_path, test_path, out_path, threshold=35):
    template = cv2.imread(str(template_path))
    test = cv2.imread(str(test_path))
    if template is None or test is None:
        raise FileNotFoundError("Could not read template or test image.")
    if template.shape[:2] != test.shape[:2]:
        test = cv2.resize(test, (template.shape[1], template.shape[0]))
    ref = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    moving = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    # ECC alignment helps compensate for small translation/rotation differences.
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        cv2.findTransformECC(ref, moving, warp, cv2.MOTION_EUCLIDEAN, criteria)
        aligned = cv2.warpAffine(test, warp, (template.shape[1], template.shape[0]),
                                 flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        aligned = test.copy()

    diff = cv2.absdiff(template, aligned)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    diff_gray = cv2.GaussianBlur(diff_gray, (5, 5), 0)
    _, mask = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = aligned.copy()
    count = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area >= 8:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 0, 255), 2)
            count += 1
    cv2.imwrite(str(out_path), annotated)
    cv2.imwrite(str(Path(out_path).with_name(Path(out_path).stem + "_difference.png")), mask)
    print(f"Potential differing regions: {count}")
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--template", required=True, help="Known-good PCB image")
    p.add_argument("--test", required=True, help="PCB image to inspect")
    p.add_argument("--out", default="outputs/pcb_result.jpg")
    p.add_argument("--threshold", type=int, default=35)
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    inspect(a.template, a.test, a.out, a.threshold)
