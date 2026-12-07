"""Train/evaluate a HOG + SVM surface-defect classifier on class-folder images."""
import argparse, cv2, numpy as np, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from skimage.feature import hog

IMG_SIZE = (200, 200)

def feature(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.resize(gray, IMG_SIZE)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys")

def load_dataset(root):
    X, y = [], []
    root = Path(root)
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in class_dir.rglob("*"):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            img = cv2.imread(str(path))
            if img is not None:
                X.append(feature(img))
                y.append(class_dir.name)
    if not X:
        raise RuntimeError("No images found. Expected data/NEU-CLS/<class-name>/*.jpg")
    return np.asarray(X), np.asarray(y)

def train(data_dir, model_path):
    X, y = load_dataset(data_dir)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = SVC(kernel="linear", probability=True, class_weight="balanced")
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    print("Accuracy:", round(accuracy_score(yte, pred), 4))
    print(classification_report(yte, pred))
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print("Model saved:", model_path)

def predict(model_path, image_path):
    model = joblib.load(model_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    probs = model.predict_proba([feature(img)])[0]
    order = np.argsort(probs)[::-1]
    for i in order[:3]:
        print(f"{model.classes_[i]}: {probs[i]:.3f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/NEU-CLS")
    t.add_argument("--model", default="models/surface_svm.joblib")
    q = sub.add_parser("predict")
    q.add_argument("--model", default="models/surface_svm.joblib")
    q.add_argument("--image", required=True)
    a = p.parse_args()
    if a.mode == "train":
        train(a.data, a.model)
    else:
        predict(a.model, a.image)
