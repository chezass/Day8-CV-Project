"""
День 8 · CV-мини-проект
Изображение → детекция → OCR → структурированный JSON.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
OUTPUT = ROOT / "output"
REPORTS = ROOT / "reports"
OUTPUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

MODEL_PATH = WEIGHTS / "detector.pt"
CONFIDENCE = 0.25
OCR_LANG = "eng"  # rus+eng если установлен Tesseract с русским


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def process_image(path: Path, detector=None) -> dict:
    """Чистая функция: изображение → структурированный результат."""
    image = cv2.imread(str(path))
    if image is None:
        return {
            "image_id": path.stem,
            "status": "error",
            "objects": [],
            "error": f"Изображение не прочитано: {path}",
            "model_version": "none",
        }

    height, width = image.shape[:2]
    objects = []

    # Fallback: если нет YOLO, используем простой цветной детектор прямоугольников (демо)
    if detector is None:
        # Простой детектор по ярким контурам для синтетики
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 40 or h < 20:
                continue
            x1, y1, x2, y2 = x, y, x + w, y + h
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = image[y1:y2, x1:x2]
            text = _ocr_crop(crop)
            objects.append(
                {
                    "class_name": "label",
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "detector_confidence": 0.85,
                    "text": text,
                    "ocr_status": "recognized" if text else "empty",
                }
            )
    else:
        results = detector.predict(image, conf=CONFIDENCE, verbose=False)
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = image[y1:y2, x1:x2]
                text = _ocr_crop(crop)
                class_id = int(box.cls[0])
                objects.append(
                    {
                        "class_name": result.names[class_id],
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "detector_confidence": float(box.conf[0]),
                        "text": text,
                        "ocr_status": "recognized" if text else "empty",
                    }
                )

    return {
        "image_id": path.stem,
        "status": "ok" if objects else "no_objects",
        "objects": objects,
        "model_version": MODEL_PATH.name if MODEL_PATH.exists() else "synthetic-fallback",
    }


def _ocr_crop(crop) -> str:
    try:
        import pytesseract

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, lang=OCR_LANG, config="--psm 6").strip()
        return text
    except Exception:
        # Fallback: если Tesseract нет, возвращаем пустую строку или эвристику
        return ""


def visualize(image_path: Path, result: dict, out_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        return
    for obj in result.get("objects", []):
        x1, y1, x2, y2 = obj["bbox_xyxy"]
        conf = obj["detector_confidence"]
        label = f"{obj['class_name']} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
    cv2.imwrite(str(out_path), image)


def run_demo():
    print("=== Day 8 CV pipeline demo ===")
    samples = list(DATA.glob("*.png"))
    if not samples:
        print("Нет изображений в data/. Запустите generate_data.py")
        return

    detector = None
    if MODEL_PATH.exists():
        try:
            from ultralytics import YOLO

            detector = YOLO(str(MODEL_PATH))
            print(f"Loaded detector: {MODEL_PATH}")
        except ImportError:
            print("ultralytics не установлен — используем fallback-детектор")
    else:
        print("weights/detector.pt не найден — используем синтетический fallback")

    all_results = []
    t0 = time.perf_counter()
    for path in sorted(samples):
        res = process_image(path, detector=detector)
        all_results.append(res)
        out_json = OUTPUT / f"{path.stem}.json"
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        vis_path = OUTPUT / f"{path.stem}_vis.png"
        visualize(path, res, vis_path)
        print(f"{path.name}: status={res['status']}, objects={len(res['objects'])}")

    elapsed = time.perf_counter() - t0
    print(f"\nProcessed {len(samples)} images in {elapsed:.2f}s")

    # Сохраняем сводку
    summary = {
        "n_images": len(samples),
        "elapsed_sec": round(elapsed, 3),
        "results": all_results,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Summary: {OUTPUT / 'summary.json'}")


if __name__ == "__main__":
    run_demo()
