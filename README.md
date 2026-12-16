# День 8 · CV-мини-проект  
Выполнено. Липская Е.Ю., Абдуллаев Р.И.

Изображение → детекция → OCR → структурированный JSON-отчёт.

## Структура

```
day8-cv-project/
├── data/                  # входные изображения
├── weights/               # detector.pt (опционально)
├── src/
│   ├── pipeline.py        # основной пайплайн
│   └── generate_data.py   # синтетические примеры
├── output/                # JSON + визуализации
├── reports/
│   ├── metrics.csv
│   └── errors.md
├── requirements.txt
└── README.md
```

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> Для OCR установите Tesseract и языковые данные.  
> Для реальной детекции положите веса в `weights/detector.pt`.

## Запуск

```powershell
# Сгенерировать синтетические примеры
python src\generate_data.py

# Запустить пайплайн
python src\pipeline.py
```

Результаты появятся в `output/`:
- `sample_001.json` — структурированный ответ
- `sample_001_vis.png` — визуализация рамок
- `summary.json` — сводка по всем изображениям

## Контракт результата

```json
{
  "image_id": "sample_001",
  "status": "ok",
  "objects": [
    {
      "class_name": "label",
      "bbox_xyxy": [80, 60, 280, 140],
      "detector_confidence": 0.85,
      "text": "ABC-123",
      "ocr_status": "recognized"
    }
  ],
  "model_version": "synthetic-fallback"
}
```

Статусы: `ok` / `no_objects` / `error`.

## Ограничения

- Без `weights/detector.pt` используется простой контурный fallback.
- Без Tesseract OCR возвращает пустую строку.
- Синтетические данные, маленький объём.
- Не использовать частные/биометрические изображения.
