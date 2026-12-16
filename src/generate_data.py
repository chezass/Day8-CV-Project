"""Генерация синтетических учебных изображений для Дня 8."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def main():
    data = Path("data")
    data.mkdir(exist_ok=True)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception:
        font = ImageFont.load_default()

    # Positive
    img = Image.new("RGB", (640, 480), (40, 40, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 60, 280, 140], outline=(0, 255, 0), width=3)
    draw.text((100, 85), "ABC-123", fill=(255, 255, 255), font=font)
    draw.rectangle([350, 200, 540, 280], outline=(255, 0, 0), width=3)
    draw.text((370, 225), "XYZ-999", fill=(255, 255, 255), font=font)
    img.save(data / "sample_001.png")

    # Hard
    img2 = Image.new("RGB", (640, 480), (30, 30, 30))
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle([400, 300, 500, 350], outline=(80, 80, 80), width=2)
    draw2.text((410, 310), "LOW-01", fill=(100, 100, 100), font=font)
    img2.save(data / "sample_hard.png")

    # Empty
    img3 = Image.new("RGB", (640, 480), (50, 50, 50))
    img3.save(data / "sample_empty.png")

    print("Synthetic samples created in data/")

if __name__ == "__main__":
    main()
