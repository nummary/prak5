from PIL import Image, ImageEnhance

def brightness(input_path, output_path, brightness_factor=0.5):
    """
    brightness_factor:
    < 1.0 — уменьшает яркость
    = 1.0 — без изменений
    > 1.0 — увеличивает яркость
    """
    img = Image.open(input_path).convert("RGB")
    enhancer = ImageEnhance.Brightness(img)
    img_bright = enhancer.enhance(brightness_factor)
    img_bright.save(output_path)

def jpeg_compress(input_path, output_path, quality=30):
    """
    quality: от 1 (сильно сжато) до 95 (почти без потерь)
    """
    img = Image.open(input_path).convert("RGB")
    img.save(output_path, format="JPEG", quality=quality)
