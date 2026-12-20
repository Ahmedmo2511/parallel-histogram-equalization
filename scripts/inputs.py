"""Rebuild the bundled photographic inputs. Run from the project directory."""
from pathlib import Path
import numpy as np
from skimage import data
from PIL import Image

def to_gray(rgb):
    r, g, b = np.asarray(rgb, dtype=np.uint32).transpose(2, 0, 1)
    return Image.fromarray(((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8))

images = Path("images")
images.mkdir(exist_ok=True)
Image.fromarray(data.moon()).save(images / "moon.pgm")
Image.fromarray(data.astronaut()).save(images / "astronaut.png")
to_gray(data.hubble_deep_field()).resize((2048, 1785), Image.Resampling.BILINEAR).save(images / "hubble_2048.pgm")
to_gray(data.coffee()).resize((4096, 2731), Image.Resampling.BILINEAR).save(images / "coffee_4096.pgm")
camera = Image.fromarray(data.camera())
for w, h in [(256, 256), (1024, 1024), (2048, 1537), (4096, 4096), (8000, 8000)]:
    camera.resize((w, h), Image.Resampling.BILINEAR).save(images / f"camera_{w}.pgm")
