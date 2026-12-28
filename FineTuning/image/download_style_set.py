"""
Download a small style dataset for the image exercises (slide 10).

    python image/download_style_set.py              # both sets
    python image/download_style_set.py hokusai      # one set

Each set is a folder of 8 pictures in one consistent style, under image/data/:
    vangogh/   oil paintings with DIFFERENT compositions (fields, trees, flowers, people)
    hokusai/   woodblock prints, most with a SIMILAR composition (Mount Fuji over a horizon)

Source: The Metropolitan Museum of Art, Open Access. The works are in the public domain and the
images are released under CC0: https://www.metmuseum.org/about-the-met/policies-and-documents/open-access

The links are fixed image files, not API calls, so a whole class can run this at the same time.
Every picture has its frame or paper margin trimmed, then is cropped to a 512 x 512 square, the size
Stable Diffusion 1.5 works with. Needs only pillow.
"""

import argparse
import io
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

DATA = Path(__file__).parent / "data"
BASE = "https://images.metmuseum.org/CRDImages/"
SIZE = 512
TRIM = 0.06  # part of each side cut off: picture frame, paper margin

# file name -> (image file, title, Met object number)
SETS = {
    "vangogh": {
        "wheat_field": ("ep/web-large/DP-42549-001.jpg", "Wheat Field with Cypresses", 436535),
        "cypresses": ("ep/web-large/DP130999.jpg", "Cypresses", 437980),
        "olive_trees": ("ep/web-large/DT1946.jpg", "Olive Trees", 437998),
        "first_steps": ("ep/web-large/DP124808.jpg", "First Steps, after Millet", 436526),
        "irises": ("ep/web-large/DP346474.jpg", "Irises", 436528),
        "oleanders": ("ep/web-large/DT1494.jpg", "Oleanders", 436530),
        "roses": ("ep/web-large/DP346475.jpg", "Roses", 436534),
        "sunflowers": ("ep/web-large/DP-41223-001.jpg", "Sunflowers", 436524),
    },
    "hokusai": {
        "red_fuji": ("as/web-large/DP141062.jpg", "South Wind, Clear Sky", 36490),
        "storm_below_fuji": ("as/web-large/DP140976.jpg", "Storm below Mount Fuji", 36492),
        "lake_misaka": ("as/web-large/DP140993.jpg", "Reflection in Lake at Misaka", 36495),
        "shichirigahama": ("as/web-large/DP140979.jpg", "Shichirigahama in Sagami Province", 36496),
        "tama_river": ("as/web-large/DP140980.jpg", "Tama River in Musashi Province", 36497),
        "lake_hakone": ("as/web-large/DP140992.jpg", "The Lake at Hakone", 36498),
        "enoshima": ("as/web-large/DP140985.jpg", "Enoshima in Sagami Province", 36503),
        "great_wave": ("as/web-large/DP141063.jpg", "Under the Wave off Kanagawa", 36491),
    },
}


def fetch(url, tries=3):
    for attempt in range(1, tries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == tries:
                raise
            time.sleep(3 * attempt)


def square(image):
    """Trim the frame or margin, then crop the centre to a SIZE x SIZE square."""
    w, h = image.size
    image = image.crop((int(w * TRIM), int(h * TRIM), int(w * (1 - TRIM)), int(h * (1 - TRIM))))
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description="Download a public-domain style dataset for the image exercises")
    parser.add_argument("sets", nargs="*", help=f"which sets: {', '.join(SETS)} (default: all)")
    args = parser.parse_args()
    unknown = [name for name in args.sets if name not in SETS]
    if unknown:
        parser.error(f"unknown set {unknown[0]!r}; choose from {', '.join(SETS)}")

    failed = 0
    for name in args.sets or SETS:
        folder = DATA / name
        folder.mkdir(parents=True, exist_ok=True)
        for stem, (path, title, number) in SETS[name].items():
            target = folder / f"{stem}.jpg"
            if target.exists():
                print(f"  have  {name}/{target.name}")
                continue
            try:
                picture = Image.open(io.BytesIO(fetch(BASE + path))).convert("RGB")
            except OSError as error:
                failed += 1
                print(f"  FAILED {title}: {error}")
                continue
            square(picture).save(target, quality=92)
            print(f"  saved {name}/{target.name:<22} {title} (Met object {number})")
        print(f"{name}: {len(list(folder.glob('*.jpg')))} pictures in {folder}")
    if failed:
        sys.exit(f"{failed} download(s) failed. Run the same command again: finished pictures are kept.")


if __name__ == "__main__":
    main()
