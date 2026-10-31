"""Draw the 1024 px source icon (a bridge between two pillars); `npm run icon` derives the rest."""
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
OUT = Path(__file__).resolve().parent / "src-tauri" / "icons" / "source.png"


def main() -> None:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([40, 40, SIZE - 40, SIZE - 40], radius=220, fill=(28, 74, 158, 255))
    white = (255, 255, 255, 255)
    d.rectangle([250, 380, 330, 760], fill=white)                # left pillar
    d.rectangle([694, 380, 774, 760], fill=white)                # right pillar
    d.arc([250, 260, 774, 760], start=180, end=360, fill=white, width=56)   # span
    d.rectangle([180, 600, 844, 650], fill=white)                # deck
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
