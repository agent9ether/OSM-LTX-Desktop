"""Generate the temporary OSM Desktop icon set.

Placeholder branding until the official logo and icon are ready. Renders a
rounded-square app icon with an "osm" wordmark and writes every icon file the
build uses. Run with the backend venv (it has Pillow):

    backend\\.venv\\Scripts\\python.exe scripts\\make-temp-branding.py

Delete this script once the official artwork replaces its output.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESOURCES = ROOT / "resources"
FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/seguibl.ttf"),  # Segoe UI Black
    Path("C:/Windows/Fonts/ariblk.ttf"),  # Arial Black
    Path("C:/Windows/Fonts/arialbd.ttf"),
]
TOP = (14, 116, 144)  # teal
BOTTOM = (30, 16, 64)  # deep violet
ACCENT = (251, 146, 60)  # orange dot


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    raise SystemExit("No bold system font found")


def render(size: int = 1024) -> Image.Image:
    scale = 4  # supersample for smooth edges
    s = size * scale
    gradient = Image.new("RGB", (1, s))
    for y in range(s):
        t = y / (s - 1)
        gradient.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(TOP, BOTTOM)))
    gradient = gradient.resize((s, s))

    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, s - 1, s - 1), radius=round(s * 0.215), fill=255)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    img.paste(gradient, (0, 0), mask)

    draw = ImageDraw.Draw(img)
    font = _font(round(s * 0.31))
    text = "osm"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right - left, bottom - top
    r = s * 0.038
    gap = r * 0.9
    group_w = w + gap + 2 * r  # wordmark plus the accent dot, centred together
    x0 = (s - group_w) / 2
    y0 = (s - h) / 2
    draw.text((x0 - left, y0 - top), text, font=font, fill=(255, 255, 255, 255))

    cx, cy = x0 + w + gap + r, y0 + h - r
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ACCENT + (255,))
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    master = render(1024)
    master.save(RESOURCES / "icon.png")
    icons_dir = RESOURCES / "icons"
    for px in (16, 24, 32, 48, 64, 128, 256, 512, 1024):
        render(px).save(icons_dir / f"{px}x{px}.png")
    master.save(
        RESOURCES / "icon.ico",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    master.save(RESOURCES / "icon.icns")
    render(96).save(ROOT / "public" / "favicon.png")
    print("Wrote icon.png, icon.ico, icon.icns, icons/*.png, public/favicon.png")


if __name__ == "__main__":
    main()
