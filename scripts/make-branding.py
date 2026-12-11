r"""Build the OSM Desktop icon set from the brand sheet.

Cuts the icon mark out of resources/brand/osm-brand-sheet.webp (the primary
logo's mark), removes the sheet's light background, and writes the
transparent mark the splash uses plus every app icon file the build uses (the
mark on the brand's dark rounded square). Run with the backend venv (it has
Pillow):

    backend\.venv\Scripts\python.exe scripts\make-branding.py
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RESOURCES = ROOT / "resources"
SHEET = RESOURCES / "brand" / "osm-brand-sheet.webp"
MARK_BOX = (185, 190, 495, 495)  # the primary logo's mark on the 1254px sheet
SOLID_FROM = 34  # colour distance from the background that counts as artwork
EDGE_FROM = 6  # below this a background-connected pixel is fully transparent
ICON_BG = (11, 13, 18)  # brand colour #0B0D12


def cut_mark() -> Image.Image:
    """The mark with the sheet's background removed, trimmed to its bounds."""
    src = Image.open(SHEET).convert("RGB").crop(MARK_BOX)
    w, h = src.size
    px = src.load()
    bg = px[2, 2]

    def dist(c: tuple[int, int, int]) -> int:
        return max(abs(c[0] - bg[0]), abs(c[1] - bg[1]), abs(c[2] - bg[2]))

    # Background = light pixels connected to the crop's border. The white play
    # triangle is enclosed by the dark band, so it is not reached and stays.
    outside = [[False] * w for _ in range(h)]
    queue: deque[tuple[int, int]] = deque()
    for x in range(w):
        queue.extend([(x, 0), (x, h - 1)])
    for y in range(h):
        queue.extend([(0, y), (w - 1, y)])
    while queue:
        x, y = queue.popleft()
        if not (0 <= x < w and 0 <= y < h) or outside[y][x] or dist(px[x, y]) >= SOLID_FROM:
            continue
        outside[y][x] = True
        queue.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])

    out = Image.new("RGBA", (w, h))
    opx = out.load()
    for y in range(h):
        for x in range(w):
            c = px[x, y]
            if not outside[y][x]:
                opx[x, y] = (*c, 255)
                continue
            a = min(1.0, max(0.0, (dist(c) - EDGE_FROM) / (SOLID_FROM - EDGE_FROM)))
            if a <= 0:
                opx[x, y] = (0, 0, 0, 0)
                continue
            # Un-mix the light background out of the anti-aliased edge.
            rgb = tuple(max(0, min(255, round((c[i] - (1 - a) * bg[i]) / a))) for i in range(3))
            opx[x, y] = (*rgb, round(a * 255))
    bbox = out.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    return out.crop(bbox) if bbox else out


def render_icon(mark: Image.Image, size: int) -> Image.Image:
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, s - 1, s - 1), radius=round(s * 0.225), fill=(*ICON_BG, 255))
    target = round(s * 0.74)
    ratio = target / max(mark.size)
    m = mark.resize((round(mark.width * ratio), round(mark.height * ratio)), Image.LANCZOS)
    img.alpha_composite(m, ((s - m.width) // 2, (s - m.height) // 2))
    out = img.resize((size, size), Image.LANCZOS)
    return out.filter(ImageFilter.UnsharpMask(radius=1, percent=40, threshold=2)) if size >= 256 else out


def main() -> None:
    mark = cut_mark()
    mark.save(ROOT / "frontend" / "assets" / "brand" / "osm-mark.png")
    master = render_icon(mark, 1024)
    master.save(RESOURCES / "icon.png")
    for px in (16, 24, 32, 48, 64, 128, 256, 512, 1024):
        render_icon(mark, px).save(RESOURCES / "icons" / f"{px}x{px}.png")
    master.save(
        RESOURCES / "icon.ico",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    master.save(RESOURCES / "icon.icns")
    render_icon(mark, 96).save(ROOT / "public" / "favicon.png")
    print("Wrote frontend/assets/brand/osm-mark.png, icon.png, icon.ico, icon.icns, icons/*.png, favicon.png")


if __name__ == "__main__":
    main()
