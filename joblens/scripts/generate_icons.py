"""Generate crisp PNG icons (16, 48, 128px) for the JobLens Chrome Extension."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def generate_icons(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for size in (16, 48, 128):
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        pad = max(1, size // 16)
        radius = max(3, size // 5)
        draw.rounded_rectangle(
            [pad, pad, size - pad - 1, size - pad - 1],
            radius=radius,
            fill=(15, 23, 42, 255),
            outline=(56, 189, 248, 255),
            width=max(1, size // 24),
        )

        # Draw stylized magnifying glass + vector node glyph
        cx = int(size * 0.44)
        cy = int(size * 0.44)
        r = max(3, int(size * 0.22))
        stroke = max(1, size // 14)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(56, 189, 248, 255), width=stroke)
        # Handle
        hx0 = int(cx + r * 0.72)
        hy0 = int(cy + r * 0.72)
        hx1 = int(size * 0.78)
        hy1 = int(size * 0.78)
        draw.line([hx0, hy0, hx1, hy1], fill=(52, 211, 153, 255), width=max(2, stroke))

        # Inner highlight dot
        dot_r = max(1, size // 18)
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(52, 211, 153, 255))

        img.save(out_dir / f"icon{size}.png")


if __name__ == "__main__":
    generate_icons(Path(__file__).resolve().parent.parent / "extension" / "icons")
    print("Generated extension icons in extension/icons/")
