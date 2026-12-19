"""
Prepare transparent RGBA sprite PNGs for Grandpa Bor'i from generated illustrations.
Uses border flood-fill with soft RGB-distance edge feathering so interior creams/whites
(like the ghutra and beard!) stay completely intact.
"""
from collections import deque
from pathlib import Path
import shutil
from PIL import Image

ARTIFACT_DIR = Path(r"C:\Users\amrma\.gemini\antigravity\brain\bca539af-8759-4aeb-9009-a8b0cd7df0b5")
OUT_DIR = Path(__file__).resolve().parent / "static" / "sprites"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_latest(pattern: str) -> Path | None:
    matches = sorted(ARTIFACT_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def rgb_dist(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return (dr * dr + dg * dg + db * db) ** 0.5


def remove_bg_floodfill(src: Path, dst: Path, hard_tol: float = 34.0, soft_tol: float = 54.0, max_size: int = 720):
    img = Image.open(src).convert("RGBA")
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    w, h = img.size
    px = img.load()

    # Sample background color from median of 4 corners
    corners = [px[0, 0][:3], px[w - 1, 0][:3], px[0, h - 1][:3], px[w - 1, h - 1][:3]]
    bg = tuple(sorted(c[i] for c in corners)[1] for i in range(3))

    visited = bytearray(w * h)
    q = deque()

    def try_seed(x, y):
        idx = y * w + x
        if visited[idx]:
            return
        if rgb_dist(px[x, y][:3], bg) <= soft_tol:
            visited[idx] = 1
            q.append((x, y))

    for x in range(w):
        try_seed(x, 0)
        try_seed(x, h - 1)
    for y in range(h):
        try_seed(0, y)
        try_seed(w - 1, y)

    while q:
        x, y = q.popleft()
        d = rgb_dist(px[x, y][:3], bg)
        if d <= hard_tol:
            px[x, y] = (px[x, y][0], px[x, y][1], px[x, y][2], 0)
        else:
            alpha = int(255 * (d - hard_tol) / max(1.0, (soft_tol - hard_tol)))
            alpha = max(0, min(255, alpha))
            px[x, y] = (px[x, y][0], px[x, y][1], px[x, y][2], min(px[x, y][3], alpha))

        # Only propagate across pixels close to bg so we don't leak into character
        if d <= soft_tol * 0.96:
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    nidx = ny * w + nx
                    if not visited[nidx] and rgb_dist(px[nx, ny][:3], bg) <= soft_tol:
                        visited[nidx] = 1
                        q.append((nx, ny))

    # Gentle feathering pass for 1px halo cleanup next to fully transparent pixels
    alpha_snap = [[px[x, y][3] for x in range(w)] for y in range(h)]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            a = alpha_snap[y][x]
            if a == 255:
                d = rgb_dist(px[x, y][:3], bg)
                if d < soft_tol * 1.15:
                    if (alpha_snap[y - 1][x] == 0 or alpha_snap[y + 1][x] == 0 or
                            alpha_snap[y][x - 1] == 0 or alpha_snap[y][x + 1] == 0):
                        px[x, y] = (px[x, y][0], px[x, y][1], px[x, y][2], 140)

    # Crop tightly around visible character with small uniform margin
    bbox = img.getbbox()
    if bbox:
        pad = 12
        left = max(0, bbox[0] - pad)
        top = max(0, bbox[1] - pad)
        right = min(w, bbox[2] + pad)
        bottom = min(h, bbox[3] + pad)
        img = img.crop((left, top, right, bottom))

    img.save(dst, "PNG", optimize=True)
    # Check border transparency
    out_px = img.load()
    ow, oh = img.size
    border_pts = [(0, 0), (ow - 1, 0), (0, oh - 1), (ow - 1, oh - 1), (ow // 2, 0)]
    trans_count = sum(1 for bx, by in border_pts if out_px[bx, by][3] == 0)
    print(f"[OK] {dst.name}: {ow}x{oh} mode={img.mode} bg={bg} trans_border={trans_count}/{len(border_pts)}")


def main():
    idle_src = find_latest("bori_grandpa_idle_*.jpg")
    if idle_src:
        shutil.copy2(idle_src, OUT_DIR / "idle_scene.jpg")
        print(f"[OK] Copied idle_scene.jpg from {idle_src.name}")

    mockup_src = find_latest("website_design_mockup_*.jpg")
    if mockup_src:
        shutil.copy2(mockup_src, OUT_DIR / "design_mockup.jpg")
        print(f"[OK] Copied design_mockup.jpg from {mockup_src.name}")

    targets = [
        ("walk1.png", "bori_grandpa_walk1_clean*", 30.0, 52.0),
        ("walk2.png", "bori_grandpa_walk2_clean*", 30.0, 52.0),
        ("listening.png", "bori_grandpa_listening_*.jpg", 28.0, 48.0),
        ("coffee.png", "bori_grandpa_coffee_*.jpg", 30.0, 50.0),
        ("speaking_open.png", "bori_grandpa_speaking_17*.jpg", 30.0, 50.0),
        ("speaking_closed.png", "bori_grandpa_speaking_closed*", 30.0, 50.0),
    ]

    missing = []
    for out_name, pat, htol, stol in targets:
        src = find_latest(pat)
        if not src:
            print(f"[MISSING] Pattern not found: {pat}")
            missing.append(out_name)
            continue
        remove_bg_floodfill(src, OUT_DIR / out_name, hard_tol=htol, soft_tol=stol)

    if missing:
        raise SystemExit(f"Missing sprite sources for: {missing}")


if __name__ == "__main__":
    main()
