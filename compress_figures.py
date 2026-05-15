"""
Compresses the figure composites from the working directory into web-ready
versions under ./figures/. Targets ~2 MB max per image with no perceptible
quality loss on the grid content.

Run once locally before committing the repo.
"""
import os
from pathlib import Path
from PIL import Image

SRC_ROOT = Path(r"C:\Users\minta\Projects\flimmer-trainer-dev\workspace\grid-review")
OUT      = Path(r"C:\Users\minta\Projects\forgetting-on-purpose\figures")
OUT.mkdir(parents=True, exist_ok=True)

# (source path relative to SRC_ROOT, output filename in figures/)
ASSETS = [
    # Figures cited inline in the article
    ("dataset-preview-output/linnea_dataset_preview.png",                "fig0-linnea-dataset.jpg"),
    ("focused-figures-output/no_lora_seed_variance.png",                 "fig1-no-lora-seed-variance.jpg"),
    ("focused-figures-output/side_profile_3way.png",                     "fig2-side-profile-3way.jpg"),
    ("prompt-length-output/_assembled/anime_short.png",                  "fig3a-anime-short.jpg"),
    ("prompt-length-output/_assembled/anime_long.png",                   "fig3b-anime-long.jpg"),
    ("prompt-length-output/_assembled/linnea_short.png",                 "fig4a-linnea-short.jpg"),
    ("prompt-length-output/_assembled/linnea_long.png",                  "fig4b-linnea-long.jpg"),
    ("focused-figures-output/p2_closeup_column.png",                     "fig5-p2-closeup-column.jpg"),
    ("anime-comparison-output/_assembled/chained_1024x1024.png",         "fig6a-anime-chained.jpg"),
    ("anime-comparison-output/_assembled/straight_1024x1024.png",        "fig6b-anime-straight.jpg"),
    # Reference composites for Appendix E
    ("linnea-v3-arc-output/_assembled/chained_v3_arc.png",               "ref-linnea-v3-arc-chained.jpg"),
    ("linnea-v3-arc-output/_assembled/straight_v3_arc.png",              "ref-linnea-v3-arc-straight.jpg"),
    ("linnea-v3-arc-illustrated-output/_assembled/chained_v3_arc_illustrated.png",  "ref-linnea-v3-arc-illustrated-chained.jpg"),
    ("linnea-v3-arc-illustrated-output/_assembled/straight_v3_arc_illustrated.png", "ref-linnea-v3-arc-illustrated-straight.jpg"),
    ("seed-variance-output/_assembled/anime_seed_variance.png",          "ref-anime-seed-variance.jpg"),
    ("seed-variance-output/_assembled/linnea_seed_variance.png",         "ref-linnea-seed-variance.jpg"),
    ("_old/linnea-2026-05-14/linnea-consolidation-output/_assembled/chained_consolidation.png",  "ref-consolidation-chained.jpg"),
    ("_old/linnea-2026-05-14/linnea-consolidation-output/_assembled/straight_consolidation.png", "ref-consolidation-straight.jpg"),
    ("_old/linnea-2026-05-14/linnea-comparison-output/_assembled/chained_768x1024.png",  "ref-v1-portrait-chained.jpg"),
    ("_old/linnea-2026-05-14/linnea-comparison-output/_assembled/straight_768x1024.png", "ref-v1-portrait-straight.jpg"),
]

QUALITY = 88              # JPEG quality
MAX_DIM = 2400            # cap longest side; bigger than display max-width, still sharp

def compress_one(src_path: Path, out_name: str):
    img = Image.open(src_path).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_DIM:
        scale = MAX_DIM / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    out = OUT / out_name
    img.save(out, "JPEG", quality=QUALITY, optimize=True, progressive=True)
    return src_path.stat().st_size, out.stat().st_size

def main():
    print(f"{'src':<70} {'src_MB':>8} {'out_MB':>8}  ratio")
    print("-" * 100)
    total_src = total_out = 0
    for rel_src, out_name in ASSETS:
        src = SRC_ROOT / rel_src
        if not src.exists():
            print(f"MISSING: {rel_src}")
            continue
        s, o = compress_one(src, out_name)
        total_src += s
        total_out += o
        print(f"{out_name:<70} {s/1024/1024:>7.2f}M {o/1024/1024:>7.2f}M  {o/s*100:>5.1f}%")
    print("-" * 100)
    print(f"{'TOTAL':<70} {total_src/1024/1024:>7.2f}M {total_out/1024/1024:>7.2f}M  {total_out/total_src*100:>5.1f}%")

if __name__ == "__main__":
    main()
