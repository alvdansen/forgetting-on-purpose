"""
Transforms signe-article-scratch.html (working preview with local paths and
debug labels) into the production index.html for GitHub Pages.

Run once to regenerate index.html from the scratch source. Run again after
edits to the scratch file. Deterministic; safe to re-run.
"""
import re
from pathlib import Path

SRC = Path(r"C:\Users\minta\Projects\flimmer-trainer-dev\signe-article-scratch.html")
OUT = Path(r"C:\Users\minta\Projects\forgetting-on-purpose\index.html")

CANONICAL_URL = "https://alvdansen.github.io/forgetting-on-purpose/"
OG_IMAGE = CANONICAL_URL + "figures/fig2-side-profile-3way.jpg"
TITLE = "Forgetting on Purpose: Generalization as the Quality Criterion for Small-Dataset LoRA Fine-Tuning"
DESC_LONG = "A LoRA that reproduces its training images perfectly is not a well-trained model. A position paper from Alvdansen Labs on generalization as the quality criterion for small-dataset LoRA fine-tuning."
DESC_SHORT = "A LoRA that reproduces its training images perfectly is not a well-trained model. A position paper from Alvdansen Labs."

# scratch path -> production filename (relative to index.html)
PATH_MAP = {
    "workspace/grid-review/dataset-preview-output/linnea_dataset_preview.png":
        "figures/fig0-linnea-dataset.jpg",
    "workspace/grid-review/focused-figures-output/no_lora_seed_variance.png":
        "figures/fig1-no-lora-seed-variance.jpg",
    "workspace/grid-review/focused-figures-output/side_profile_3way.png":
        "figures/fig2-side-profile-3way.jpg",
    "workspace/grid-review/prompt-length-output/_assembled/anime_short.png":
        "figures/fig3a-anime-short.jpg",
    "workspace/grid-review/prompt-length-output/_assembled/anime_long.png":
        "figures/fig3b-anime-long.jpg",
    "workspace/grid-review/prompt-length-output/_assembled/linnea_short.png":
        "figures/fig4a-linnea-short.jpg",
    "workspace/grid-review/prompt-length-output/_assembled/linnea_long.png":
        "figures/fig4b-linnea-long.jpg",
    "workspace/grid-review/focused-figures-output/p2_closeup_column.png":
        "figures/fig5-p2-closeup-column.jpg",
    "workspace/grid-review/anime-comparison-output/_assembled/chained_1024x1024.png":
        "figures/fig6a-anime-chained.jpg",
    "workspace/grid-review/anime-comparison-output/_assembled/straight_1024x1024.png":
        "figures/fig6b-anime-straight.jpg",
    "workspace/grid-review/linnea-v3-arc-output/_assembled/chained_v3_arc.png":
        "figures/ref-linnea-v3-arc-chained.jpg",
    "workspace/grid-review/linnea-v3-arc-output/_assembled/straight_v3_arc.png":
        "figures/ref-linnea-v3-arc-straight.jpg",
    "workspace/grid-review/linnea-v3-arc-illustrated-output/_assembled/chained_v3_arc_illustrated.png":
        "figures/ref-linnea-v3-arc-illustrated-chained.jpg",
    "workspace/grid-review/linnea-v3-arc-illustrated-output/_assembled/straight_v3_arc_illustrated.png":
        "figures/ref-linnea-v3-arc-illustrated-straight.jpg",
    "workspace/grid-review/seed-variance-output/_assembled/anime_seed_variance.png":
        "figures/ref-anime-seed-variance.jpg",
    "workspace/grid-review/seed-variance-output/_assembled/linnea_seed_variance.png":
        "figures/ref-linnea-seed-variance.jpg",
    "workspace/grid-review/_old/linnea-2026-05-14/linnea-consolidation-output/_assembled/chained_consolidation.png":
        "figures/ref-consolidation-chained.jpg",
    "workspace/grid-review/_old/linnea-2026-05-14/linnea-consolidation-output/_assembled/straight_consolidation.png":
        "figures/ref-consolidation-straight.jpg",
    "workspace/grid-review/_old/linnea-2026-05-14/linnea-comparison-output/_assembled/chained_768x1024.png":
        "figures/ref-v1-portrait-chained.jpg",
    "workspace/grid-review/_old/linnea-2026-05-14/linnea-comparison-output/_assembled/straight_768x1024.png":
        "figures/ref-v1-portrait-straight.jpg",
}

META_BLOCK = f"""<title>{TITLE}</title>
<meta name="description" content="{DESC_LONG}">
<meta name="author" content="Minta Carlson, Timothy Bielec — Alvdansen Labs">

<link rel="canonical" href="{CANONICAL_URL}">

<meta property="og:type" content="article">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{DESC_LONG}">
<meta property="og:url" content="{CANONICAL_URL}">
<meta property="og:image" content="{OG_IMAGE}">
<meta property="og:image:alt" content="Side-profile prompt rendered three ways — chained LoRA varies, straight-baseline LoRA collapses to a single training-set pose, no-LoRA base model varies.">
<meta property="og:site_name" content="Alvdansen Labs">
<meta property="article:author" content="Minta Carlson">
<meta property="article:author" content="Timothy Bielec">
<meta property="article:published_time" content="2026-05-15">

<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{TITLE}">
<meta name="twitter:description" content="{DESC_SHORT}">
<meta name="twitter:image" content="{OG_IMAGE}">"""

PROD_FOOTER = """<footer style="font-family:Inter,system-ui,sans-serif; font-size:13px; color:var(--muted); text-align:center; margin-top:60px; line-height:1.7;">
  <p><strong>Forgetting on Purpose</strong> &middot; Minta Carlson, Timothy Bielec &middot; Alvdansen Labs &middot; May 2026</p>
  <p>Article text and figures licensed <a href="https://creativecommons.org/licenses/by/4.0/" style="color:var(--accent);">CC BY 4.0</a>. Source on <a href="https://github.com/alvdansen/forgetting-on-purpose" style="color:var(--accent);">GitHub</a>.</p>
</footer>"""


def main():
    html = SRC.read_text(encoding="utf-8")
    original_len = len(html)

    # 1. Rewrite image paths.
    missed = []
    for src_path, dst_path in PATH_MAP.items():
        if src_path not in html:
            missed.append(src_path)
        html = html.replace(src_path, dst_path)
    if missed:
        raise RuntimeError(f"Source paths not found in scratch HTML: {missed}")

    # 2. Strip the src-path debug spans first (some contain brace-expansion
    #    notation like {anime_short, anime_long}.png that isn't in PATH_MAP).
    html, n_spans = re.subn(
        r'\s*<span class="src">[^<]*</span>', "", html
    )
    print(f"Removed {n_spans} src-path debug spans")

    # 3. Verify no stale workspace/grid-review references remain.
    leftover = re.findall(r"workspace/grid-review[^\s\"<]*", html)
    if leftover:
        raise RuntimeError(f"Leftover workspace paths: {leftover[:5]}")

    # 4. Drop the SCRATCH banner div.
    banner_html = '<div class="scratch-banner">SCRATCH PREVIEW — not for distribution</div>\n\n'
    if banner_html not in html:
        raise RuntimeError("Could not find SCRATCH banner div")
    html = html.replace(banner_html, "")

    # 5. Drop the .scratch-banner CSS block (purely cosmetic; the class is no longer used).
    html, n_css = re.subn(
        r"  \.scratch-banner \{[^}]+\}\n", "", html, count=1
    )
    if n_css != 1:
        raise RuntimeError("Could not find .scratch-banner CSS block")

    # 6. Replace <title> + add full meta block.
    title_old = "<title>Forgetting on Purpose — Scratch Preview</title>"
    if title_old not in html:
        raise RuntimeError("Could not find scratch <title>")
    html = html.replace(title_old, META_BLOCK)

    # 7. Replace scratch footer with production footer.
    scratch_footer = """<p style="font-family:Inter,system-ui,sans-serif; font-size:13px; color:var(--muted); text-align:center; margin-top:60px;">
  Scratch preview generated 2026-05-15. Master article: <code>signe-article-lora-position-paper.md</code>.<br>
  Open this file in a browser (double-click) to view inline figures.
</p>"""
    if scratch_footer not in html:
        raise RuntimeError("Could not find scratch footer")
    html = html.replace(scratch_footer, PROD_FOOTER)

    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"  scratch:    {original_len:>8,} chars")
    print(f"  production: {len(html):>8,} chars  ({len(html) - original_len:+,})")


if __name__ == "__main__":
    main()
