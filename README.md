# Forgetting on Purpose

**Generalization as the Quality Criterion for Small-Dataset LoRA Fine-Tuning**

A position paper from [Alvdansen Labs](https://github.com/alvdansen) by Minta Carlson and Timothy Bielec — May 2026.

**Live site:** [alvdansen.github.io/forgetting-on-purpose](https://alvdansen.github.io/forgetting-on-purpose/)

---

## Abstract

A LoRA that reproduces its training images perfectly is not a well-trained model. It is a memorization device. This article argues that **generalization within the trained concept** is the right quality criterion for small-dataset LoRA fine-tuning, and proposes a five-tell diagnostic framework — base capability degradation, concept narrowing, caption rigidity, entanglement leak, and visual signature reproduction — for identifying when a LoRA has crossed from learning into memorization. We then describe a chained training schedule we use in our own work, which rotates through dataset subsets before reintroducing the full combined dataset for a final consolidation phase. We report a paired A/B run on Qwen-Image at two scales — a 244-image illustration style LoRA and a 27-image character LoRA — comparing chained training against a monotonic straight-baseline twin under matched conditions. Both runs produce competent results that pass the five-tell diagnostic without obvious failure on either side. We observe specific signals of chained-side flexibility advantages, but the gap is not dramatic enough at these dataset sizes to claim a general methodological advantage from this experiment alone. The natural next test is at smaller and harder dataset sizes where overfitting is more likely to surface; we identify that as the experimental program this position paper opens onto rather than closes.

> *This is a methodological position paper. Quantitative validation is offered as future work.*

---

## Repository contents

| File | Description |
| --- | --- |
| [`index.html`](index.html) | The publication HTML — what gets served at the live site. |
| [`paper.md`](paper.md) | The source-of-truth article markdown. |
| [`figures/`](figures/) | Web-optimized JPEG composites (20 figures, ~16 MB total). |
| [`build_index.py`](build_index.py) | Regenerates `index.html` from the upstream scratch HTML. |
| [`compress_figures.py`](compress_figures.py) | Regenerates `figures/` from the upstream raw PNG composites. |

The two scripts are reproducibility breadcrumbs, not a build pipeline — the upstream files they reference live in a private working directory and are not part of this repo.

---

## Citation

```bibtex
@article{carlson2026forgetting,
  title   = {Forgetting on Purpose: Generalization as the Quality Criterion for Small-Dataset LoRA Fine-Tuning},
  author  = {Carlson, Minta and Bielec, Timothy},
  year    = {2026},
  month   = {May},
  journal = {Alvdansen Labs},
  url     = {https://alvdansen.github.io/forgetting-on-purpose/}
}
```

---

## License

- **Article text and figures** — [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE). You may copy, redistribute, remix, and build on the work in any medium or format, including commercially, provided you give appropriate credit and link to the license.
- **Code** (`build_index.py`, `compress_figures.py`) — [MIT](LICENSE-CODE).
