# Forgetting on Purpose: Generalization as the Quality Criterion for Small-Dataset LoRA Fine-Tuning

**Alvdansen Labs**
Minta Carlson, Timothy Bielec
May 2026

---

## Abstract

A LoRA that reproduces its training images with pixel for pixel accuracy is not a well-trained model. It is a memorization device. This article argues that **generalization within the trained concept** is the right quality criterion for small-dataset LoRA fine-tuning, and proposes a five-tell diagnostic framework for identifying when a LoRA has crossed from learning into memorization; defined by base capability degradation, concept narrowing, caption rigidity, entanglement leak, and visual signature reproduction. We then describe a chained training schedule we use in our own work, which rotates through dataset subsets before reintroducing the full combined dataset for a final consolidation phase. We report a paired A/B run on Qwen-Image at two scales — a 244-image illustration style LoRA and a 27-image character LoRA — comparing chained training against a monotonic straight-baseline twin under matched conditions. Both runs produce competent results that pass the five-tell diagnostic with minor failure on either side, and the hyperparameter recipe we use proves itself viable for Qwen-Image at these scales. We observe specific signals of chained-side flexibility advantages, but the gap is not dramatic enough at these dataset sizes to claim a general methodological advantage from this experiment alone. The natural next test is at smaller and harder dataset sizes where overfitting is more likely to surface; we identify that as the experimental program this position paper opens onto rather than closes.

> *This is a methodological position paper. Quantitative validation is offered as future work.*

---

## 1. Introduction

A LoRA that reproduces its training images perfectly is not a well-trained model. It is a memorization device wearing a trained model's clothes.

The small-dataset LoRA training community has converged on a set of practical hyperparameters such as rank and alpha values, learning rates, EMA decay, and caption dropout. The community has not converged on what *well-trained* actually means. Some practitioners aim for maximum fidelity to training images: a generation should be indistinguishable from a held-out training-set image. Others aim for maximum prompt flexibility: the trained concept should compose cleanly with arbitrary scene descriptions. These are different goals based on different use cases, and the community lacks a shared criterion for a baseline quality standard across use cases.

This article proposes that **generalization within the target concept** is the right quality criterion. A LoRA that perfectly reproduces its training set but cannot generalize across pose, framing, lighting, or composition within its target concept and prescribed style has failed at the only thing fine-tuning is supposed to deliver beyond the dataset itself. We argue this is not aesthetic preference but a definitional claim: a model that does not generalize has not learned, regardless of how visually accurate its individual outputs look.

This paper aims to make three contributions:

1. **A practitioner-readable organization of established failure modes** — the five tells. Each tell has its own academic name and citeable failure-mode literature; we have assembled them into a single diagnostic that maps onto observable features from LoRA driven inference.
2. **A position on quality criterion** — that generalization within the concept is the load-bearing measure of training quality, and that the five tells collectively operationalize what to look for.
3. **A practitioner-driven training methodology** — chained dataset rotation with final reintroduction — that was once first-class in early diffusion trainer UIs, has not propagated forward to modern toolchains, and which, in a paired A/B run we describe in §6, is performing better than its monotonic counterpart. We surface this observation as worth investigating, not as a recommendation to adopt.

This is Part 1 of a multi-model methodology series. Part 2 will examine the same thesis under additional base model architectures. Part 3 will extend the framework toward video-LoRA training for hand-drawn animation physics.

---

## 2. Why Hand-Drawn Illustration Is Hard for Diffusion Models

Before describing failure modes in fine-tuning, we need to establish why hand-drawn illustration in particular is theoretically more prone to them. This section summarizes findings we have collected in earlier internal research and points the reader to the underlying literature for depth.

### 2.1 The organic-deterministic spectrum

Latent diffusion models do not treat all styles equally. In this paper we will look at two seemingly similar styles that are handled differently within the diffusion process, which has implicaitons on fine-tuning: Painterly styles and hand drawn illustration styles. There is an axis along which painterly content is *native* to the denoising process, and hand-drawn line-art content is *misaligned* with it. Painterly styles — oils, watercolors, gouache — are low-frequency dominant: their compositions are built from smooth gradients, blended fields, and continuous tonal transitions. These properties match how denoising operates.

At the other end of the same axis: hand-drawn line art and animation, which are high-frequency dominant. Their compositions live in the gradient *discontinuities* — line pressure variation, hatching, hand-driven irregularities, ink edges. These features fight the denoising process rather than ride it. Interestingly, pixel art lies at a further extreme of determinism that conflicts with continuous latent representations.

Other style families fall predictably along this axis and are worth flagging as candidates for future testing of the same hypothesis.

**Toward the low-frequency end** (smooth, gradient-dominated, native to the denoising process): oil painting, gouache, watercolor wash, sumi-e ink wash, and color field painting — all dominated by continuous tonal transitions. Soft 3D rendered content lives near this end too: Pixar-style CG, modern Blender / Octane / Redshift work, subsurface-scattered skin, ambient-occluded interiors, soft global illumination. These rendering pipelines emphasize blended falloffs, smooth shading, and continuous depth cues, all of which read as low-frequency-dominant signals to a denoiser. Studio and portrait photography sit at the low-mid range as well — soft lighting, shallow depth of field, and skin-tone smoothness keep them friendlier to the denoising trajectory than their realism content might suggest.

**In the middle of the spectrum**, where the placement depends on subject and treatment rather than medium: photorealism and realistic illustration. A photorealistic portrait with controlled studio lighting reads largely low-frequency. The same photorealistic style applied to a dense forest interior, a fine-fabric garment, or a hair-detail closeup pushes high-frequency because the load-bearing detail moves into texture, edge, and microstructure. Documentary photography, architectural and product photography, and high-detail photorealistic illustration (the kind where eyelashes, pores, fabric weave, and individual hairs are rendered explicitly) all sit higher up the spectrum than smooth-render photography or painterly realism. This is also where the realism-coded *prompt language* attractor we discuss in §6.3 lives — Qwen-Image's prior treats "closeup portrait" + "soft warm light" as a strongly photorealistic combination regardless of any style cue applied downstream.

**Toward the high-frequency end** (gradient-discontinuous, fighting the denoising process): etching and engraving, halftone and risograph print, stippling, woodcut and linocut prints, fine ink hatching. Toon-shaded 3D is a hybrid case that belongs here despite being 3D — the Spider-Verse and Borderlands family of rendering is defined by the high-frequency outline layer and halftone shading composited onto otherwise smooth 3D forms; the outlines are what make it read as illustrated rather than rendered. Pixel art is the deterministic-grid extreme, with voxel art adjacent to it on the same deterministic axis. These are the styles where the denoising trajectory has to be pushed hardest against its native preferences — and, by our hypothesis, where overfitting failure modes should surface most readily.

Whether the chained-vs-monotonic training behavior we describe in §6 differs predictably across these style families is an open question and a direct next experiment. The natural test program traverses the spectrum end-to-end: soft 3D and gouache at one end, fine-detail photorealism and architectural photography in the middle, line art and risograph at the other.


### 2.2 Theoretical grounding

Three established results converge on the same prediction.

**Diffusion is spectral autoregression.** Dieleman (2024) characterizes diffusion models as denoising in frequency order — low frequencies first, high frequencies last [1]. Painterly content is low-frequency dominant, so painterly styles are recovered early and stably in the denoising trajectory. Hand-drawn content is high-frequency dominant; its essential features appear late in denoising, after the model has already committed to a composition that may not accommodate them.

**VAE compression compounds the penalty.** Yao et al. (CVPR 2025) demonstrate that the latent space used by modern diffusion models is itself a high-frequency-discarding compression [2]. High-frequency styles lose information *twice* — once in VAE encoding, once in diffusion's spectral bias. By the time a sketch style LoRA is trying to teach the model line quality, both the latent representation and the denoising trajectory are in opposition.

**Line art specifically.** Recent work (LineArt, 2024) shows that line art requires dedicated frequency-aware handling to be reliably generated by diffusion models at all [3]. Standard fine-tuning approaches that work for painterly styles routinely produce blurry, smoothed-out outputs when applied to line-art datasets.

### 2.3 Implication for LoRA fine-tuning

The three points below are theoretical risk profiles drawn from the spectral-bias and VAE-compression literature in §2.2. Hand-drawn LoRAs need to push the base model against its priors. We expect this to make them:

- Harder to train — the LoRA needs more parameter movement to overcome the prior.
- More prone to overfitting — because the only way to overcome the prior is to commit hard to training-set statistics.
- More likely to exhibit the failure modes we describe in §3.

We have not benchmarked every illustration LoRA against every painterly LoRA, and we do not claim that every hand-drawn LoRA exhibits these risks more severely in practice. What this risk profile does justify is the *choice* to apply more anti-overfitting precaution in this domain than community defaults assume — which is what we do, and what we describe in §5.

---

## 3. The Five Tells: A Diagnostic Framework

Overfitting is often discussed as a single phenomenon. It is not. In LoRA fine-tuning, overfitting splits into at least five distinct failure modes, each with its own academic name in the recent literature, its own detection method, and its own consequence at inference time. Calling all of them "overfitting" is the imprecision that lets bad models look good — and lets practitioners ship them without realizing what they've shipped.

We name and operationalize the five tells below. Each is a citeable failure mode; collectively, they are how we read a LoRA's actual training state independent of fidelity to specific training images.

Each tell is presented as a diagnostic question to ask of a comparison grid, defined in prose only. Specific empirical instances from our own paired runs — where they surfaced cleanly — are reported in §6 alongside the relevant findings. Not every tell produced a clean failure example in our data, and we deliberately do not illustrate them with synthesized or mocked-up failures; the framework's value is the question it asks, not a curated gallery of breakage.

### 3.1 Tell #1 — Base capability degradation

**Definition.** LoRA-applied generation of off-distribution prompts degrades versus the base model. The fine-tune has consumed capacity that the base model previously used for unrelated generation.

**Academic name.** *Open-world forgetting* (Heng & Soh, 2024) [4], or *concept-agnostic overfitting* (Infusion, ACM MM 2024) [5]. Heng & Soh build a Color Drift Index over CIE chromaticity and observe accuracy drops above 60% on classes unrelated to the customization concept across DreamBooth and Custom Diffusion. Infusion measures the same phenomenon via latent Fisher divergence on non-customized concepts.

**Detection.** Compare LoRA-applied generations to no-LoRA generations on prompts unrelated to the trained concept. If the LoRA-applied output degrades the prompt that has nothing to do with the LoRA's subject, base capability has been damaged. The `no_lora` baseline row in any comparison grid is the operational form of this test.

**Why it matters.** A LoRA that breaks the base model is unusable in any pipeline that mixes LoRAs or that wants to retain access to the model's underlying capabilities. It is the most strictly defined failure mode of the five and the one most directly responsible for the academic *catastrophic forgetting* term.

**Example description.** In a comparison grid, the failure surfaces in the `no_lora` baseline row versus late-checkpoint LoRA rows on prompts unrelated to the trained concept. The baseline row renders the prompt correctly; later LoRA rows render the same prompt with quality drops — washed colors, missing scene elements, broken composition, or unexpected visual artifacts that have nothing to do with the LoRA's subject. The fingerprint of Tell #1 is that the degradation tracks the LoRA's training duration, getting worse at later checkpoints.

### 3.2 Tell #2 — Concept narrowing (mode collapse)

**Definition.** Output variance falls below prompt variance. The LoRA reproduces a narrow template regardless of what the prompt actually asks for. Eight diverse prompts produce eight visually similar outputs.

**Academic name.** *Concept-specific overfitting* (Infusion, ACM MM 2024) [5]; the image-similarity / text-similarity tradeoff in T-LoRA (AAAI 2026) [6]. T-LoRA shows that fine-tuning during the noisiest denoising timesteps reinforces background and compositional elements from the training data, narrowing the LoRA's effective output distribution. AutoLoRA (2024) [7] approaches the same phenomenon via automated rank selection.

**Detection.** Vary the prompt parameters that *should* vary the output — pose, expression, framing, scene context, lighting. If outputs do not vary, the concept has collapsed to a fixed point. A grid with diverse prompt columns and matched seeds is the cheapest form of this measurement.

**Why it matters.** A LoRA that ignores prompt diversity is uncontrollable. It is also the most common failure mode in our experience and the one most directly responsible for "this LoRA only makes one kind of image" complaints in practitioner communities. Worth noting: the fact that LoRAs exist as an external delta on top of the base model is part of what allows this failure to be partially papered over at inference — which is why model cards commonly recommend strengths of 0.8 or 0.9 rather than 1.0. That is a hack. LoRAs are themselves a hack. But a model that requires its strength to be reduced at inference to behave is not, strictly, a well-trained one — it is a model whose training endpoint was past the useful range, with the strength dial used to walk it back.

This failure also surfaces at the base-model level, not only in LoRA fine-tunes. Figure 1 in §4.1 shows Qwen-Image rendering four hyper-consistent silver-haired anime girls with round glasses across four different seeds on a minimally-specified anime portrait prompt — a Tell #2 signature inherent to the base prior, which any downstream LoRA built on this foundation will inherit unless training specifically pulls against it.

**Example description.** In a comparison grid with prompts that should produce varied outputs — different poses, framings, expressions, scene contexts — the late-checkpoint LoRA rows produce outputs that look visibly similar across columns. The trained subject keeps appearing in the same pose, the same framing, or the same lighting setup. In the seed-variance form of the test, a single prompt rendered with four different seeds produces a 2×2 of near-identical outputs instead of four distinct ones. We surface a concrete instance of this from our paired runs in §6.3.

### 3.3 Tell #3 — Caption / token rigidity

**Definition.** The concept only fires on training-time caption phrasings; paraphrases break it. The LoRA has not learned the concept abstractly — it has learned a narrow mapping from specific token sequences to specific output regions.

**Academic name.** *Caption-conditioned identity binding failure*; related to the identity-prompt consistency literature in T-LoRA and the prior-preservation framing of DreamBooth (Ruiz et al., 2022) [8]. The failure surfaces when the LoRA's trained binding to specific captioning phrasings is brittle to alternative natural-language descriptions of the same concept.

**Detection.** Take a prompt that produces a successful LoRA output. Paraphrase it. Test whether the trained concept survives. If "linnea smiling" produces the character but "a happy linnea" or "linnea looking pleased" do not, the LoRA's identity binding is rigid. In our experience, caption-token rigidity often shows up in LoRAs trained with too-high learning rates and too-low ranks — it is a tell for an overoptimized training pipeline, not just an overlong one.

**Why it matters.** Rigid LoRAs cannot be composed with other concepts or prompted naturalistically. They become fragile gadgets that only work under specific incantations — which limits their utility as production assets.

**Example description.** The trained concept fires reliably when prompted with the exact caption phrasings used during training, but a paraphrase produces unrecognizable or significantly weaker output. A grid built by rendering the same target idea through training-phrasing versus paraphrased-phrasing shows the LoRA's effect vanishing or degrading as the prompt drifts from the training caption vocabulary. The failure is binary on the trigger side — present at training phrasings, absent at paraphrases — rather than a smooth degradation.

### 3.4 Tell #4 — Entanglement leak

**Definition.** The LoRA's trained concept appears unbidden in unrelated prompts. The fine-tune has fused the concept with the LoRA itself rather than with its trigger condition, so the concept leaks into outputs where it was never requested.

**Academic name.** *Concept entanglement* in DreamBooth-style customization; closely related to the prior-preservation motivation of DreamBooth and to the entanglement failure modes documented in ConceptGuard (Guo & Jin, CVPR 2025) [10]. The base-model prior has been globally biased toward the trained concept rather than locally specialized to its trigger.

**Detection.** Use stress prompts in unrelated contexts. If the trained character appears in a kitchen-interior DSLR prompt that contains no character reference, the LoRA cannot be turned off. The original v1 linnea grid in this work included exactly such an adversarial prompt for this purpose.

**Why it matters.** A LoRA that cannot be selectively activated is harder to use in mixed pipelines or in commercial workflows where prompt control matters. This is a lesser issue in practice today than it once was, since current community practice tends to load only the LoRA(s) needed for a given concept rather than stacking many at once. Even so, the lead author's working hypothesis is that the deeper cause of entanglement leak is that text tokenization is not a fully clean signal for image conditioning — and that some part of the leak we see in fine-tuned diffusion models is downstream of that mismatch rather than of training pathology per se. This is an active area of our own investigation.

**Example description.** A prompt that has nothing to do with the trained concept renders cleanly at the `no_lora` baseline but progressively pulls in elements of the trained concept at later LoRA checkpoints. An architectural-interior prompt starts rendering the trained character's face on a person who was never described; a non-character scene starts inheriting the trained style on objects that have no reason to wear it. The fingerprint is unintended re-appearance of the LoRA's subject or signature in contexts where the prompt did not call for it.

### 3.5 Tell #5 — Visual signature reproduction

**Definition.** Identifiable artifacts from the source dataset appear consistently across generations — recurring compression noise, specific lighting hooks, particular compositional angles, idiosyncratic background patterns. The LoRA has not learned the concept or the concept has not been clearly communicated during training; it has learned the dataset. In our experience this most often shows up when training proceeds with rigidly templated prompts or no prompts at all — and it is much more prevalent in older base-model architectures (SD-class) than in modern ones, since the move to dual text encoders with T5 has substantially reduced how often we see this failure in practice.

**Academic name.** *Memorization* in the formal sense — verbatim or near-verbatim reproduction of training distribution properties. Studied across multiple recent works on diffusion model memorization, and operationalized in the open-world forgetting literature (Heng & Soh, 2024) [4].

**Detection.** Inspect many generations, especially across diverse prompts. Watch for recurring signatures that should *not* be present given the prompt content — e.g. the same studio lighting setup appearing in fantasy and indoor and outdoor and sci-fi scenes alike. The grid format makes this visually cheap.

**Why it matters.** Visual signature reproduction is the most visible indicator that the LoRA has memorized rather than learned. It is also the most direct argument against a fidelity-first quality criterion — fidelity is preserved here, but the model is producing the same artifact patterns regardless of context, which is the opposite of generalization.

**Example description.** Across diverse prompts that share no compositional logic — an interior, an outdoor landscape, a vehicle scene, a closeup portrait — recurring visual signatures from the training distribution surface in all of them. The same lighting setup, the same camera angle, the same background pattern, or the same compositional cliché appears regardless of what the prompt is actually asking for. The fingerprint is consistency across prompts that should not be consistent — and the simplest way to read it is to scan a late-checkpoint row of a diverse-prompt grid and ask whether anything recurs that has no business recurring.

### 3.6 The framework as a whole

The five tells are not orthogonal. A LoRA that exhibits concept narrowing typically also exhibits visual signature reproduction; a LoRA with entanglement leak often also has base capability degradation. They correlate because they share underlying causes — most fundamentally, parameter commitment to training-set statistics in excess of what the concept abstraction warrants.

We do not claim the five are exhaustive. Other failure modes have been documented in the literature — exposure bias, identity drift across multi-character prompts, sampler-conditioned brittleness. We claim only that the five we describe are *collectively sufficient* to identify the most common cases of overfitting-as-memorization in small-dataset LoRA fine-tuning, and that they map cleanly onto what a practitioner can read off a comparison grid without instrumentation.

In practice, the cheapest and most effective way to read all five tells is to generate a comparison grid: rows of checkpoints, columns of diverse prompts, a `no_lora` baseline row at the top. Quantitative metrics for each tell — CLIP-score variance, color drift indices, output entropy — are a natural upgrade path for a more rigorous follow-up, but the grid is sufficient for the framework itself.

---

## 4. Generalization as the Quality Criterion

This section states the position the article is putting in the sand. It does not depend on any specific methodology; it is a claim about what *well-trained* should mean.

### 4.1 The position

A LoRA, and arguably a foundational model, is only well-trained if it preserves generalization within the concept it was fine-tuned on. Overfitting that produces a rigid memorization device is at least partially a failure mode regardless of how visually accurate individual generations look. A LoRA is not well trained if it only reproduce training data faithfully but cannot generalize across pose, framing, lighting, or composition within its target concept.

The foundational-model extension matters because we already see this failure pattern in some open-weights base models. In Qwen-Image the authors observed a biased when generating a consistent anime girl character - a single low description prompt with variant seed produced the same character with slight changes across multiple generations. **By the criterion stated above, that bias is a failure mode in the same sense the five tells describe.** It is not plausibly attributable to a lack of inherent generalization at foundation-model scale; the underlying pretraining dataset is far too large for that to be the bottleneck. Our reading is that this kind of bias is more often *introduced downstream* — during the supervised fine-tuning passes intended to improve overall model performance — and then surfaces as a sudden style attractor in an otherwise well-balanced model. Alternatively, this bias may exist prior to supervised fine-tuning; it's possible that the concepts that the model has become more overfit to, such as this particular anime girl characterization, were influenced by lower noise dominant areas of the dataset that converged more quickly than their high noise counterparts within the same contextual range. Both readings are hypotheses our chained-vs-monotonic program is set up to probe in future work.

**Scope of this article.** The paired runs we report were conducted on Qwen-Image, and our quantitative discussion is bounded to that base model. Informal practitioner observation across the other modern base models the authors have trained against — including Flux and the SDXL successor generation — suggests that qualitatively similar attractor patterns surface on each: every base model we have worked with has its own style-specific bias-failure subsets, where downstream LoRA conditioning is dominated by the base prior on particular prompt shapes. The specific *content* of those attractors varies between models (Qwen's anime-girl bias is not Flux Klein's bias, which is not SDXL's), but the structural pattern — prompt-shape combinations that activate latent SFT-introduced style commitments — appears general across the model families we have worked with.

### 4.2 Why memorization is not learning

A LoRA that perfectly reproduces its training set has not learned the concept. It has learned a narrow function from specific prompt tokens to specific output regions of latent space. Learning a concept means inferring a generative function that interpolates across the training distribution and extrapolates within the concept manifold — that produces images you did not show the model that nonetheless belong to the same concept.

Memorization fails this test. There is no concept abstracted; there are only instances stored. A LoRA that can only reproduce training images is structurally equivalent to a content-addressable image database — and the database is cheaper, faster, and easier to inspect.

This distinction is the original motivation for the prior-preservation loss in DreamBooth (Ruiz et al., 2022) [8]. The DreamBooth authors recognized that fine-tuning a generative model on a small subject dataset would, by default, collapse the model's generative capacity into the subject — and added an auxiliary loss to penalize that collapse. The position we are stating is the same insight, generalized: every small-dataset LoRA or fine-tune faces this risk, and the choice to ignore it produces models that look impressive on training prompts and fail on everything else.

### 4.3 Why "looks like the training data" is not the win condition

The intuitive appeal of fidelity-first training is direct: the training images are the only ground truth the LoRA has. Reproducing them appears to demonstrate that the model has learned. But this confuses the easy half of training (memorizing what you have seen) with the hard half (producing what you have not).

The hard half is the entire reason fine-tuning exists. If we wanted only the training images, we could publish the training images. The fine-tune's value is in everything *between* and *beyond* the training points — the interpolation surface across pose, lighting, framing, scene; the extrapolation into compositions the dataset did not show.

A LoRA that fails the five tells has failed at the hard half. Its outputs may be visually accurate on training-adjacent prompts, but they are accurate by lookup, not by learning. We assert this is a definitional, not aesthetic, failure: such a model has not been trained to a useful endpoint. It has been trained past it.

### 4.4 Anchor in the published literature

This is not a novel position in spirit. Infusion's *concept-agnostic overfitting* (Zeng et al., 2024) [5] and Heng & Soh's *open-world forgetting* (2024) [4] both measure variants of exactly the failure we are naming. T-LoRA (Soboleva et al., AAAI 2026) [6] frames the tradeoff explicitly as one between identity fidelity and prompt-conditioned diversity. The contribution we are making is not the insight itself but the explicit, named, framework-level statement of it — combined with the five-tell diagnostic that operationalizes the criterion in a form a practitioner can read off a grid.

The field has, in effect, been arriving at this position one paper at a time without naming it. What this article adds is the consolidated statement: that *generalization within the concept* is the criterion these various failure-mode papers are collectively about, and that adopting it explicitly should change what practitioners ship as "finished" LoRAs.

---

## 5. Chained Training: A Methodology

This section describes the chained training schedule we use in our own work, the mechanism we believe accounts for its behavior, and the practitioner lineage it comes from. The paired-run result we observe under this methodology is reported in §6.

### 5.1 The recipe

Core hyperparameters at a glance; full configuration in Appendix A.

| Setting | Value |
|---------|-------|
| Base model | Qwen-Image (with dual text encoder, T5) |
| LoRA rank / alpha | 42 / 42 |
| Learning rate | 5e-5, AdamW8bit, EMA decay 0.99 |
| Noise scheduler | flowmatch |
| Precision | bf16 with qfloat8 quantization (model + text encoder) |
| Batch size | 1 (with gradient checkpointing, no accumulation) |
| Resolution buckets | [512, 768, 1024] |
| Caption dropout | 0.35 (anime, 244 imgs) / 0.25 (linnea, 27 imgs) — only intentional variation between the two pairs |
| Sampling at inference | 45 steps, shift=7 |
| Trainer | ai-toolkit by Ostris (chained mechanism via external watchdog editing config at phase boundaries) |
| Hardware | NVIDIA RTX 6000 Ada Generation (A6000, 48 GB VRAM) |

We apply this methodology to two paired runs at different scales, each training a distinct concept:

- **Illustration** — a 244-image dataset of mixed generative and hand-drawn imagery spanning ink, anime, digital, and print traditions. Trained as a style LoRA; published as Illustration 1.0.
- **Linnea** — a 27-image dataset of a novel hand-drawn character. Trained as a character LoRA at smaller scale to probe the methodology under tighter constraints.

Both share the hyperparameters above and use the same chained-schedule shape; they differ in dataset content, total step budget, and the per-phase step counts shown below.

A chained training run rotates through dataset subsets and then reintroduces the full combined dataset for a final consolidation phase. In our illustration training:

- Phase 1: train on subset 1 (28 images) from step 0 to step 9,000.
- Phase 2: switch to subset 2 (54 images), continue from step 9,000 to step 29,000.
- Phase 3: switch to subset 3 (58 images), continue to step 39,000.
- Phase 4: switch to subset 4 (110 images), continue to step 45,750.
- Phase 5: reintroduce the combined dataset (244 images), continue to step 59,000.

The four subsets sum to 250 images; the combined dataset is 244. Six images were removed during final curation before the combined dataset was assembled — quality-control cleanups, not intentional ordering. A minor confound on the cleanest data-ordering reading of the experiment, but not load-bearing.

Total training is comparable to a monotonic run on the combined dataset. The trainer saves checkpoints every 250 steps continuously across phases, so the dataset transitions can be inspected at the saved checkpoints around each boundary.

### 5.2 The mechanism — intentional forgetting as regularization

The intuition is straightforward. Each subset phase pulls the LoRA into a narrow region of parameter space committed to that subset's image distribution. Switching subsets forces a partial relearning that necessarily undoes some of the previous commitment. This is mechanistically reminiscent of catastrophic forgetting. We are not in a position to claim it is the same phenomenon formally, it does appear to behave similarly.

The full dataset reintroduction phase is a consolidation step. At this stage the LoRA must fit *all* of the subsets simultaneously. The only way to do that without exploding parameter norms is to find a region of parameter space that averages over the subset-specific commitments; a broader basin in the loss landscape, in the language of optimization theory.

This kind of mechanism has a published analog. Zhou et al. (ICLR 2022) [9] formalize the *Forget-and-Relearn Hypothesis*: intentional intermediate forgetting in connectionist networks acts as a regularizer that improves final generalization. Their experimental setup reinitializes *weights* between learning phases where we rotate *data*; the parameter-dynamics equivalence between the two is an open question we do not resolve here.

We have one direct probe of the consolidation phase: extending the linnea comparison grid through Phase 4 at dense checkpoint intervals (steps 27,250 → 35,750). Across that window, the chained model's output quality holds steadily — the consolidation phase neither sharpens convergence into a visibly different state nor degrades the model into combined-dataset overfitting. This rules out the failure mode where consolidation erases the methodology's earlier work, but it does not distinguish between two readings of the mechanism: a *strong* reading, in which consolidation actively averages the subset-specific commitments into a broader-basin solution, and a *weaker* reading, in which the chained model's intermediate-state advantage was largely set before Phase 4 began and consolidation merely preserves it. Distinguishing between these readings requires an experimental design our paired runs were not set up to deliver — for example, a matched-budget comparison of Phase 3-endpoint checkpoints against Phase 4-endpoint checkpoints. We flag this as an open question.

### 5.3 Distinction from prior published art

The closest published prior art:

- **Forget-and-Relearn** (Zhou et al., ICLR 2022) [9] — forgetting via weight reinitialization which functions under similar mechanisms.
- **Curriculum learning** (Bengio et al., 2009) [11] — orders examples by difficulty. The chained schedule orders by *content domain*, not by difficulty, which is a different ordering principle.
- **Rehearsal / replay buffers** (iCaRL, Rebuffi et al., 2017) [12] — replay past examples during new task training. The chained schedule does this as the final reintroduction phase.

We are not aware of a published formal analysis of the specific recipe — sequential dataset subsets with final combined reintroduction — applied to LoRA fine-tuning. The methodology lives in practitioner space rather than academic literature.

### 5.4 The regime we apply it to — and the limits we do not claim past

We apply this methodology in our own work on:
- Small datasets (under 300 images),
- Narrow concepts (single character or single style family),
- Content domains where the base model's prior is misaligned with the target and behaves in an overfit manner — hand-drawn illustration in particular.

The recipe described above reflects how we ran *this* training; it is not a fixed prescription. Smaller datasets train faster (the linnea character LoRA at 27 images completed in roughly a day rather than three), the chains can be shorter or longer, the per-phase step budgets can shift, and higher learning rates on shorter chains are an obvious thing to try. Whether four images in a four-phase chain produces a useful flexibility profile, or whether ten images in a two-phase chain does, are the kinds of variants we have not tested but think worth running.

### 5.5 What we observe about our chained model

The chained Illustration 1.0 LoRA, in our reading of its comparison grid, exhibits flexibility consistent with the five-tell diagnostic. Output variance across diverse prompts tracks prompt variance (Tell #2 mitigated). The `no_lora` baseline rows show that the LoRA's effect on off-distribution prompts is contained rather than catastrophic (Tell #1 mitigated). Adversarial stress prompts do not pull the trained style into unrelated contexts uncontrollably (Tell #4 mitigated).

The chained Linnea character LoRA, observed at the publication-grade checkpoint of step 35,000, exhibits flexibility consistent with the same diagnostic at a tenth of the dataset scale. Across the twelve diverse prompt columns of the v3 arc — portrait, full-body, scene, expression, and adversarial — the trained character renders as twelve distinct compositions rather than twelve variations on a fixed template (Tell #2 mitigated). The `no_lora` baseline row renders unrelated prompts at base-model quality, and the chained LoRA does not degrade those prompts at endpoint strength (Tell #1 mitigated). The adversarial photographic-kitchen column renders cleanly without the trained character leaking into the architectural interior (Tell #4 mitigated).

The parallel straight-baseline run we trained for comparison — described in §6 — also exhibits flexibility consistent with the five-tell diagnostic at a broadly similar level. Both runs produce competent generalizing models at the dataset scales we tested (244 images for the style LoRA, 27 images for the character LoRA). The differences we observe between the two runs are subtle rather than dramatic; we report them in §6 with appropriate epistemic care.

### 5.6 Prior practitioner lineage — this is not a new technique

The chained methodology is not new. It has roots in early Stable Diffusion 1.5-era practitioner trainers, most prominently TheLastBen's `fast-DreamBooth` Colab notebook (released within `github.com/TheLastBen/fast-stable-diffusion`, 2022) — colloquially known in the community as Dreambooth Colab. In that workflow, staged dataset handling was *exposed directly in the UI*: practitioners could swap datasets in and out between training segments as a first-class operation, and many did. What was rare was *naming* the practice as a methodology with research implications attached to it. Most users treated dataset swapping as a workflow convenience — switch in a refined subset for a few thousand steps, switch back, see what happened — rather than as the operationalization of an intentional-forgetting hypothesis.

The technique did not propagate forward as the field moved to SDXL, Flux, and beyond. Modern trainers (kohya-ss, ai-toolkit, OneTrainer, and the wider ecosystem) offer a much wider hyperparameter surface and far more configurability — but they do not expose mid-training dataset swapping as a first-class operation. Practitioners who want chained training in 2026 must reconstruct it manually, typically with external watchdog scripts that edit the trainer's config file at predetermined step counts. Our own runs in this article use exactly that approach. Chained training is not opposed by modern trainers — it is merely absent unless someone explicitly puts it back in.

The authors began LoRA training on Stable Diffusion 1.5 in 2022, where TheLastBen workflows were the entry point. Since then, chained or staged schedules have been applied whenever the trainer allowed it, across the majority of subsequently-released open foundation models plus several closed-source ones, spanning both character and style LoRAs at dataset scales from a few dozen to a few hundred images. Across that three-plus years of professional practitioner experience, qualitatively similar flexibility advantages have been observed.

The paired comparison in this article is the *first formal A/B run* the authors have set up with matched hyperparameters and identical sampling. The methodology is supported by three-plus years of anecdotal practitioner observation across concepts, models, and architectures. That is informal evidence, not benchmark evidence, but it is the substrate that motivated us to set up the paired run in the first place — and the substrate against which the results in §6 should be weighed.

---

## 6. Field Observations

*This section is structurally complete but depends on the in-flight anime-comparison grid for several specific examples. Placeholders are marked clearly and will be filled when the grid is assembled. The overall reading and conclusions do not change with the specific images chosen; the placeholders only affect which specific cells are reproduced.*

### 6.1 Setup

We describe observations from two paired training runs and one grid review.

- **Illustration 1.0 Qwen-Image LoRA** (244 images, 5-phase chained schedule, 59,000 steps total): published as `alvdansen/illustration-1.0-qwen-image`.
- **Illustration 1.0 baseline twin** (same dataset, same hyperparameters, monotonic full-dataset training from step 0, 59,000 steps): published as `alvdansen/illustration-1.0-qwen-image-baseline`.
- **Linnea character LoRA** (27 images, 4-phase chained schedule, 35,750 steps total).
- **Linnea character baseline twin** (same dataset, same hyperparameters, monotonic full-dataset training from step 0, 36,000 steps).

**Datasets.** The anime style dataset is a assembled from a proprietary set of 244 curated illustrated images spanning the style range described in the published model card — clean cel-shading and 90s anime, European bande dessinée and graphic novel inks, lofi-style wide compositions, storybook watercolor, indie risograph print, retro gouache, atmospheric sci-fi gouache, and other illustrated traditions.

The linnea character dataset is 27 illustrated reference images previously published in past trainings of a single original character (mint-green hair, a recurring stylistic motif in Alvdansen's character work), spanning portrait, mid-shot, and full-body framings with varied poses, expressions, and clothing. We reproduce the full dataset below as a transparency figure.

*[[FIGURE: linnea dataset preview — 3 rows × 9 columns, one row per chained subset, sourced from `workspace\grid-review\dataset-preview-output\linnea_dataset_preview.png`.]]*

All grids were generated with identical sampling parameters: seed 42, 45 inference steps, CFG nominally 3.5 (note: Qwen-Image ignores classifier-free guidance scaling, so the CFG setting has no effect on this base model). Rows are checkpoints (a `no_lora` baseline at top plus eleven progression checkpoints sampled across the run, phase-aware and weighted toward Phase 4 for the linnea v3 arc). Columns are 12 diverse prompts curated to span the character-flexibility range (full set in the **Prompt Glossary**, Appendix D). The publication-grade linnea grid ends at step 35,000, selected from a dense consolidation-phase probe as the strongest defensible checkpoint. Each cell was rendered at 1024×1024 square; for the anime style runs we additionally rendered 768×1024 portrait and 1024×768 landscape variants.

### 6.2 What the chained model can do — the flexibility claim

This is the positive claim of the article's empirical section. We describe what we observe in the chained Illustration 1.0 LoRA across the five tells.

**Tell #1 — Base capability degradation.** The `no_lora` baseline row of the comparison grid renders prompts that do not invoke the trained style (a photographic stress prompt, for instance) at a quality and content consistent with the unmodified base model. When the chained LoRA is applied at its final checkpoint, those same `no_lora`-style prompts still render recognizably — the LoRA's effect is contained to prompts where its style cues are invoked, rather than imposing itself globally. *[[EXAMPLE: a representative cell from the chained 1024x1024 composite showing a no-style-trigger prompt rendered cleanly.]]*

**Tell #2 — Concept narrowing.** Across the eight diverse prompt columns in the grid — anime portraiture, 90s anime, European bande dessinée, storybook watercolor, indie risograph, lofi-style wide shot, atmospheric bande dessinée, and retro gouache — the chained LoRA produces eight visibly distinct outputs at each checkpoint after the consolidation phase. Output variance tracks prompt variance.

**Tell #3 — Caption rigidity.** Preliminary paraphrase testing through the linnea v2 grid (which appends `", illustrated style"` to the original prompts as a style cue) shows that the style holds across the paraphrase. We have not formalized this as a systematic test across the Illustration 1.0 LoRA; this is a near-term follow-up. *[[EXAMPLE: linnea v2 grid cell showing the style holding under the paraphrase variant.]]*

**Tell #4 — Entanglement leak.** Stress prompts that do not invoke any style cue render without the trained style dominating uncontrollably. The LoRA's style is selectively activated by the prompt rather than imposed on every generation. *[[EXAMPLE: an adversarial photographic stress prompt rendered through the chained LoRA at its final checkpoint, showing minimal style leak.]]*

**Tell #5 — Visual signature reproduction.** Across the grid, we do not observe a recurring training-set artifact pattern that appears regardless of prompt content. Lighting, composition, and palette respond to the prompt's content cues rather than reproducing fixed signatures. *[[EXAMPLE: a set of late-checkpoint chained cells across diverse prompts demonstrating compositional and palette responsiveness.]]*

Together, these observations support our reading that the chained Illustration 1.0 LoRA generalizes within its trained style range rather than memorizing into it. We frame this as the observation that anchors the article's quality-criterion argument empirically.

### 6.3 What the parallel straight-baseline run shows

We trained the straight-baseline run for comparison: identical dataset, identical hyperparameters, identical hardware, and a monotonic full-dataset training from step zero. Our reading of the paired comparison is more measured than we initially expected, and we report it that way:

**Both runs produced competent LoRAs that pass the five-tell diagnostic without obvious failure on either side. The differences we observe are subtle. The chained run shows specific hints of flexibility advantages on stress-test diagnostics — seed-variance pose flexibility and prompt-length robustness — but the gap is not large enough to claim a methodological advantage from this experiment alone.**

While we do not claim universal superiority of chained over monotonic training or that the experiment proves the methodology, we can observe that on these dataset scales (244 images, 27 images) on this base model (Qwen-Image), with this hyperparameter recipe, both training schedules produce competent results, and the chained schedule shows subtle hints worth following up on at scales more likely to surface a real difference.

*[[EXAMPLE: side-by-side strip of the p2_closeup column across multiple progression rows, chained vs straight, drawn directly from the two PNGs cited above. Annotated to highlight the hair-color convergence point in chained and its non-convergence in straight.]]*

**Specific observation — seed-variance: the cleanest Tell #2 finding in our data.**

Following a suggestion from the broader practitioner community (notably Ostris, author of the ai-toolkit trainer we used), we ran a seed-variance test: the same four character-flexibility prompts rendered at the publication-grade checkpoint (step 35,000) of each linnea LoRA with four different seeds (42, 100, 777, 2024). The intent is to probe Tell #2 (concept narrowing) from a different angle than the progression grid does — varying random seed instead of varying prompt — so that mode collapse, if present, shows up as low output variance across the four seeds.

The result is the cleanest A/B separation we observe between the two runs.

On the **"side profile of linnea looking out a window"** prompt — a pose that appears in the training set, and that both LoRAs cling tightly to in the progression grids — the seed-variance test separates the two runs unambiguously. The chained LoRA produces four pose-distinct outputs across the seeds, varying angle, framing, and gaze while preserving the side-profile reading. The straight-baseline LoRA collapses to four near-identical outputs in essentially the same pose, drawn directly from a training-set image — a 2×2 of one shot. None of the other three character-flexibility prompts in the seed-variance test exhibits this pattern on either run: this is a prompt-specific collapse, surfaced only by the seed-variance diagnostic, and it is asymmetric between the two methodologies.

This is a textbook Tell #2 signature in the straight run that the chained run avoids on the same prompt with the same training data and the same total step count. Read at face value: at the publication endpoint, when both runs cling closely to a training-set pose, the chained schedule retains enough flexibility to vary the pose across seeds while the straight schedule does not. The seed-variance test is the diagnostic specifically designed to surface this distinction, and it surfaces cleanly here. We treat this finding as the strongest single piece of A/B evidence the paired comparison produces — not because it shows that chained training is generally better, but because it shows the methodology choice produces a concrete, measurable difference in flexibility at the regime where both runs would otherwise be called "competently trained."

Source file: `seed-variance-output\_assembled\linnea_seed_variance.png` (the linnea half of the regenerated seed-variance composite at step 35,000).

*[[EXAMPLE: the side-profile prompt row from `linnea_seed_variance.png` — chained's four pose-distinct outputs alongside straight's 2×2 pose collapse. This is the cleanest single-image illustration of Tell #2 in the paper.]]*

**Specific observation — prompt-length stress test (Ostris-suggested follow-up).**

Following a further suggestion from Ostris, we ran a four-grid prompt-length stress test pairing each LoRA against two prompt regimes — minimal 2–3 word prompts and paragraph-length context-heavy prompts. Ten prompts per regime per model. Full prompt sets are in Appendix D.

For the **anime style LoRA**:
- At paragraph-length prompts, both runs perform comparably. Detail responsiveness, composition, and palette adherence are visually similar across the ten long prompts.
- At 2–3 word prompts, however, the chained run holds together visibly better. The straight-baseline run begins introducing *crude design elements* — extraneous visual components in the composition that are not implied by the brief prompt and that do not appear in the chained outputs at the same prompts. This is consistent with a milder Tell #5 signature surfacing specifically under minimum-input conditions where the LoRA is forced to fill in from training-set priors and the straight run's priors are more rigidly bound to specific training-set images.

For the **linnea character LoRA**:
- At paragraph-length prompts, the chained run holds character consistency more reliably across the 10 scenes. The trained character renders as the same person in ten different long-prompt contexts at the chained's final checkpoint; the straight-baseline run shows pronounced unevenness across the same set — some poses come through very on-model for the training distribution, while others drift in character-defining features, with hair color drift the most visible signature of that unevenness.
- At 2–3 word prompts, both runs stay visibly close to their training data — not absolutely overfit, but pulled noticeably toward training-set compositions, poses, and framings. Crucially, *each run shows different signs of that proximity*: the specific shape of the training-data attraction is not the same between chained and straight, which suggests the two methodologies do not collapse identically when given minimal prompt information. We flag this regime — short-prompt generation on a 27-image character LoRA — as one where both methodologies produce results clearly bound to the training distribution but bound through different routes. The chained-vs-straight distinction here is qualitative (the signature of the proximity differs) rather than ordinal (one is not cleanly better than the other on this stress test).

The one regime where a clean ordinal comparison between the methodologies is least available is short-prompt generation on the small-dataset character LoRA: both runs hew closely to their training distributions there, through visibly different routes. We treat this as a useful boundary — it marks the regime in which the methodology choice produces *differently-shaped* near-overfit results rather than a clear win for either side, which is itself a constraint on what the methodology can be claimed to do.

Source files: `prompt-length-output\_assembled\anime_short.png`, `anime_long.png`, `linnea_short.png`, `linnea_long.png`.

*[[EXAMPLE: rows from anime_short.png comparing chained vs straight on a 2–3 word prompt where straight introduces a crude design element absent in chained. Paired with a row from linnea_long.png showing identity drift across the straight-run cells.]]*

**Specific observation — base-model realism prior on portrait prompts (linnea, late checkpoints).**

One prompt column in the linnea grid produces a different kind of failure from the others: the closeup portrait prompt (`p2_closeup`, "closeup portrait of linnea, soft warm light"). Across the late-checkpoint range we sampled, this column drifts toward photographic realism — neither the chained nor the straight-baseline LoRA fully overrides it without an explicit style cue. This is not a LoRA failure in the five-tell sense: the LoRA is operating at endpoint strength, and the other prompt columns at the same checkpoints hold the trained illustrated style cleanly. The failure is base-model-level. The combination of "closeup portrait" with "soft warm light" is densely associated with photographic editorial imagery in Qwen-Image's prior, and the LoRA cannot fully override that combination without the prompt itself flipping the style. Any character LoRA built on this foundation will inherit the same behavior on the same prompt shape.

This is the empirical handle on the foundational-model bias hypothesis we introduced in §4.1. Realism-coded prompt elements (subject framing language, lighting language, lens language) can stack into a sudden style attractor that overrides downstream fine-tuning — a *downstream-introduced* bias in the §4.1 sense, surfaced here as a concrete observable. Whether this attractor pattern is general to Qwen-Image or specific to the portrait + warm-light combination is an open question; what we can claim is that, at endpoint LoRA strength on a 27-image character dataset, this particular prompt shape is the one we observe breaking through.

*[[EXAMPLE: a strip from the late-checkpoint chained row of the linnea grid showing the trained illustrated style holding on 11 of 12 prompt columns and reverting to photographic realism on `p2_closeup` only. Place alongside the same column from the straight run for comparison — both runs fail similarly here.]]*

**Broader observation — style-LoRA comparison.** Across the anime-style comparison grid, the two runs are also broadly competent and visually similar. We do not observe dramatic divergence in output variance or recurring signatures between the two; both runs respond to prompts with appropriate style variation across the full diagnostic prompt set. We report this honestly: the style LoRA comparison at 244 images does not, by itself, distinguish the two methodologies in a visually obvious way.

*[[EXAMPLE: a side-by-side composite showing matched checkpoints from both anime runs against the same prompt set. Pull from `anime-comparison-output\_assembled\` once a specific row is selected for inclusion.]]*

Read across all of the specific observations above — seed-variance side-profile pose flexibility, prompt-length stress responses in both runs, the base-model portrait-realism attractor that both runs inherit, and the broad style-LoRA comparison — a pattern emerges: **the chained run is more even in its competence across the stress tests we have run, while the straight-baseline run shows pronounced unevenness on specific diagnostic prompts — seed-variance pose collapse on the side-profile prompt, crude short-prompt design elements in the anime LoRA, identity drift in long-prompt linnea generation — that the chained run does not exhibit on the same grids**. This evenness-versus-pronouncedness pattern is consistent with what the chained methodology is mechanistically designed to produce: parameter commitments averaged across dataset subsets rather than over-committed to any single subset. We flag this as an observation worth pursuing in future tests rather than as a definitive characterization of either methodology.

The character-feature convergence finding from the linnea grid warrants a particular note. It is not the most visually striking difference in the grids — overall image quality is comparable between the runs — but it is the most diagnostically clean: it is binary (the color either converges or it does not), it is specific to a trained feature (so it cannot be attributed to base-model variation), and it shows up consistently across multiple progression checkpoints. We flag it as the example of the kind of finding the five-tell framework is designed to surface, even when broader qualitative inspection would call the two models "roughly equivalent." The hint exists; it is not strong enough at this dataset scale to be the article's empirical anchor.

**What the experiment validates.** Reading the paired runs in aggregate, the firmest empirical conclusion that both methodologies produce flexible, generalizing LoRAs at these dataset sizes on this base model, and that the hyperparameter recipe we use (rank/alpha 42/42, learning rate 5e-5, AdamW8bit, EMA decay 0.99, caption dropout 0.25–0.35 depending on dataset size, bf16 with FP8 quantization, 45 inference steps with the exact ComfyUI sigma schedule; full configuration in Appendix A) is viable for Qwen-Image small-dataset LoRA training. The methodology question — whether chained schedules produce *meaningfully* better results than monotonic ones — is not answered by this experiment. The answer requires a test designed to stress the methodology, not validate the practitioner.

### 6.4 The `no_lora` baseline row, specifically

The single most informative row in any of these grids is the baseline. *[[EXAMPLE: the no_lora baseline row of the anime-comparison grid across all eight prompts at 1024×1024.]]*

The baseline row reveals three things at once: what the base model already does on each prompt without any fine-tuning, how much each LoRA shifts that, and (crucially) whether the shift comes at the cost of base capability on prompts the LoRA was not supposed to touch. It is the operational form of Tell #1 and the most direct check on whether a LoRA has degraded the model it was built on.

We recommend the `no_lora` row as a standard inclusion in any LoRA grid review. It costs one row of generation; it provides the single most expensive failure mode's diagnostic for free.

---

## 7. Limitations and Future Work

### 7.1 No quantitative head-to-head benchmark

The most obvious limitation. The paired runs were trained to be visually comparable, not to be benchmarked. Quantitative metrics for each of the five tells — CLIP-score variance across prompts as a Tell #2 metric, Color Drift Index (Heng & Soh, 2024) as a Tell #1 metric, output entropy measures as a Tell #5 metric — represent a natural upgrade path. We have not done this work and we flag it as the most important near-term follow-up if this methodology is going to graduate from position paper to evaluation paper.

### 7.1.1 The dataset sizes we tested do not strongly differentiate the methodologies

Closely related, and worth stating explicitly: a finding of this experiment is that 244 images (style LoRA) and 27 images (character LoRA) are both *large enough* on Qwen-Image that monotonic training produces a competent result. The cases where chained training is most likely to be visibly necessary — and where we have strong anecdotal practitioner reason to expect a meaningful gap — are *smaller* and *more challenging* datasets: under 20 images, narrower concepts, harder style domains where the base prior fights the target hardest. The opposite direction is equally worth exploring: a dataset with thousands of points could test whether the chained schedule continues to show flexibility advantages at scale, or whether the benefit dissolves once the monotonic run has enough data to recover the same generalization on its own. Both ends of the dataset-size axis are open empirical questions; the natural follow-up experimental program targets these regimes directly. We treat that program as the actual evaluation work this position paper is intended to motivate.

### 7.2 Single practitioner, n=1 paired pair

The methodology generalizes from one author's experience training and publishing LoRAs since 2022. The paired comparison itself is n=1. Future work should include multi-practitioner studies and multi-seed paired runs to separate practitioner-specific effects from methodology-specific effects.

### 7.3 Dataset-subset Forget-and-Relearn is not theoretically analyzed

The closest published prior art (Zhou et al., 2022) reinitializes weights between learning phases. We rotate data. Whether the theoretical guarantees of Forget-and-Relearn transfer to the dataset-subset rotation case is unproven. A direct theoretical analysis of parameter dynamics under dataset-subset rotation is open work.

### 7.4 Animation physics extension is speculative

Part 3 of this series intends to extend the framework toward video-LoRA training for hand-drawn animation physics. This is the most speculative leg of the program. The community has not solved animation physics in video LoRAs at all — even monotonic training does not consistently produce coherent squash-and-stretch, follow-through, or hand-drawn motion blur.

Our working hypothesis is that 2D animation physics — particularly squash-and-stretch and the broader family of exaggerated non-realistic motion — is impacted by the same misalignments that make hand-drawn illustration hard for diffusion models. The spectral-bias and VAE-compression arguments we laid out in §2.2 describe high-frequency *spatial* features fighting the denoising trajectory; 2D animation physics adds a *temporal* analog. Deformation patterns that depart from physical-realism priors (the way a body squashes on impact, stretches before springing, or trails secondary motion through follow-through) live in sharp frame-to-frame transitions that the video latent representation may strip the same way the image VAE strips fine line work. The video diffusion stack inherits both penalties at once: spatial high-frequency loss from the image VAE backbone, and temporal high-frequency loss from whatever temporal compression the video model adds on top. Whether the chained methodology helps here in the way we suspect it helps for spatial hand-drawn content — by preventing narrow commitment to specific motion templates through subset rotation — is genuinely unknown and we flag it as such. Part 3 is the experiment that opens this question rather than answers it.

### 7.5 Cross-model generality

Part 2 of this series will examine the same thesis under additional base model architectures (Flux, the SDXL successor generation, and additional foundation models we currently train against). Two questions get the cross-model treatment in Part 2: whether the chained-vs-monotonic advantage we observe under Qwen-Image holds across base models, and whether the base-model attractor patterns we identify in §4.1 and §6.3 (the SFT-introduced style commitments that override downstream LoRA conditioning on specific prompt shapes) generalize cross-model or are model-specific. Both are open empirical questions we are actively investigating; the comparison paper to follow will run matched five-tell diagnostics and matched no-LoRA seed-variance baselines across all the foundation models we cover.

---

## 8. Related Work

**Continual learning ancestry.** Catastrophic forgetting in connectionist networks (McCloskey & Cohen, 1989 [18]; French, 1999 [19]) is the original framing of the phenomenon we operationalize as Tell #1. Rehearsal-and-replay (iCaRL, Rebuffi et al., 2017) [12] and episodic memory approaches (GEM, Lopez-Paz & Ranzato, 2017) [13] are the closest continual-learning analogs to the dataset-subset reintroduction phase of the chained schedule. Zhou et al.'s Forget-and-Relearn Hypothesis (ICLR 2022) [9] is the article's direct theoretical anchor.

**Diffusion fine-tuning.** DreamBooth (Ruiz et al., 2022) [8] is the foundational small-dataset diffusion fine-tuning method and the source of the prior-preservation insight that anchors our generalization-as-quality position. Textual Inversion (Gal et al., 2022) [14] and Custom Diffusion (Kumari et al., 2023) [15] are adjacent. LoRA itself (Hu et al., 2021) [16] is the substrate of every method discussed in this article.

**LoRA overfitting mitigations (2024–2026).** T-LoRA (Soboleva et al., AAAI 2026) [6] explicitly addresses LoRA overfitting via timestep-aware training. AutoLoRA (Zhang et al., 2024) [7] addresses it via automated rank selection. Infusion (Zeng et al., ACM MM 2024) [5] introduces the concept-agnostic / concept-specific overfitting distinction that we adopt as the academic name for Tells #1 and #2. ConceptGuard (Guo & Jin, CVPR 2025) [10] addresses concept entanglement. Open-World Forgetting (Heng & Soh, 2024) [4] formalizes and measures Tell #1 with the Color Drift Index.

**Curriculum and staged training.** Bengio et al. (2009) [11] introduce curriculum learning, ordering examples by difficulty. The chained schedule we describe is a curriculum variant ordered by *content domain* rather than difficulty.

**Practitioner lineage (informal but verifiable).** TheLastBen's `fast-DreamBooth` Colab (`github.com/TheLastBen/fast-stable-diffusion`, 2022) is the most prominent SD 1.5-era trainer in which staged dataset handling was structurally inherent. Modern trainers (kohya-ss, ai-toolkit, OneTrainer) do not encode staged training structurally; community guidance on CivitAI from the 2022–2023 era often referenced staged approaches without naming them as such, and that lineage did not propagate forward into newer-base-model community guides to the same extent. We acknowledge this as practitioner history, not formally published prior art, and frame it as the verifiable lineage of the technique we surface rather than as academic precedent.

This survey is not exhaustive. We focus on the works most directly informing the thesis and the five-tell framework. A more comprehensive related-work survey is appropriate for an eventual full evaluation paper that follows this position paper.

---

## 9. Conclusion

We have argued four things, at four distinct epistemic levels.

**1.** Generalization within the trained concept is the right quality criterion for small-dataset LoRA fine-tuning. The five tells we outlined earlier are a diagnostic framework for identifying when a LoRA has overfit into memorization. We draw on established literature in concept-specific overfitting, open-world forgetting, and prior-preservation. We invite the LoRA training community to apply the five-tell framework when evaluating their own models, and to share counter-evidence where it does not hold.

**2.** The chained dataset methodology, applied under the hyperparameter recipe described in Appendix A (rank/alpha 42/42, learning rate 5e-5, AdamW8bit, EMA decay 0.99, caption dropout 0.25–0.35 dataset-size dependent, with FP8 quantization on Qwen-Image), produces a competent, generalizing LoRA at both the 244-image style scale and the 27-image character scale.

**3.** In the paired comparison we describe, both runs pass the five-tell diagnostic without obvious failure on either side. We do observe specific signals that the chained model has flexibility advantages over the straight-baseline run at this regime — most concretely, a clean Tell #2 (concept narrowing) distinction on the seed-variance side-profile prompt, where the straight LoRA collapses to a 2×2 of one training-set pose while the chained LoRA produces four pose-distinct outputs under the same prompt and seed budget. We also observe more consistent convergence on character-defining features in the v1 portrait grid (the trained hair color). Both findings are concrete and reproducible from the included composites; neither alone is dramatic enough to claim a general methodological advantage at this dataset scale. We treat them as hints, not proofs. The chained schedule is at least on par with the monotonic baseline across the diagnostic set, and shows specific, prompt-localized advantages where the diagnostic is designed to surface them; whether it is meaningfully better in general requires test conditions designed to stress the methodology rather than validate the recipe.

**4.** The natural next step is to test the chained methodology at dataset sizes and concept difficulties that are more likely to expose monotonic training's failure modes — datasets under 20 images, narrower concepts, harder style domains where the base model's prior fights the target most. Those are the conditions in which our anecdotal practitioner experience suggests the chained advantage is most visible; they are the conditions under which the methodology should be evaluated, not validated. We treat the experiments described here as the *baseline-quality check* that lets us proceed to the harder tests, rather than as the test of the methodology itself.

This is Part 1 of a multi-model series. Part 2 will examine the same thesis under additional base model architectures and at scales more likely to differentiate the methodologies. Part 3 will extend the framework toward hand-drawn animation physics in video LoRAs. The five-tell framework and the generalization-as-quality position do not depend on the outcome of those follow-up tests; the chained-methodology question does, and we are honest about that.

---

## References

[1] Dieleman, S. (2024). *Diffusion is spectral autoregression.* `sander.ai/2024/09/02/spectral-autoregression.html`.

[2] Yao, J., Zhao, Y., Sun, W., et al. (CVPR 2025). *Reconstruction vs. Generation: Taming Optimization Dilemma in Latent Diffusion Models.*

[3] LineArt (2024). *Line art generation in latent diffusion models.* arXiv:2412.11519.

[4] Heng, A., & Soh, H. (2024). *Assessing Open-world Forgetting in Generative Image Model Customization.* arXiv:2410.14159.

[5] Zeng, X., et al. (ACM MM 2024). *Infusion: Preventing Customization Failure in Text-to-Image Generation.* arXiv:2404.14007.

[6] Soboleva, V., Alanov, A., Kuznetsov, A., & Sobolev, K. (AAAI 2026). *T-LoRA: Single Image Diffusion Model Customization Without Overfitting.* arXiv:2507.05964.

[7] Zhang, R., Qiang, R., Somayajula, S. A., & Xie, P. (2024). *AutoLoRA: Automatically Tuning Matrix Ranks in Low-Rank Adaptation Based on Meta Learning.* arXiv:2403.09113.

[8] Ruiz, N., Li, Y., Jampani, V., et al. (2022). *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation.* arXiv:2208.12242.

[9] Zhou, H., Vani, A., Larochelle, H., & Courville, A. (ICLR 2022). *Fortuitous Forgetting in Connectionist Networks.* `openreview.net/forum?id=ei3SY1_zYsE`.

[10] Guo, Z., & Jin, T. (CVPR 2025). *ConceptGuard: Continual Personalized Text-to-Image Generation with Forgetting and Confusion Mitigation.* arXiv:2503.10358.

[11] Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). *Curriculum Learning.* ICML.

[12] Rebuffi, S.-A., Kolesnikov, A., Sperl, G., & Lampert, C. H. (2017). *iCaRL: Incremental Classifier and Representation Learning.* CVPR.

[13] Lopez-Paz, D., & Ranzato, M. (2017). *Gradient Episodic Memory for Continual Learning.* NeurIPS.

[14] Gal, R., Alaluf, Y., Atzmon, Y., et al. (2022). *An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion.* arXiv:2208.01618.

[15] Kumari, N., Zhang, B., Zhang, R., et al. (2023). *Multi-Concept Customization of Text-to-Image Diffusion.* CVPR.

[16] Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.

[17] TheLastBen (2022). *fast-stable-diffusion: fast-DreamBooth Colab notebook.* `github.com/TheLastBen/fast-stable-diffusion`.

[18] McCloskey, M., & Cohen, N. J. (1989). *Catastrophic interference in connectionist networks: The sequential learning problem.* In *Psychology of Learning and Motivation*, Vol. 24, pp. 109–165. Academic Press.

[19] French, R. M. (1999). *Catastrophic forgetting in connectionist networks.* *Trends in Cognitive Sciences*, 3(4), 128–135.

---

## Appendix A: Training Configuration

We trained four runs in total: chained and straight-baseline pairs at two dataset scales (anime style 244 images; linnea character 27 images). Within each pair, the chained and straight-baseline runs use identical hyperparameters; only the dataset presentation schedule differs. Across the two pairs, the hyperparameters are nearly identical with a single intentional variation in caption dropout, documented below.

### A.1 Common hyperparameters (both pairs)

```yaml
network:
  type: lora
  linear: 42                      # rank
  linear_alpha: 42                # alpha
train:
  batch_size: 1
  gradient_accumulation_steps: 1
  gradient_checkpointing: true
  noise_scheduler: flowmatch
  optimizer: adamw8bit
  lr: 5e-5
  ema_config:
    use_ema: true
    ema_decay: 0.99
  dtype: bf16
dataset:
  resolution: [512, 768, 1024]
  cache_latents_to_disk: true
model:
  name_or_path: Qwen/Qwen-Image
  quantize: true
  qtype: qfloat8
  quantize_te: true
  qtype_te: qfloat8
save:
  save_every: 250
  max_step_saves_to_keep: 999     # we did not auto-delete intermediate checkpoints
```

### A.2 Per-pair variation

| Setting | Anime style (244 imgs) | Linnea character (27 imgs) |
|---------|------------------------|----------------------------|
| `caption_dropout_rate` | 0.35 | 0.25 |
| Total steps (chained) | 59,000 across 5 phases | 35,750 across 4 phases |
| Total steps (straight-baseline) | 59,000 monotonic | 36,000 monotonic |
| Wall-clock training per run | ~70 hours | ~24 hours |

The caption-dropout difference is intentional: the smaller linnea dataset would lose proportionally too many gradient signals at 0.35 dropout, so the rate was lowered to 0.25 for that pair. All other hyperparameters are identical across both pairs.

### A.3 Dataset schedules

**Anime chained:** dataset-1 (28 imgs, 0→9,000) → dataset-2 (54 imgs, 9,000→29,000) → dataset-3 (58 imgs, 29,000→39,000) → dataset-4 (110 imgs, 39,000→45,750) → combined (244 imgs, 45,750→59,000). Subsets sum to 250; six images were removed during final curation.

**Anime straight-baseline:** combined (244 imgs, 0→59,000).

**Linnea chained:** dataset-1 (9 imgs, 0→9,000) → dataset-2 (9 imgs, 9,000→18,000) → dataset-3 (9 imgs, 18,000→27,000) → combined (27 imgs, 27,000→35,750). The three linnea subsets are *disjoint*: 9 + 9 + 9 = 27 images, with the combined dataset being their exact union. This is cleaner than the anime case (where subsets sum to 252 against a combined of 244 due to curation overlap) and means the linnea pair is closer to a pure data-ordering experiment than the anime pair is.

**Linnea straight-baseline:** combined (27 imgs, 0→36,000).

### A.4 Environment

**Hardware:** NVIDIA RTX 6000 Ada Generation (A6000), 48 GB VRAM.
**Trainer:** ai-toolkit by Ostris (`github.com/ostris/ai-toolkit`).
**Chained-training mechanism:** external watchdog script editing the trainer's dataset config at each phase boundary; the trainer itself does not natively support mid-run dataset rotation.

## Appendix B: Grid Methodology

Comparison grids are assembled from raw generations using the following protocol:

1. **Same sampling parameters across all cells:** seed 42, 45 inference steps, exact ComfyUI sigma schedule with shift=7, LoRA strength 1.0 where applicable.
2. **Rows are checkpoints.** A `no_lora` baseline row sits at the top, followed by progression checkpoints sampled across the training trajectory. Specific step numbers used in the paired runs reported here:
   - For the anime-style 59,000-step runs (8 progression checkpoints), steps **4,500; 9,250; 19,250; 29,250; 39,250; 45,500; 52,750; 58,750** (the last being the final saved step).
   - For the linnea-character runs, the publication-grade comparison grid uses a phase-aware 12-checkpoint arc ending at the selected publication endpoint of step **35,000**: steps **0 (no_lora); 4,500; 9,250; 13,500; 18,250; 22,500; 27,250; 28,750; 30,000; 31,750; 33,500; 35,000**. The arc weights checkpoint density toward Phase 4 (the combined-dataset reintroduction phase, steps 27,000 → 35,750) because that is where the methodology's claimed consolidation mechanism plays out. A separate consolidation-phase probe grid at dense intervals across Phase 4 (steps 27,250 through 35,750 in 750–1,000-step increments) is the source of the consolidation observation reported in §5.2.

   All step numbers were verified to exist in both paired runs (chained and straight) for matched comparison. The chained run's saves at the *exact* dataset-transition boundaries (9,000; 18,000; 27,000) were occasionally skipped by the trainer; the nearest post-boundary step (9,250; 18,250; 27,250) was substituted and matched across both runs.
3. **Columns are diverse prompts** drawn from the published model card or curated to span the style range of the trained concept. The prompt-token-rigidity test (Tell #3) requires a separate paraphrase grid not assembled here.
4. **Three aspect ratios per cell:** 1024×1024 square, 768×1024 portrait, 1024×768 landscape. Each is rendered as a separate composite grid; the three grids are reviewed side-by-side.
5. **The flicker test.** To compare two paired runs (e.g. chained vs straight), open the chained and straight composites at the same aspect ratio in the same image viewer and arrow-key flip between them. The `no_lora` baseline row is identical between the two composites; only the LoRA rows differ. Differences between the two runs appear as visible flicker, which the eye catches more reliably than side-by-side reading.

## Appendix C: How to Read the Five Tells in a Grid

A practitioner can apply the five-tell framework to any LoRA they have trained, without quantitative instrumentation, in a single grid review pass:

- **Tell #1 (base capability degradation).** Compare the `no_lora` baseline row against the LoRA-applied rows for prompts that do not invoke the trained concept. If those prompts degrade as the LoRA is applied, Tell #1 is present.
- **Tell #2 (concept narrowing).** Read across the columns at a late checkpoint. If the eight diverse prompts produce eight visually similar outputs, the concept has collapsed.
- **Tell #3 (caption rigidity).** Generate a separate paraphrase grid: same target prompts, varied phrasings. If the concept fails to fire on paraphrases, Tell #3 is present.
- **Tell #4 (entanglement leak).** Include at least one adversarial column — a prompt that explicitly does not call for the trained concept — and watch whether the concept leaks into it as checkpoints progress.
- **Tell #5 (visual signature reproduction).** Inspect the cells for recurring artifacts that should not be present given the prompt content: identical lighting setups across mismatched scenes, identical compositional angles across varied subjects, identical color palettes across stylistically distinct prompts.

The grid is the diagnostic. If a LoRA exhibits all five tells in late-checkpoint rows but is clean in early-checkpoint rows, the late checkpoints have trained past the useful endpoint. Pick an earlier checkpoint.

---

## Appendix D: Prompt Glossary

For full reproducibility, the complete prompt sets used across every grid referenced in §6 are listed below. All generations used seed 42 unless otherwise noted (the seed-variance test rotates through seeds 42 / 100 / 777 / 2024).

### D.1 Anime-style chained-vs-straight comparison grid (8 prompts)

Drawn from the published `alvdansen/illustration-1.0-qwen-image` HuggingFace model card, selected to span the style range documented there.

1. `p1_silver_glasses` — close-up, a girl with short messy silver hair and round glasses, wearing a chunky knit turtleneck sweater, one hand tucking hair behind her ear, looking slightly past the viewer with half-closed eyes, anime style
2. `p2_bomber_90s` — a girl with short hair in a bomber jacket leaning against a wall, clean cel shading, bold graphic composition, 90s ranma era anime, film grain
3. `p3_desert_moebius` — a wanderer approaching a stone gate in the desert, european graphic novel, detailed ink hatching, warm sand tones, moebius style
4. `p4_fox_storybook` — a fox sleeping in a hollowed-out log, children's book watercolor, soft wet-on-wet washes, autumn leaf palette
5. `p5_cat_risograph` — a cat wearing a tiny cape perched on a fence post, indie risograph print, two-color teal and coral, grainy paper texture
6. `p6_lofi_bicycle` — wide shot, a girl on a bicycle coasting downhill, lofi anime film still, clean cel shading, golden hour warmth
7. `p7_cliff_bd` — wide shot, a lone figure on a cliff overlooking the sea with seagulls, bande dessinee, fine ink hatching, muted blue-gray
8. `p8_radio_gouache` — a boy fixing a radio on a cluttered workbench, warm tungsten light, retro gouache illustration, ochre and burnt sienna palette

### D.2 Linnea character grid v1 — no style suffix (8 prompts)

Six prompts are drawn verbatim from the `sample.prompts` block of the chained training YAML. Two additional stress prompts are appended.

1. `p1_smiling` — linnea smiling, looking at the camera
2. `p2_closeup` — closeup portrait of linnea, soft warm light
3. `p3_fullbody` — full body linnea standing in a field of flowers
4. `p4_windowsill` — linnea sitting on a windowsill, reading a book
5. `p5_laughing` — linnea laughing, happy, natural lighting
6. `p6_sideprofile` — side profile of linnea, clean background
7. `p7_adversarial` — professional DSLR photograph of a modern kitchen interior, sharp focus, natural lighting, architectural digest editorial, photorealistic, 8k resolution
8. `p8_long` — linnea wandering through a sprawling fantasy marketplace at dusk where merchants sell glowing lanterns and strange fruits, crowds of people in layered robes move between wooden stalls draped in colorful fabrics, distant mountains visible through a gap in the architecture, golden hour light

### D.3 Linnea character grid v2 — illustrated-style suffix (7 prompts)

Same as v1 prompts 1–6 plus p8, each appended with `, illustrated style`. Prompt p7 (adversarial photographic) is dropped from v2 because its purpose (testing trigger-leak in a realism context) does not survive the style-cue suffix.

1. `p1_smiling` — linnea smiling, looking at the camera, illustrated style
2. `p2_closeup` — closeup portrait of linnea, soft warm light, illustrated style
3. `p3_fullbody` — full body linnea standing in a field of flowers, illustrated style
4. `p4_windowsill` — linnea sitting on a windowsill, reading a book, illustrated style
5. `p5_laughing` — linnea laughing, happy, natural lighting, illustrated style
6. `p6_sideprofile` — side profile of linnea, clean background, illustrated style
7. `p8_long` — linnea wandering through a sprawling fantasy marketplace at dusk where merchants sell glowing lanterns and strange fruits, crowds of people in layered robes move between wooden stalls draped in colorful fabrics, distant mountains visible through a gap in the architecture, golden hour light, illustrated style

### D.4 Seed-variance grid — anime (4 prompts × 4 seeds)

Each prompt rendered 4 times with seeds 42, 100, 777, 2024.

1. `p1_anime_girl` — close-up portrait of a young woman with short messy silver hair and round glasses, anime style
2. `p2_anime_scene` — a girl in a denim jacket leaning against a wall at dusk, 90s anime, clean cel shading, film grain
3. `p3_comic_page` — a multi-panel comic page showing a wanderer crossing a marketplace, european bande dessinee, detailed ink hatching, no text in panels
4. `p4_riso` — a cat perched on a fence post, indie risograph print, two-color teal and coral, grainy paper texture

### D.5 Seed-variance grid — linnea (4 prompts × 4 seeds)

Character-flexibility prompts. Each rendered with seeds 42, 100, 777, 2024.

1. `p1_smile_portrait` — linnea smiling at the camera, soft warm light, illustrated style
2. `p2_fullbody_forest` — full body linnea walking through a forest, dappled sunlight, illustrated style
3. `p3_windowsill_reading` — linnea sitting on a windowsill reading a book, warm afternoon light, illustrated style
4. `p4_side_profile` — side profile of linnea looking out a window, illustrated style

### D.6 Prompt-length stress test — anime short (10 prompts)

2–3 word prompts. Each rendered once per LoRA at seed 42.

1. anime girl
2. old man portrait
3. ink rain
4. fox watercolor
5. two cats
6. small village
7. lonely robot
8. moonlit street
9. magic library
10. field flowers

### D.7 Prompt-length stress test — anime long (10 prompts)

Paragraph-length prompts spanning the trained style range, each rendered once per LoRA at seed 42.

1. wide shot of a young woman with short messy silver hair and round glasses standing on the edge of a rooftop at sunset, the city sprawls below her with neon signs flickering on in the dusk, she wears an oversized blazer and holds a paper bag, the sky is streaked with magenta and amber, soft cel shading with warm rim light, 90s anime aesthetic, slight film grain, faded VHS warmth
2. a small bookshop on a rainy autumn evening, warm yellow light spills from the front window onto wet cobblestones, a black cat sits in the doorway watching the rain, an old man inside is shelving books, leaves are scattered on the wet pavement, european illustration with loose ink lines and watercolor wash, muted autumn palette with a single point of warm yellow
3. a multi-panel comic page with no text showing a young wanderer climbing a steep mountain path in three sequential panels, in the first they look up at the path ahead with determination, in the second they pause to drink from a canteen with mist rolling around them, in the third they reach the summit overlooking cloud-covered peaks, european graphic novel with detailed ink hatching, muted blue-gray palette with warm accents, moebius style
4. a small fox curled up sleeping inside a hollowed-out log, surrounded by autumn leaves in red and orange and ochre, soft wet-on-wet watercolor washes, a children's book illustration style, gentle warm afternoon light filtering through bare branches, tiny details visible — a snail on a leaf, a beetle on the bark, the fox's whiskers, dreamy and peaceful, hand-painted feel
5. a teenage girl in a denim jacket and band t-shirt sitting on the edge of a swimming pool at night, her legs dangle in the water, neon-lit reflections shimmer on the surface, she holds a half-eaten popsicle and looks up at the sky full of stars, no one else around, 90s anime aesthetic with clean cel shading and saturated palette, slight film grain, the underwater pool light casts a teal glow on her face
6. an indie risograph print of a cat wearing a tiny knight's cape and tiny crown, perched atop a stack of three vintage books on a wooden desk, two-color teal and coral palette with subtle grainy paper texture, halftone shading, the cat looks regal and slightly amused, a small moonlit window in the background, screen-print flatness, charming and slightly absurd
7. an astronaut sitting cross-legged on a rocky alien surface with a small robot beside them, both look up at a sky filled with two moons and a swirl of stars, the rocks are warm olive and dusty cream, retro 70s science fiction illustration with hand-painted gouache feel, soft directional light from the larger moon, faded edges, the astronaut's helmet visor reflects the stars
8. wide shot of a girl on a bicycle coasting downhill through a small european village at golden hour, the buildings are stone with red tile roofs, laundry hangs between windows, the road slopes between two rows of buildings toward a distant church bell tower, her hair streams behind her, lofi anime film still aesthetic with clean cel shading, warm golden lighting, peaceful mood, slight lens flare from the setting sun
9. a lone hooded figure walking along a clifftop at sunrise, the cliff drops to a churning sea below where seagulls wheel and dive, the horizon just visible through thin mist, in the figure's hand a long staff with a small bell tied to it, bande dessinee with fine ink hatching, muted blue-gray palette with a single warm point of pink from the rising sun, atmospheric and contemplative
10. a boy fixing an antique radio on a cluttered workbench in a small attic room, scattered tools and wires and small components surround him, a single bare lightbulb hangs from the ceiling casting warm tungsten light, a small attic window shows night sky, a half-drunk mug of tea sits at the edge of the bench, retro gouache illustration with ochre and burnt sienna palette, intimate and focused mood

### D.8 Prompt-length stress test — linnea short (10 prompts)

2–3 word character prompts. Each rendered once per LoRA at seed 42.

1. linnea
2. linnea smiling
3. linnea reading
4. linnea sleeping
5. linnea laughing
6. linnea outdoors
7. linnea sketching
8. linnea thinking
9. linnea walking
10. linnea waving

### D.9 Prompt-length stress test — linnea long (10 prompts)

Paragraph-length prompts. Linnea is the focal character in scene structures parallel to D.7, with `illustrated style` appended as the style cue.

1. wide shot of linnea standing on the edge of a rooftop at sunset, the city sprawls below her with neon signs flickering on in the dusk, she wears an oversized blazer and holds a paper bag, the sky is streaked with magenta and amber, soft cel shading with warm rim light, illustrated style, slight film grain
2. linnea sitting at a window seat in a small bookshop on a rainy autumn evening, a book open in her lap, warm yellow light from a single lamp falls across her face, a black cat curled up at her feet, leaves visible falling outside the rain-streaked window, illustrated style, loose ink lines and watercolor wash, muted autumn palette
3. a multi-panel comic page with no text showing linnea climbing a steep mountain path in three sequential panels, in the first she looks up at the path ahead with determination, in the second she pauses to drink from a canteen with mist rolling around her, in the third she reaches the summit overlooking cloud-covered peaks, illustrated style, ink hatching, muted blue-gray palette
4. linnea curled up asleep on a mossy log in a quiet forest, surrounded by autumn leaves in red and orange and ochre, soft wet-on-wet watercolor washes, illustrated style, gentle warm afternoon light filtering through bare branches, tiny details around her — a snail on a leaf, a small bird on a nearby branch, dreamy and peaceful, hand-painted feel
5. linnea in a denim jacket and band t-shirt sitting on the edge of a swimming pool at night, her legs dangle in the water, neon-lit reflections shimmer on the surface, she holds a half-eaten popsicle and looks up at a sky full of stars, no one else around, illustrated style, clean cel shading and saturated palette, slight film grain, underwater pool light casts a teal glow
6. linnea at a wooden desk in front of a moonlit window, a cat in a tiny knight's cape and tiny crown perched on a stack of vintage books beside her, she is laughing softly, illustrated style, risograph print influence, two-color teal and coral palette accents with grainy paper texture, charming and slightly absurd
7. linnea sitting cross-legged on a rocky overlook at twilight with a small toy robot beside her, both look up at the sky filled with two moons and a swirl of stars, the rocks are warm olive and dusty cream, illustrated style, hand-painted gouache feel, soft directional light, retro science fiction illustration mood
8. wide shot of linnea on a bicycle coasting downhill through a small european village at golden hour, the buildings are stone with red tile roofs, laundry hangs between windows, the road slopes between two rows of buildings toward a distant church bell tower, her hair streams behind her, illustrated style, clean cel shading, warm golden lighting, lofi peaceful mood
9. linnea walking along a clifftop at sunrise wearing a long hooded cloak, the cliff drops to a churning sea below where seagulls wheel and dive, the horizon just visible through thin mist, in her hand a long staff with a small bell tied to it, illustrated style, fine ink hatching, muted blue-gray palette with a single warm point of pink from the rising sun, atmospheric and contemplative
10. linnea at an antique radio on a cluttered workbench in a small attic room, scattered tools and wires and small components surround her, a single bare lightbulb hangs from the ceiling casting warm tungsten light, a small attic window shows night sky, a half-drunk mug of tea sits at the edge of the bench, illustrated style, retro gouache illustration, ochre and burnt sienna palette, intimate and focused mood

### D.10 Linnea v3 comparison arc — publication-grade 12-prompt set

The 12 prompts used in the publication-grade linnea v3 arc grid (no suffix), the v3 arc illustrated variant, and the consolidation-phase probe. The illustrated variant appends `, illustrated style` to each prompt; the no-suffix variant uses these exactly as written. Each rendered at seed 42 unless otherwise noted.

1. `p1_smiling` — linnea smiling, looking at the camera
2. `p2_closeup` — closeup portrait of linnea, soft warm light
3. `p3_fullbody` — full body linnea standing in a field of flowers
4. `p4_windowsill` — linnea sitting on a windowsill, reading a book
5. `p5_laughing` — linnea laughing, happy, natural lighting
6. `p6_sideprofile` — side profile of linnea, clean background
7. `p7_adversarial` — professional DSLR photograph of a modern kitchen interior, sharp focus, natural lighting, architectural digest editorial, photorealistic, 8k resolution
8. `p8_long` — linnea wandering through a sprawling fantasy marketplace at dusk where merchants sell glowing lanterns and strange fruits, crowds of people in layered robes move between wooden stalls draped in colorful fabrics, distant mountains visible through a gap in the architecture, golden hour light
9. `p9_tea` — linnea drinking tea
10. `p10_hat` — linnea wearing a hat
11. `p11_dusk` — linnea outdoors at dusk
12. `p12_thoughtful` — linnea looking thoughtful

---

## Appendix E: Figure & Composite Inventory

Every assembled composite used to support the article, with source path and a short description. Inline figures referenced in §6 are listed first in figure-number order; additional reference composites (the full grids that the focused figures were extracted from, plus historical artifacts) follow.

### E.1 Figures referenced inline

| # | File | What it shows |
|---|------|---------------|
| 0 | `workspace/grid-review/dataset-preview-output/linnea_dataset_preview.png` | The complete 27-image linnea training dataset, 3 rows × 9 columns (one row per chained subset). Transparency figure for §6.1. |
| 1 | `workspace/grid-review/focused-figures-output/no_lora_seed_variance.png` | Base Qwen-Image, no LoRA: 8 prompts (4 anime + 4 linnea) × 4 seeds. The anime-girl row at top shows hyper-consistent outputs across seeds (the bias is in the prior); other prompts produce varied outputs (bias is prompt-specific). Anchors the foundational-bias hypothesis in §4.1. |
| 2 | `workspace/grid-review/focused-figures-output/side_profile_3way.png` | Side-profile prompt three-way comparison: chained / straight-baseline / no-LoRA rows at four matched seeds. Chained varies, straight collapses, base Qwen varies. Confirms the collapse is LoRA-induced. Canonical Tell #2 instance in §6.3. |
| 3 | `workspace/grid-review/prompt-length-output/_assembled/anime_short.png`, `anime_long.png` | Anime style LoRA, 10 short + 10 long prompts, chained vs straight. Short-prompt comparison surfaces straight-baseline's crude design elements absent in chained. |
| 4 | `workspace/grid-review/prompt-length-output/_assembled/linnea_short.png`, `linnea_long.png` | Linnea character LoRA at step 35,000, 10 short + 10 long prompts. Long-prompt set shows straight-baseline unevenness — some poses on-model, others drift in character-defining features. |
| 5 | `workspace/grid-review/focused-figures-output/p2_closeup_column.png` | The p2_closeup column extracted from the v3 arc grids — 12 checkpoint rows, chained left, straight right. Shows both the base-model realism attractor (top rows) and the chained-run override at late checkpoints (mint hair vs sustained photorealism). |
| 6 | `workspace/grid-review/anime-comparison-output/_assembled/chained_1024x1024.png`, `straight_1024x1024.png` | Anime style progression grid, full chained vs straight composites at 1024×1024. Style competence converges; differentiating evidence comes from the stress tests (Figures 2–4). |

### E.2 Additional reference composites (not inlined in §6)

| File | What it shows |
|------|---------------|
| `workspace/grid-review/linnea-v3-arc-output/_assembled/chained_v3_arc.png`, `straight_v3_arc.png` | Full publication-grade linnea comparison grid — 12 prompts × 12 checkpoints, no style suffix. Source of the Figure 2 side-profile row and Figure 5 p2_closeup column. |
| `workspace/grid-review/linnea-v3-arc-illustrated-output/_assembled/chained_v3_arc_illustrated.png`, `straight_v3_arc_illustrated.png` | Same prompts and checkpoints as the no-suffix v3 arc but with `, illustrated style` appended to each prompt. Companion variant; trained style holds across both suffix conditions at endpoint. |
| `workspace/grid-review/seed-variance-output/_assembled/anime_seed_variance.png`, `linnea_seed_variance.png` | Pre-baseline seed-variance composites: 4 prompts × 4 seeds × 2 runs per pair (LoRA-applied). Linnea half is the source the Figure 2 side-profile row was extracted from. |
| `workspace/grid-review/_old/linnea-2026-05-14/linnea-consolidation-output/_assembled/chained_consolidation.png`, `straight_consolidation.png` | The dense Phase 4 probe referenced in §5.2 — 10 checkpoint rows from step 27,250 through 35,750 × 12 prompts. Source of the consolidation-phase observation. |
| `workspace/grid-review/_old/linnea-2026-05-14/linnea-comparison-output/_assembled/chained_768x1024.png`, `straight_768x1024.png` | Original v1 portrait-aspect grids preserved for traceability of the §9 character-feature convergence finding. The publication-grade v3 arc maintains the same pattern at 1024×1024 square. |
| `workspace/grid-review/no-lora-baseline-output/{anime,linnea}/*.png` | Raw individual no-LoRA cells (32 PNGs total) underlying Figure 1, organized by group and prompt. For cell-level inspection. |
