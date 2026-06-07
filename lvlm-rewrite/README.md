# LVLM — Grounded Video Question Answering

> **Research question:** Video-QA models often answer correctly while *grounding*
> incorrectly — they pick the right answer from language priors without watching the
> relevant moment. Can a lightweight, weakly-supervised temporal module close part of
> this answer-vs-grounding gap **without timestamp supervision**?

![Status](https://img.shields.io/badge/status-early%20research-orange)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Motivation (the real, measured problem)

On **NExT-GQA**, strong models reach ~**69% answer accuracy** but only ~**16% grounded
accuracy** (Acc@GQA, IoP≥0.5), while humans ground at ~**82%**. Language-only inputs retain
~80% of QA performance — direct evidence that models exploit textual shortcuts instead of
the video. This gap is large, measurable, and **not** closed by scale.

Reference: Xiao et al., *Can I Trust Your Answer? Visually Grounded Video QA* (NExT-GQA),
https://arxiv.org/abs/2309.01327

## Hypothesis

Consolidating frames into a small set of temporally-coherent **event segments** and forcing
the answer to attend through a differentiable **temporal grounding mask** will raise grounded
accuracy (Acc@GQA) while preserving QA accuracy — at a fraction of the token cost.

## Contributions (target, not yet validated)

1. A parameter-light **grounding head** (differentiable Gaussian temporal mask over frame
   similarities) trainable **without** start/end timestamp labels.
2. A **temporal consolidation** front-end (event-segment pooling) that makes grounding
   sharper and cheaper.
3. An honest **cost vs. accuracy vs. grounded-accuracy** study against released baselines.

> ⚠️ **Status: no results yet.** Numbers will be reported here only after real runs. Any
> performance figure that is not backed by a logged run in `experiments/` is not a claim.

---

## Realistic landscape (so we stay honest)

| Benchmark | SOTA (2025–26) | Notes |
|---|---|---|
| NExT-QA (MC) | ~80–85% | open 7B–72B video LLMs lead |
| NExT-GQA (grounded) | QA ~69% / **grounded ~16%** | the gap we target |
| TVQA | ~76–78% (w/ subtitles) | text-solvable |
| ActivityNet-QA | ~74% | open-ended, judge-dependent |

There is **no** honest >90% result on TVQA or NExT-QA. We do not report any.

## Relation to prior work (and where novelty must come from)

Frame→memory-node consolidation is **already explored**: MC-ViT
(https://arxiv.org/abs/2402.05861), Video-EM (https://arxiv.org/abs/2508.09486), HEM-LLM
(https://arxiv.org/abs/2409.06299), ∞-Video (https://arxiv.org/abs/2501.19098), VideoScaffold
(https://arxiv.org/abs/2512.22226). "Adaptive reasoning depth" is the Adaptive Computation
Time / early-exit / CALM family (https://arxiv.org/abs/1603.08983,
https://arxiv.org/abs/2207.07061) and is **kept only as an efficiency ablation**, not a claim.

Our differentiator is the **grounding-faithfulness** framing on NExT-GQA, and consolidation as
a *means* to cheaper/sharper grounding — benchmarked directly against the works above.

---

## Repository status

Most modules in `models/` are unvalidated scaffolds. The active, runnable entry point is the
baseline below; everything else should be treated as experimental until it has a logged run.

## Quick start

```bash
pip install -r requirements.txt          # torch, numpy, pandas, h5py, tqdm

# 1. Get NExT-GQA features + annotations (CLIP-L frame features released by the authors):
#    https://github.com/doc-doc/NExT-GQA
#
# 2. Point the config at your local paths, then run the baseline:
python experiments/nextgqa_baseline.py \
  --features_dir /path/to/nextgqa/CLIPL \
  --anno_dir     /path/to/nextgqa/annotations \
  --split val \
  --device auto
```

The baseline trains a small QA head on pre-extracted CLIP frame features and reports
multiple-choice accuracy — your first honest number. The grounding head (`--grounding`) adds
the Gaussian temporal mask and reports Acc@GQA / IoP.

## Roadmap

- [x] Honest README + realistic SOTA table
- [ ] Runnable NExT-GQA QA baseline → first accuracy number
- [ ] Add grounding head → first Acc@GQA number
- [ ] Temporal consolidation front-end + cost/accuracy ablation
- [ ] Compare vs. NExT-GQA released baselines; write up

## License

MIT.
