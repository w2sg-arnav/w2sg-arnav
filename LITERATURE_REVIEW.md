# LVLM Project — Literature Review & Honest Novelty Assessment (June 2026)

Scope: video question answering, temporal/causal reasoning, frame/token reduction &
memory consolidation, adaptive computation. Target venues: ACM ICMR / mid-tier CV.
Compute assumption: one GPU (16–24 GB) or Colab, pre-extracted features.

---

## 0. TL;DR — the three things that matter

1. **The README's numbers are fabricated and must be deleted.** Real ceilings: NExT-QA
   ~80–85%, TVQA ~76–78% (with subtitles), ActivityNet-QA ~74%, Causal-VidQA ~50–55%,
   EgoSchema ~70–75%, Video-MME ~81–87%, MVBench ~73–77%. A claim of "TVQA 92.3% → 95.7%"
   is ~15 points above the entire field with no leaderboard entry — an instant red flag.

2. **"Adaptive Reasoning Depth" is not novel.** It is the Adaptive Computation Time /
   early-exit / CALM family rebranded, with an entropy stopping signal (DeeBERT/HALT-CoT)
   and a 2025 near-exact combination (Ouro/LoopLM). Demote it to a minor ablation, not a
   contribution.

3. **"Temporal Binding" sits in a crowded space.** Consolidating frames into a small set of
   event-memory nodes preserving causal structure is largely covered by MC-ViT, Video-EM,
   HEM-LLM, ∞-Video, VideoScaffold. The ONE under-claimed wedge is a *provable O(log T)*
   merge bound + a *Markov/causal sufficiency guarantee* — but realizing that means beating
   those baselines head-to-head, which is heavy for one GPU.

**Recommendation:** pivot the framing toward the **grounding/faithfulness gap on NExT-GQA**
(the strongest risk/reward for a modest-compute student), and keep a lightweight version of
temporal consolidation as the *mechanism*, not the headline claim.

---

## 1. Realistic SOTA (2025–2026)

| Benchmark | Format | Realistic SOTA | Notes |
|---|---|---|---|
| NExT-QA | 5-way MC | ~80–85% (BIMBA 83.7%, CVPR'25) | open 7B–72B video LLMs lead; GPT-4o not on top |
| TVQA | 5-way MC | ~76–78% w/ subtitles | solvable from text; zero-shot LLMs ~26–49% |
| ActivityNet-QA | open-ended | ~74% (LLaVA-Video-72B) | judge-dependent; GPT-4o only ~57% |
| Causal-VidQA | MC + reasoning | ~50–55% (VCSR) | hard; lightly tracked |
| EgoSchema | long MC | ~70–75% (HCQA ~75%) | human ~76% |
| Video-MME | MC | ~81–87% w/ subtitles | frontier proprietary leads here |
| MVBench | 20 temporal MC | ~73–77% | GPT-4V historically only 43.5% |

Sources: BIMBA https://arxiv.org/abs/2503.09590 · MERLOT-Reserve https://arxiv.org/pdf/2201.02639 ·
LLaVA-Video https://arxiv.org/html/2410.02713v3 · VCSR https://arxiv.org/pdf/2305.04224 ·
EgoSchema https://arxiv.org/abs/2308.09126 · Video-MME https://video-mme.github.io/home_page.html ·
MVBench https://arxiv.org/pdf/2311.17005

**Verdict on >90%:** not plausible on TVQA or NExT-QA under honest evaluation.

---

## 2. "Temporal Binding" — prior art & novelty

Closest works:
1. **MC-ViT** (ICML'24, https://arxiv.org/abs/2402.05861) — consolidates each segment into K
   memory tokens (random / coreset / k-means), preserves causal order, ~16× compression.
   *Owns the consolidation mechanism.*
2. **Video-EM** (https://arxiv.org/abs/2508.09486) — dynamic event graph; nodes = event
   hypotheses with temporal anchors; **edges encode before/after AND causal dependencies.**
   *Owns the causal-structure-preserving graph.*
3. **VideoScaffold** (https://arxiv.org/abs/2512.22226) — hierarchical multi-level event
   consolidation (tree of events). *Owns the hierarchy.*
4. **HEM-LLM** (https://arxiv.org/abs/2409.06299) — adaptive event segmentation + inter-event
   causal injection.
5. **∞-Video** (https://arxiv.org/abs/2501.19098) — continuous-time Markov-style streaming
   consolidation with non-uniform granularity.

Also: MovieChat https://arxiv.org/abs/2307.16449, MA-LMM https://arxiv.org/abs/2404.05726,
ToMe https://arxiv.org/abs/2210.09461, Chat-UniVi https://arxiv.org/abs/2311.08046,
LLaMA-VID https://arxiv.org/abs/2311.17043, token-compression survey https://arxiv.org/abs/2507.20198.

**Honest verdict:** "consolidate frames into learned event nodes preserving temporal/causal
structure" is **done**. The only unclaimed combination is:
- a **provable O(log T)** balanced merge-tree budget (everyone else is O(T) or unstated), and
- a **Markov/causal sufficiency guarantee** (prior work merges heuristically with no
  information-preservation proof).

This wedge is real but demanding: to publish it you must benchmark directly against MC-ViT,
Video-EM, HEM-LLM, ∞-Video, VideoScaffold and lead with the complexity/guarantee, not the
consolidation idea.

---

## 3. "Adaptive Reasoning Depth" — prior art & novelty

- Gate `σ(wᵀR_k)` ≈ Adaptive Computation Time (Graves 2016, https://arxiv.org/abs/1603.08983),
  Universal Transformers (https://arxiv.org/abs/1807.03819), PonderNet (https://arxiv.org/abs/2107.05407).
- Entropy stopping ≈ DeeBERT (https://arxiv.org/abs/2004.12993), HALT-CoT
  (https://openreview.net/pdf?id=CX5c7C1CZa), CALM (https://arxiv.org/abs/2207.07061).
- The exact "learned gate + entropy + adaptive reasoning depth" combination ≈ **Ouro/LoopLM**
  (2025, https://arxiv.org/abs/2510.25741).
- Already applied to video: vision-token early exit (https://arxiv.org/abs/2508.15360),
  VideoAuto-R1 confidence-gated reasoning (https://arxiv.org/abs/2601.05175).

**Verdict:** not novel as a standalone contribution. Keep only as an efficiency ablation.

---

## 4. The recommended direction — closing the grounding gap (NExT-GQA)

**The open problem:** On NExT-GQA, a SOTA model scores ~69% QA accuracy but only ~16%
*grounded* accuracy (Acc@GQA, IoP≥0.5); human grounded accuracy ~82%. Blind/language-only
inputs retain ~80% of performance — models answer correctly while looking at the wrong
moments. This gap is large, measurable, NOT solved by scale, and runs on pre-extracted
features. (NExT-GQA https://arxiv.org/html/2309.01327v2 · MUPA ~30% Acc@GQA
https://arxiv.org/abs/2506.09445)

**Minimal viable contribution:** a parameter-light, weakly-supervised grounding head (e.g. a
differentiable Gaussian temporal mask over frame-similarity / attention) bolted onto a frozen
video model; show grounded accuracy rises while QA accuracy holds. Even +3–5 Acc@GQA points
is a credible ICMR result. Your temporal-consolidation instincts plug in here as the
*mechanism* that makes grounding cheaper/sharper.

**Two backup directions:**
- **B — Temporal-order hallucination** diagnostic + training-free decoding-time fix (newer,
  less crowded). NOAH https://arxiv.org/pdf/2511.06475, Dr.V https://arxiv.org/pdf/2509.11866.
- **C — Query-conditioned, budget-aware frame selection** with an honest cost–accuracy curve.
  Crowded; only with a sharp causal/event-boundary angle. FOCUS https://arxiv.org/html/2510.27280v1.

---

## 5. Practical setup (one GPU / pre-extracted features)

- **Use NExT-QA / NExT-GQA.** Pre-extracted features are released:
  - NExT-QA appearance+motion (`vid_feat.zip`): https://github.com/doc-doc/NExT-QA
  - NExT-GQA CLIP-L frame features + 10.5K grounding labels: https://github.com/doc-doc/NExT-GQA
  - Region/RoI + BERT features (VGT): https://github.com/sail-sg/VGT
- **MC, so evaluation = plain accuracy** (no open-ended judging headaches).
- **Reproducible baselines (train on features, fit one GPU):** HGA, HQGA
  (https://github.com/doc-doc/hqga ~51.8), VGT (https://github.com/sail-sg/VGT ~55.0).
  Cite SeViLA / Qwen2-VL-7B as zero-shot reference points.
- **Compute:** feature-based graph/transformer head ≈ 5–15 min/epoch, ~2–6 GPU-hours total on
  a 3090/4090/A5000; VGT ~10–20 GPU-hours. Feasible on Colab T4 for HGA/HQGA-scale models.

Caveats: 7B-LLM NExT-QA numbers vary by eval protocol; ActivityNet-QA features not released
(needs raw video); some 2026 arXiv IDs surfaced in search — confirm before citing.
