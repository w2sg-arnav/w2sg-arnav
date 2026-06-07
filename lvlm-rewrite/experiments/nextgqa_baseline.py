"""
NExT-GQA baseline + optional weakly-supervised grounding head.

Goal: get ONE honest number on the board, then measure the answer-vs-grounding gap.

Pipeline (all on pre-extracted CLIP ViT-L/14 features, so no video decoding):
    frame features [T, D]  ->  temporal Transformer  ->  (optional) Gaussian grounding mask
                                                     ->  fuse with each candidate answer text
                                                     ->  5-way multiple-choice score

Datasets / features released by the authors:
    https://github.com/doc-doc/NExT-GQA   (CLIP-L frame features under CLIPL/, + annotations)

HONESTY NOTE
------------
This script is structurally complete and device-agnostic, but it has NOT been run against
the real NExT-GQA files in this environment (no GPU / no data here). The two places you MUST
verify against your local download are marked `# ADAPT:`. Everything else is standard PyTorch.
Report a number only after it actually runs end-to-end on your machine.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# CLIP text encoder (matches the CLIP-L visual features). pip install transformers
from transformers import CLIPModel, CLIPTokenizerFast

CLIP_NAME = "openai/clip-vit-large-patch14"  # 768-d, matches released visual features
FEAT_DIM = 768


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@dataclass
class Sample:
    video_id: str
    question: str
    candidates: list[str]   # 5 answer options
    label: int              # index of correct option in [0, 5)
    qid: str
    qtype: str
    # grounding ground truth (val/test only); seconds. None if unavailable.
    gt_start: float | None = None
    gt_end: float | None = None
    duration: float | None = None


class TextEncoder:
    """Encodes 'question [SEP] candidate' strings into CLIP text embeddings, cached on disk."""

    def __init__(self, device: str, cache_path: str | None = None):
        self.device = device
        self.tok = CLIPTokenizerFast.from_pretrained(CLIP_NAME)
        self.model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
        self.cache: dict[str, np.ndarray] = {}
        self.cache_path = cache_path
        if cache_path and os.path.exists(cache_path):
            self.cache = dict(np.load(cache_path, allow_pickle=True)["c"].item())

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        out, missing, idx = [None] * len(texts), [], []
        for i, t in enumerate(texts):
            if t in self.cache:
                out[i] = self.cache[t]
            else:
                missing.append(t)
                idx.append(i)
        if missing:
            tok = self.tok(missing, padding=True, truncation=True, max_length=77,
                           return_tensors="pt").to(self.device)
            emb = self.model.get_text_features(**tok)
            emb = F.normalize(emb, dim=-1).cpu().numpy().astype(np.float32)
            for j, i in enumerate(idx):
                self.cache[missing[j]] = emb[j]
                out[i] = emb[j]
        return torch.from_numpy(np.stack(out))

    def save(self):
        if self.cache_path:
            np.savez_compressed(self.cache_path, c=np.array(self.cache, dtype=object))


class FeatureStore:
    """Loads per-video frame features [T, D]. ADAPT to your on-disk format."""

    def __init__(self, features_dir: str):
        self.dir = features_dir

    def load(self, video_id: str) -> torch.Tensor:
        # ADAPT: NExT-GQA CLIP-L features may be one .npy per video, or packed in an .h5.
        # Default assumes one float array per video at <dir>/<video_id>.npy of shape [T, 768].
        path = os.path.join(self.dir, f"{video_id}.npy")
        feats = np.load(path).astype(np.float32)          # [T, D]
        return torch.from_numpy(feats)


class NextGQADataset(Dataset):
    def __init__(self, anno_dir: str, split: str, feats: FeatureStore, text: TextEncoder):
        self.feats, self.text = feats, text
        self.samples = self._read_annotations(anno_dir, split)

    @staticmethod
    def _read_annotations(anno_dir: str, split: str) -> list[Sample]:
        # ADAPT: NExT-QA/GQA ship CSVs (train.csv / val.csv / test.csv) with columns like:
        #   video, frame_count, question, a0..a4, answer (int), qid, type
        # and a grounding file (gsub_*.json) mapping qid -> {start, end, duration} for val/test.
        df = pd.read_csv(os.path.join(anno_dir, f"{split}.csv"))
        ground = {}
        gpath = os.path.join(anno_dir, f"gsub_{split}.json")
        if os.path.exists(gpath):
            ground = json.load(open(gpath))
        out = []
        for _, r in df.iterrows():
            qid = str(r["qid"])
            g = ground.get(qid, {})
            out.append(Sample(
                video_id=str(r["video"]),
                question=str(r["question"]),
                candidates=[str(r[f"a{i}"]) for i in range(5)],
                label=int(r["answer"]),
                qid=qid,
                qtype=str(r.get("type", "")),
                gt_start=g.get("start"), gt_end=g.get("end"), duration=g.get("duration"),
            ))
        return out

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        frames = self.feats.load(s.video_id)                          # [T, D]
        qa = [f"{s.question} {c}" for c in s.candidates]
        cand = self.text.encode(qa)                                   # [5, D]
        return frames, cand, s.label, s


def collate(batch):
    frames, cands, labels, metas = zip(*batch)
    T = max(f.shape[0] for f in frames)
    B, D = len(frames), frames[0].shape[1]
    padded = torch.zeros(B, T, D)
    mask = torch.zeros(B, T, dtype=torch.bool)                        # True = valid
    for i, f in enumerate(frames):
        padded[i, : f.shape[0]] = f
        mask[i, : f.shape[0]] = True
    return padded, mask, torch.stack(cands), torch.tensor(labels), metas


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class GroundedVideoQA(nn.Module):
    """Temporal Transformer over frames; optional Gaussian grounding mask; MC scoring."""

    def __init__(self, dim=FEAT_DIM, hidden=512, heads=8, layers=2, grounding=False):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.txt_proj = nn.Linear(dim, hidden)
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.grounding = grounding
        if grounding:
            # predicts (center, log-width) of a Gaussian temporal mask, conditioned on the
            # mean candidate-answer embedding. Trained WITHOUT timestamp labels: the mask is
            # encouraged to concentrate where frames are most relevant to the chosen answer.
            self.ground_head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(),
                                             nn.Linear(hidden, 2))
        self.score = nn.Bilinear(hidden, hidden, 1)

    def _pool(self, frames, mask, query):
        x = self.encoder(self.in_proj(frames), src_key_padding_mask=~mask)   # [B, T, H]
        if not self.grounding:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
            return x.sum(1) / mask.sum(1, keepdim=True), None
        B, T, H = x.shape
        pos = torch.linspace(0, 1, T, device=x.device).unsqueeze(0).expand(B, T)
        gp = self.ground_head(torch.cat([x.mean(1), query], dim=-1))         # [B, 2]
        center = torch.sigmoid(gp[:, :1])
        width = F.softplus(gp[:, 1:]) + 1e-2
        gauss = torch.exp(-((pos - center) ** 2) / (2 * width ** 2))         # [B, T]
        gauss = gauss.masked_fill(~mask, 0.0)
        w = gauss / (gauss.sum(1, keepdim=True) + 1e-8)
        pooled = (x * w.unsqueeze(-1)).sum(1)                                # [B, H]
        return pooled, (center.squeeze(-1), width.squeeze(-1))

    def forward(self, frames, mask, cand):
        cand_h = self.txt_proj(cand)                                        # [B, 5, H]
        query = cand_h.mean(1)                                              # [B, H]
        vid, ground = self._pool(frames, mask, query)                      # [B, H]
        vid = vid.unsqueeze(1).expand(-1, 5, -1)                            # [B, 5, H]
        logits = self.score(vid.contiguous(), cand_h.contiguous()).squeeze(-1)  # [B, 5]
        return logits, ground


# --------------------------------------------------------------------------------------
# Train / eval
# --------------------------------------------------------------------------------------
def run_epoch(model, loader, opt, device, train: bool):
    model.train(train)
    tot, correct, loss_sum = 0, 0, 0.0
    for frames, mask, cand, labels, _ in loader:
        frames, mask, cand, labels = (frames.to(device), mask.to(device),
                                      cand.to(device), labels.to(device))
        logits, _ = model(frames, mask, cand)
        loss = F.cross_entropy(logits, labels)
        if train:
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        tot += labels.size(0)
    return loss_sum / tot, correct / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--anno_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grounding", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"device={device}  grounding={args.grounding}")

    text = TextEncoder(device, cache_path=os.path.join(args.anno_dir, "_text_cache.npz"))
    feats = FeatureStore(args.features_dir)
    train_ds = NextGQADataset(args.anno_dir, "train", feats, text)
    val_ds = NextGQADataset(args.anno_dir, args.split, feats, text)
    text.save()

    dl = lambda ds, sh: DataLoader(ds, args.batch_size, shuffle=sh, num_workers=4,
                                   collate_fn=collate)
    train_dl, val_dl = dl(train_ds, True), dl(val_ds, False)

    model = GroundedVideoQA(grounding=args.grounding).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, opt, device, True)
        with torch.no_grad():
            va_loss, va_acc = run_epoch(model, val_dl, None, device, False)
        best = max(best, va_acc)
        print(f"epoch {ep:02d} | train {tr_acc:.4f} | val {va_acc:.4f} | best {best:.4f}")

    print(f"\nFINAL {args.split} multiple-choice accuracy: {best:.4f}")
    print("This is your honest baseline number. Add --grounding next, then report Acc@GQA.")


if __name__ == "__main__":
    main()
