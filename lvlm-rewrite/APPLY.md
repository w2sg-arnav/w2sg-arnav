# How to apply these changes to vedlad10/lvlm

I cannot push to `vedlad10/lvlm` from this session (it's outside this session's repo scope).
These files are the changes to make. Apply them in one of two ways.

## Files in this folder
- `README.md`            → replaces the current README (removes the fabricated >90% numbers,
                           refocuses the project on the NExT-GQA grounding gap).
- `experiments/nextgqa_baseline.py` → a runnable baseline that gives your first honest number.
- `requirements.txt`     → minimal deps for the baseline.

## Option A — apply locally and push (recommended)
```bash
git clone https://github.com/vedlad10/lvlm.git
cd lvlm
git checkout -b grounded-vqa-baseline

# copy the files in (adjust the source path to where you saved this folder)
cp /path/to/lvlm-rewrite/README.md ./README.md
mkdir -p experiments && cp /path/to/lvlm-rewrite/experiments/nextgqa_baseline.py experiments/
cp /path/to/lvlm-rewrite/requirements.txt ./requirements.txt

git add -A
git commit -m "Refocus on NExT-GQA grounding; remove unverified claims; add runnable baseline"
git push -u origin grounded-vqa-baseline
```

## Option B — let me commit directly
Start a Claude Code session **inside the `vedlad10/lvlm` repo** (or add that repo to this
session's scope). Then I can write these files and push to a branch for you.

## Before you trust the baseline number
1. `pip install -r requirements.txt`
2. Download NExT-GQA features + annotations: https://github.com/doc-doc/NExT-GQA
3. Open `experiments/nextgqa_baseline.py` and check the two `# ADAPT:` spots:
   - `FeatureStore.load` — match the real on-disk feature format (.npy per video vs packed .h5).
   - `NextGQADataset._read_annotations` — match the real CSV column names + grounding file.
4. Run it. The printed "FINAL ... accuracy" is your first honest baseline.

The script is structurally complete and compiles, but it has NOT been executed against the
real dataset here — verify the two adapter points before reporting any number.
