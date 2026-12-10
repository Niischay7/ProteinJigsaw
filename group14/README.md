# MLBA Kaggle Competition 2026 — Peptide Classification (Group 14)

Binary classification of 17-residue peptides, evaluated with ROC-AUC.

| | AUC |
|---|---|
| Cross-validation (strict, see below) | **0.8462** |
| Public leaderboard | **0.855** |

Everything lives in one documented script, [`peptide_classifier.py`](peptide_classifier.py),
with one command-line sub-command per pipeline stage.

## Quick start

```bash
pip install -r requirements.txt

# 1) Fast path (seconds, CPU only): rebuild the submission from the shipped predictions
python peptide_classifier.py reproduce --preds-dir preds --output submission.csv

# 1b) Same, but also refit the stacker from the shipped base predictions (~5 min, CPU)
python peptide_classifier.py reproduce --preds-dir preds --output submission.csv --refit-stacker

# 2) Full pipeline from the raw CSVs (many hours; Apple-silicon / CUDA GPU recommended)
python peptide_classifier.py run-all --data-dir data --workdir work --output submission.csv
```

`data/` holds `train.csv` (`sequence,label`) and `test.csv` (`id,sequence`).
`preds/` holds the out-of-fold and test predictions of every model, produced by
the full pipeline, so the final stages can be re-run without retraining.

## Method

**Data insight.** Peptides are 17-residue windows cut from longer proteins, so many
overlap. Two peptides that share >= 9 residues at a consistent offset almost
always come from the same protein, and neighbouring windows usually share a label
(98 % at offset 1, falling to chance level beyond ~8 residues). The test file's row
order is *not* used (it was shuffled by the organisers); overlaps are found purely
by sequence matching with a 9-mer index and chained into protein **segments**.

**Pipeline** (each box is a sub-command):

1. `embed` — pretrained protein language models (ESM-2 35M/150M/650M, Ankh-base,
   ProtT5-XL encoder): pooled early-layer features and per-residue states.
2. Per-peptide base models, each scoring a peptide from its own sequence:
   * `train-lr` — logistic regression on one-hot + early-layer pooled embeddings (CV AUC ~0.74)
   * `train-head` — conv/MLP head over frozen per-position features (~0.74)
   * `finetune` — end-to-end fine-tuned ESM-2 (35M x 2 seeds, 150M; ~0.755)
3. Segment models (use the overlap graph):
   * `segment-embed` — run ESM-2 once over each reconstructed segment
   * `train-segment-net` — dilated-conv network scores every residue; a window's logit is a
     learned weighted sum over its 17 residues (single model ~0.79, 4-model mean 0.807)
4. `stack` — bagged (5 configs) gradient-boosted trees over the base predictions smoothed
   along the overlap graph (kernel means by residue offset, left/right means, segment
   min/max/size/position). CV AUC 0.8449.
5. `train-smoother` — a second segment network that also receives all base predictions
   as per-residue inputs (CV AUC 0.8175 alone; adds diversity).
6. `blend` — rank average, 0.8 x stacker + 0.2 x smoother -> `submission.csv` (CV AUC 0.8462).

## Validation protocol

The 25,528 training rows are split into five contiguous chunks; each fold holds out
one whole chunk (`GroupKFold` over chunks), and for segment models whole segments are
held out together, so no window is scored by a model trained on an overlapping window.
CV tracked the leaderboard closely throughout (CV 0.8407 -> LB 0.85, CV 0.8462 -> LB 0.855).

What did *not* help (all within +-0.001 of the final CV): larger language models,
more base-model diversity beyond ~5 families, ProtT5/Ankh features alone, weaker
overlap links (< 9 shared residues), a second stacking stage, and fine-tuning ESM-2 on
whole segments. Isolated windows (no overlapping partner, ~45 % of rows) stay near
0.73 AUC for every model tried, which limits the overall score.

## Command-line reference

```
python peptide_classifier.py [--data-dir DIR] [--workdir DIR] [--device auto|mps|cuda|cpu]
                             [--debug-folds N] [-v]  <command> [options]

embed              --model {esm35,esm150,esm650,ankh,prott5} [--limit N]
train-lr           --model KEY[,KEY...]
train-head         --features KEY[,KEY...] [--epochs 10] [--seed 0]
finetune           --model {esm35,esm150,esm650} [--epochs 2] [--lr LR] [--seed 0]
segment-embed      --model {esm35,esm150,esm650}
train-segment-net  --features KEY [--epochs 12] [--seed 0]
stack
train-smoother     [--features esm35] [--epochs 12] [--seed 0]
blend              [--output submission.csv] [--smoother-weight 0.2]
reproduce          [--preds-dir preds] [--output submission.csv] [--refit-stacker]
run-all            [--output submission.csv]
```

`--debug-folds N` trains only the first N CV folds and skips the test fit (smoke tests).
Stages communicate through files in `--workdir`; `python peptide_classifier.py <command> -h`
documents every option.

## Reproducibility notes

* Runtime for `run-all` is roughly 8-12 hours on an Apple-silicon laptop (the 150M
  fine-tune alone is ~75 min, ProtT5 extraction ~30 min). The shipped `preds/` were produced by
  these exact stages; re-running on a different device or library version will
  reproduce the CV scores to about +-0.005 per model but not bit-for-bit.
* Models are downloaded from Hugging Face on first use (ESM-2, Ankh-base, ProtT5-XL encoder).
* Library versions used are pinned in `requirements.txt`.
