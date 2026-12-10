# Peptide Classification with Protein Language Models and Overlap-Graph Stacking

Binary classification of **17-residue peptides**, scored by ROC-AUC. The solution combines pretrained **protein language models** (ESM-2, Ankh, ProtT5), fine-tuned ESM-2, **segment models over reconstructed proteins**, and a bagged **gradient-boosted stacker**.

> Course project: Machine Learning (MLBA) Kaggle competition 2026, Group 14. Earlier exploratory work on the same task is in [peptide-classification-baselines](https://github.com/Niischay7/peptide-classification-baselines).

| | ROC-AUC |
|---|---|
| Strict 5-fold cross-validation | **0.8462** |
| Public leaderboard | **0.855** |

## Key insight: the peptides overlap

The peptides are **17-residue windows cut from longer proteins**, so many of them overlap. Two peptides sharing at least 9 residues at a consistent offset almost always come from the same protein, and neighbouring windows usually share a label: 98 % agreement at offset 1, falling to chance beyond about 8 residues.

The test row order is shuffled and is **not** used. Overlaps are found by sequence matching with a 9-mer index and chained into protein **segments**. Cross-validation holds out whole segments, so near-duplicate windows cannot inflate the score.

## Pipeline

1. **Embeddings** (`emb3.py`, `emb4.py`, `emb5.py`). ESM-2 (35M / 150M / 650M), Ankh-base and the ProtT5-XL encoder: pooled early-layer features and per-residue hidden states.
2. **Per-peptide models.** Logistic regression on one-hot plus embeddings (CV AUC ≈ 0.74), a conv/MLP head over frozen per-position features (≈ 0.74), and fine-tuned ESM-2 (35M × 2 seeds, 150M; ≈ 0.755).
3. **Segment models** (`seqgraph.py`, `seg_emb.py`, `seg_train.py`). ESM-2 runs once over each reconstructed segment; a dilated-conv network scores every residue, and a window's logit is a learned weighted sum over its 17 residues (single model ≈ 0.79, 4-model mean 0.807).
4. **Stacker** (`segstack.py`, `pipe_bag.py`). Bagged gradient-boosted trees over base predictions smoothed along the overlap graph: kernel means by residue offset, left/right means, segment min/max, size and position (CV AUC 0.8449).
5. **Smoother.** A second segment network that also receives all base predictions as per-residue inputs (0.8175 alone; adds diversity).
6. **Blend** (`blend.py`). Rank average of 0.8 × stacker + 0.2 × smoother.

## Repository layout

```
group14/              final submission: one documented script (peptide_classifier.py), a sub-command per stage
submission_code_v5/   the same pipeline as separate scripts plus run_all.sh
submission_code/      an earlier sequence-only method (no overlap features, CV AUC 0.767)
data/                 train.csv (sequence,label) and test.csv (id,sequence)
*.py                  development versions of each stage
*.log                 training logs
```

The two earlier submission folders are kept because they are the order-free baselines the final method is measured against.

## Running it

```bash
cd group14 && pip install -r requirements.txt
python peptide_classifier.py reproduce --preds-dir preds --output submission.csv   # seconds, CPU
python peptide_classifier.py run-all --data-dir data --workdir work                # full pipeline, GPU recommended
```

Cached embeddings and prediction matrices (`*.npy`, `*.npz`) are too large for GitHub and are rebuilt by the embedding stages.

**Tech:** PyTorch · Hugging Face Transformers (ESM-2, Ankh, ProtT5) · scikit-learn · LightGBM · NumPy
