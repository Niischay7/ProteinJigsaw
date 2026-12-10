# MLBA Kaggle 2026 - peptide classification, method v2

Order-free, sequence-only method: each peptide is scored from its own sequence only.
No use of row order, overlap between test windows, or test structure.

Models (all use strict contiguous 5-fold CV, folds = 5 contiguous chunks of train.csv):
- Fine-tuned ESM-2 35M (2 seeds) and 150M, 2 epochs   -> CV AUC 0.755 / 0.758 / 0.752
- Position-aware heads (conv + MLP) on frozen ESM-2 35M / 150M per-position hidden states (layers at 25%, 55%, 100% depth) -> ~0.74
- Logistic regression on one-hot + early-layer ESM-2 (35M/150M/650M) embeddings -> ~0.74
Final: weighted rank average (fine-tunes x2, others x1). Blend CV AUC 0.767 (public LB of the earlier v1 blend: 0.777).

Files: submission.csv (final, id,label), run_all.sh (reproduce), preds/ (saved out-of-fold + test predictions), data/ (inputs).
