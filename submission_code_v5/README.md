# MLBA Kaggle 2026 - peptide classification (public LB 0.855, CV AUC 0.8462)

No use of row order. Each test peptide is scored by (a) per-peptide models and (b) its overlap relations to other peptides found by sequence matching.

**Pipeline**
1. Pretrained protein LMs: ESM-2 (35M/150M/650M), Ankh-base, ProtT5-XL (encoder). Features: pooled early-layer embeddings, per-position hidden states.
2. Per-peptide base models: logistic regressions, position-aware heads, fine-tuned ESM-2 (35M x2 seeds, 150M).
3. Segment models: peptides sharing >=9 residues (shift<=8) are linked into protein segments; ESM-2 runs once over each reconstructed segment and a dilated-conv network scores every residue; a window's score is a learned weighted sum over its 17 residues.
4. Stacker: bagged (5 configs) gradient-boosted trees over base predictions smoothed along the overlap graph (kernel smoothing by residue offset, left/right means, local min/max, segment size/position).
5. Final: 0.8 x stacker + 0.2 x learned smoother (a conv net that takes all base predictions as per-residue inputs), rank-averaged.

**Validation:** strict 5-fold CV over contiguous chunks of train.csv; segments are held out whole. CV AUC 0.8462 -> public LB 0.855.

`./run_all.sh fast|stack|full`  (see header of run_all.sh). Files: submission.csv (final), preds/ (saved OOF/test predictions + base matrix), data/.
