#!/bin/sh
# Reproduces submission.csv (public LB 0.855, CV AUC 0.8462).  Run from this folder.
#   ./run_all.sh fast    seconds: rebuild submission.csv from the saved stacker + smoother predictions in preds/
#   ./run_all.sh stack   ~5 min : refit the bagged stacker from preds/base_final4.npz, then the final blend
#   ./run_all.sh full    many hours: everything from raw data (embeddings, fine-tunes, heads, segment nets, stacker, blend)
# Needs a Mac with Apple GPU (MPS) for the embedding / training steps (edit dev="mps" otherwise); downloads ESM-2, Ankh, ProtT5 from Hugging Face.
set -e
PY=${PYTHON:-python3}   # set PYTHON=/path/to/venv/bin/python if needed
cd "$(dirname "$0")"
MODE=${1:-fast}
cp data/train.csv data/test.csv .
if [ "$MODE" = "fast" ]; then
  cp preds/oof_stack_final4.npy preds/test_stack_final4.npy preds/oof_ss_s35.npy preds/test_ss_s35.npy .
elif [ "$MODE" = "stack" ]; then
  cp preds/base_final4.npz .
  $PY pipe_bag.py x final4          # -> oof_stack_final4.npy / test_stack_final4.npy
  cp preds/oof_ss_s35.npy preds/test_ss_s35.npy .
else
  # 1) pretrained-model features
  $PY emb3.py facebook/esm2_t12_35M_UR50D m35;  $PY emb3.py facebook/esm2_t30_150M_UR50D m150;  $PY emb3.py facebook/esm2_t33_650M_UR50D m650
  $PY emb4.py facebook/esm2_t12_35M_UR50D m35;  $PY emb4.py facebook/esm2_t30_150M_UR50D m150
  $PY emb5.py ElnaggarLab/ankh-base ankh ankh 64;  $PY emb5.py Rostlab/prot_t5_xl_half_uniref50-enc prott5 prot 32
  # 2) per-peptide models (strict 5-fold contiguous-chunk CV + full fit)
  $PY lrset.py m35,m150,m650,ankh,prott5
  $PY head.py m35 h35 10; $PY head.py m150 h150 10; $PY head.py m35,m150 h35_150 10; $PY head.py ankh hankh 10; $PY head.py prott5 hprott5 10
  $PY ftcv.py facebook/esm2_t12_35M_UR50D f35 2 5e-5 0; $PY ftcv.py facebook/esm2_t12_35M_UR50D f35s1 2 5e-5 1; $PY ftcv.py facebook/esm2_t30_150M_UR50D f150 2 3e-5 0
  # 3) segment-level models (overlap-graph segments, whole-segment ESM-2 embeddings)
  $PY seg_emb.py facebook/esm2_t12_35M_UR50D s35; $PY seg_emb.py facebook/esm2_t30_150M_UR50D s150
  $PY seg_train.py s35 s35 12 0; $PY seg_train.py s35 s35b 12 1; $PY seg_train.py s150 s150 12 0; $PY seg_train.py s150 s150b 12 1
  # 4) stack: build base matrix, bagged boosted-tree stacker over overlap-graph features, learned smoother, final blend
  for f in oof test; do :; done
  $PY mkbase.py final4 "prott5=head_hprott5+lr_prott5_0.0005" "seg=seg_s35+seg_s35b+seg_s150+seg_s150b"
  $PY pipe_bag.py x final4
  $PY segstack.py s35 s35 12
fi
$PY final_blend.py
echo done
