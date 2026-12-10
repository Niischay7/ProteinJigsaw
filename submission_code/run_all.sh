#!/bin/sh
# Reproduces submission.csv (method v2). Run from this folder. Needs a Mac with Apple GPU (MPS) or edit dev="mps" in head.py/ftcv.py/emb*.py.
# Total time on an Apple-silicon laptop: roughly 3 hours (the 150M fine-tune alone is ~75 min).
# Quick path (seconds): ./run_all.sh blend-only   -> rebuilds submission.csv from the saved predictions in preds/.
set -e
PY=${PYTHON:-python3}   # set PYTHON=/path/to/venv/bin/python if needed
cd "$(dirname "$0")"
if [ "$1" = "blend-only" ]; then
  cp data/train.csv data/test.csv .
  for f in preds/*.npy; do cp "$f" .; done
else
  cp data/train.csv data/test.csv .
  $PY emb3.py facebook/esm2_t12_35M_UR50D m35        # pooled per-layer embeddings
  $PY emb3.py facebook/esm2_t30_150M_UR50D m150
  $PY emb3.py facebook/esm2_t33_650M_UR50D m650
  $PY emb4.py facebook/esm2_t12_35M_UR50D m35        # per-position embeddings
  $PY emb4.py facebook/esm2_t30_150M_UR50D m150
  $PY lrset.py m35,m150,m650                          # logistic regressions
  $PY head.py m35 h35 10
  $PY head.py m150 h150 10
  $PY head.py m35,m150 h35_150 10
  $PY ftcv.py facebook/esm2_t12_35M_UR50D f35 2 5e-5 0     # fine-tunes (5-fold CV + full fit)
  $PY ftcv.py facebook/esm2_t12_35M_UR50D f35s1 2 5e-5 1
  $PY ftcv.py facebook/esm2_t30_150M_UR50D f150 2 3e-5 0
fi
$PY blend.py ft_f35,ft_f35s1,ft_f150,head_h35,head_h150,head_h35_150,lr_m35_0.0005,lr_m150_0.0005,lr_m650_0.0005 2,2,2,1,1,1,1,1,1
cp submission_method.csv submission.csv
echo "wrote submission.csv"
