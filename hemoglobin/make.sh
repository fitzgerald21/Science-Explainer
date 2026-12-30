#!/bin/bash
# Rebuilds the film from nothing:  ./make.sh   (needs g++, ffmpeg, python3; ~90 min on 4 CPU cores, no GPU)
set -e; cd "$(dirname "$0")"
export PDB_DIR=${PDB_DIR:-$PWD/pdb} VO_DIR=${VO_DIR:-$PWD/vo} M=${M:-$PWD/models} FR=${FR:-$PWD/frames} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$PDB_DIR" "$VO_DIR" "$M" "$FR"
pip -q install numpy scipy scikit-image gemmi skia-python soundfile pillow kokoro-onnx "spacy>=3.8.7" num2words addict regex faster-whisper
pip -q install --no-deps misaki https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
for i in 2DN2 2DN1 1KX5 3VD6 5FLM 6QDV 5A9Q 5AJ0 4V5D 1EER 1SUV 5M87 6HCY 1OKC 6HRH 1E51 5M7F 1JR2 1URO 2AEX 3NKS 2QD1 1Y01 2A19; do [ -f "$PDB_DIR/$i.cif.gz" ] || curl -sfL -o "$PDB_DIR/$i.cif.gz" https://files.rcsb.org/download/$i.cif.gz; done
[ -f "$PDB_DIR/COA.sdf" ] || curl -sfL -o "$PDB_DIR/COA.sdf" https://files.rcsb.org/ligands/download/COA_ideal.sdf
for f in kokoro-v1.0.onnx voices-v1.0.bin; do [ -f "$M/$f" ] || curl -sfL -o "$M/$f" https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f; done
sh build.sh
[ -f "$VO_DIR/v1.wav" ] || python3 tts.py "$M" "$VO_DIR" 0 1
[ -f words.json ] || python3 align.py "$VO_DIR" words.json
for c in A B; do [ -f "$PDB_DIR/fold_$c.npy" ] || python3 fold.py $c & done; wait
python3 audio.py "$FR/mix.wav"; python3 captions.py "$FR/captions.srt"
J=${J:-$(nproc)}; for ((p=0;p<J;p++)); do python3 -W ignore render.py range $p "$(python3 -c 'from timeline import *;print(int(END*FPS))')" $J "$FR" & done; wait
./encode.sh "$FR" "$FR/mix.wav" "$FR/captions.srt" hemoglobin.mp4 "${CRF:-19}"
