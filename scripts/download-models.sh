#!/usr/bin/env bash
# Downloads the MobileCLIP-S2 ONNX weights + tokenizer that memvid-core expects.
# memvid-core does not auto-download yet, so we fetch them once into ~/.memvid/models.
set -euo pipefail

MODEL_DIR="${MEMVID_MODEL_DIR:-$HOME/.memvid/models}"
BASE="https://huggingface.co/Xenova/mobileclip_s2/resolve/main"

mkdir -p "$MODEL_DIR"
echo "Downloading MobileCLIP-S2 models into $MODEL_DIR …"

curl -fL "$BASE/onnx/vision_model_fp16.onnx" -o "$MODEL_DIR/mobileclip-s2_vision.onnx"
curl -fL "$BASE/onnx/text_model_fp16.onnx"   -o "$MODEL_DIR/mobileclip-s2_text.onnx"
curl -fL "$BASE/tokenizer.json"              -o "$MODEL_DIR/mobileclip-s2_tokenizer.json"

echo "Done. Files:"
ls -lh "$MODEL_DIR"
