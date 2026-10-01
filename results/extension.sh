#!/bin/zsh
# Extension run (docs/EXTENSION_PREREG.md, frozen at 6e1eb0a). Each model takes the GPU
# lock in turn; resumable, so rerun this script after any interruption.
cd /Users/summerli/cs329h
for m in google/gemma-2-9b-it Qwen/Qwen2.5-3B-Instruct microsoft/Phi-3.5-mini-instruct meta-llama/Llama-3.2-3B-Instruct; do
  echo "== $m $(date)"
  gpu-run .venv/bin/python -u -m scripts.extension --model $m 2>&1 | grep --line-buffered -vE "Warning|warn|Loading weights|it/s\]"
done
echo "extension done $(date)"
