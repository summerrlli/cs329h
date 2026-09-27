#!/bin/zsh
set -e
cd /Users/summerli/cs329h
for spec in "refusal 24" "sycophancy 20" "sycophancy 24"; do
  set -- ${=spec}
  echo "=== $1 L$2 ==="
  .venv/bin/python -u -m scripts.fluency_sweep --direction $1 --layer $2 2>&1 | grep -vE "Warning|warn|Loading"
done
