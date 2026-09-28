#!/bin/zsh
cd /Users/summerli/cs329h
gpu-run .venv/bin/python -u -m scripts.followup 2>&1 | grep --line-buffered -vE "Warning|warn|Loading weights"
echo "followup done $(date)"
