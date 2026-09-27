#!/bin/zsh
# Wait for the fluency sweep, then run every steering arm. Resumable: rerun this
# script after any interruption and finished arm-seeds are skipped.
cd /Users/summerli/cs329h
while pgrep -f "scripts.fluency_sweep|run_fluency.sh" >/dev/null; do sleep 30; done
echo "fluency done $(date)"
grep -E "===|levels:" results/steering/fluency.log
.venv/bin/python -u -m scripts.run_arms 2>&1 | grep --line-buffered -vE "Warning|warn|Loading weights"
echo "overnight done $(date)"
