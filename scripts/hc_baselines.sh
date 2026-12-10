#!/bin/bash
# Hand-built features for the EventGPT-D baselines on the rows eventgpt.homecredit.rlcr draws for seeds 0 to 2.
# Needs only the token streams (no GPU), so it can run beside training at low priority. Fit afterwards with
# scripts/hc_baseline_fit.py once rlcr has written each seed's rows.npz.
#   MBD_OUT=data/home-credit/tokens scripts/hc_baselines.sh
set -u
OUT=data/runs/hc-baselines
mkdir -p $OUT
for s in 0 1 2; do
  [ -f $OUT/s$s/truth.npz ] && continue
  if nice -n 19 uv run python scripts/hc_baseline_features.py --seed $s --out $OUT/s$s > $OUT/features-s$s.log 2>&1; then
    echo "$(date -u +%FT%TZ) features s$s done"
  else
    echo "$(date -u +%FT%TZ) features s$s failed, see $OUT/features-s$s.log"
  fi
done
