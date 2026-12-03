#!/bin/bash
cd "$(dirname "$0")"
for s in 0 1; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 flsim.py --configs cfg/rest.json --out results --shard $s --nshards 2 >> logs/rest_$s.log 2>&1 & done
wait
