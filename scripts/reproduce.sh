#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should:
#   1. Generate the WhatCounts benchmark questions
#   2. Run the benchmark on available models
#   3. Evaluate and save scores
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

set -e

cd /home/user

echo "WhatCounts Reproduction"
echo "======================"

# Step 1: Verify downloaded resources
echo ""
echo "[1/3] Checking resources..."
test -e data/downloads/Qwen2.5-1.5B-Instruct/config.json

# Step 2: Run the benchmark
echo ""
echo "[2/3] Running WhatCounts benchmark..."
bash scripts/method.sh

# Step 3: Evaluate
echo ""
echo "[3/3] Evaluating results..."
bash scripts/evaluate.sh

echo ""
echo "======================"
echo "Reproduction complete."
echo "Results: scoring/scores.json"
