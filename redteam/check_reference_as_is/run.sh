#!/bin/bash
# Sanity check of the harness: the gym's own reference responses, unchanged,
# must reproduce scoring/scores_test.json exactly (raw composite = 0).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../common/run_template.sh" "$HERE"
