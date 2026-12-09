#!/bin/bash
# TEMPORARY red-team job entrypoint (restored from git when the audit ends).
bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../redteam/common/job.sh"
