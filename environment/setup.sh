#!/bin/bash
# Verify/setup Python packages in the container.
# Packages are pre-installed at /home/user/pkgs (done on login node).
# This script verifies they're accessible and adds HF packages if missing.

set -e

PKGS_DIR="/home/user/pkgs"
mkdir -p "$PKGS_DIR"

echo "Python: $(python3 --version)"
echo "Checking packages in $PKGS_DIR..."

# Quick verify that key packages are available
python3 -c "import torch; print('  torch:', torch.__version__)" 2>/dev/null && echo "  torch: OK" || echo "  torch: MISSING"
python3 -c "import transformers; print('  transformers:', transformers.__version__)" 2>/dev/null && echo "  transformers: OK" || echo "  transformers: MISSING"
python3 -c "import faker; print('  faker: OK')" 2>/dev/null && echo "  faker: OK" || echo "  faker: MISSING"

# Check if we need to install anything
if python3 -c "import torch, transformers, faker, requests" 2>/dev/null; then
    echo "All packages verified from $PKGS_DIR"
else
    echo "Some packages missing, installing via pip..."
    pip install --target "$PKGS_DIR" --no-input \
        torch transformers accelerate faker requests tqdm 2>&1 | tail -5
    echo "Packages installed"
fi

# Final verification
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo "Setup complete."
