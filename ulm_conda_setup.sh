#!/usr/bin/env bash
# Creates a conda environment for Sensente/uLM-28M (the 28.8M micro language model) and downloads the model.
#
#   bash ulm_conda_setup.sh                 # environment "ulm", model into ./uLM-28M
#   ULM_ENV=ulm2 bash ulm_conda_setup.sh    # another environment name
#
# Uses your Miniforge (~/miniforge3). No admin rights, no Hugging Face token (the model is public, MIT).
# Re-running is safe: finished parts are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ULM_ENV:-ulm}"
CONDA="${CONDA_EXE:-$HOME/miniforge3/bin/conda}"
REPO_ID="Sensente/uLM-28M"
# Pinned model version: loading needs trust_remote_code, which runs the Python files in the model repo,
# so the model card recommends fixing the revision. ULM_REV=main uses the newest version instead.
REV="${ULM_REV:-7b2b00cb2324b45599cb1571b26b43e032b24a31}"
MODEL_DIR="$HERE/uLM-28M"
say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

[ -x "$CONDA" ] || die "conda not found at $CONDA (set CONDA_EXE to your conda)"

say "Conda environment '$ENV_NAME'"
if ! "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  "$CONDA" create -y -q -n "$ENV_NAME" -c conda-forge python=3.12 pip
fi
PREFIX="$("$CONDA" env list | awk -v n="$ENV_NAME" '$1 == n {print $NF}')"
PY="$PREFIX/bin/python"
[ -x "$PY" ] || die "environment '$ENV_NAME' has no python at $PY"
echo "   $PREFIX ($("$PY" --version))"
export PYTHONNOUSERSITE=1                      # ignore packages in ~/.local, so only this env is used

say "PyTorch"
if ! "$PY" -c "import torch" 2>/dev/null; then
  if [ "$(uname -s)" = Linux ] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "   CUDA 13.0 build for $(uname -m) (DGX Spark GB10)"
    "$PY" -m pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130 \
      || die "PyTorch download failed; try:  $PY -m pip install torch --index-url https://download.pytorch.org/whl/cu130"
  else
    "$PY" -m pip install -q torch==2.9.1
  fi
fi

say "Hugging Face packages (transformers 4.x, as the model card requires)"
"$PY" -m pip install -q "transformers==4.57.1" "tokenizers==0.22.2" "safetensors==0.8.0" \
  "huggingface_hub==0.36.2" "sentencepiece==0.2.1"
"$PY" - <<'EOF'
import torch, transformers
print(f"   torch {torch.__version__} | transformers {transformers.__version__}")
if torch.cuda.is_available():
    x = torch.randn(256, 256, device="cuda"); (x @ x).sum().item()
    print(f"   GPU: {torch.cuda.get_device_name(0)} -- matmul ok")
else:
    print("   no CUDA GPU visible -- the model will run on the CPU (still fast: it is tiny)")
EOF

say "Model $REPO_ID @ ${REV:0:12}"
"$PY" - "$REPO_ID" "$REV" "$MODEL_DIR" <<'EOF' || die "download failed: check the network (huggingface.co); if it says the revision is not found, run:  ULM_REV=main bash ulm_conda_setup.sh"
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1:]
path = snapshot_download(repo_id=repo, revision=rev, local_dir=out)
print(f"   saved in {path}")
EOF
echo "   Python code in the model folder (runs when the model loads):"
ls -l "$MODEL_DIR"/*.py | awk '{print "     " $NF " (" $5 " bytes)"}'

say "Check against the model card"
"$PY" "$HERE/ulm_run.py" check || die "check did not match the model card (see above)"

cat <<EOF

Done. Use it:
   conda activate $ENV_NAME                     # enter the environment
   python ulm_run.py ask "How do vaccines work?"
   python ulm_run.py chat
EOF
