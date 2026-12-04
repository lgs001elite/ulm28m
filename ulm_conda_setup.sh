#!/usr/bin/env bash
# One-time setup: conda environment "ulm" + packages + model weights, then a check against the model card.
#
#   bash ulm_conda_setup.sh                 # environment "ulm"
#   ULM_ENV=ulm2 bash ulm_conda_setup.sh    # another environment name
#   WITH_EVAL=1 bash ulm_conda_setup.sh     # also install lm-eval for eval/zero_shot.py
#
# Uses your Miniforge (~/miniforge3). No admin rights, no Hugging Face token (the model is public, MIT).
# Re-running is safe: finished parts are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ULM_ENV:-ulm}"
CONDA="${CONDA_EXE:-$HOME/miniforge3/bin/conda}"
REPO_ID="Sensente/uLM-28M"
# Pinned model version: loading the official folder needs trust_remote_code, which runs its Python files,
# so the model card recommends fixing the revision. ULM_REV=main uses the newest version instead.
REV="${ULM_REV:-7b2b00cb2324b45599cb1571b26b43e032b24a31}"
OFFICIAL="$HERE/models/uLM-28M"
LLAMA="$HERE/models/uLM-28M-llama"
say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
is_real() { [ -f "$1/model.safetensors" ] && [ "$(stat -c %s "$1/model.safetensors")" -gt 1000 ]; }   # not an LFS pointer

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

say "Packages (requirements.txt)"
"$PY" -m pip install -q -r "$HERE/requirements.txt"
[ "${WITH_EVAL:-0}" = 1 ] && "$PY" -m pip install -q "lm-eval==0.4.13"
"$PY" - <<'EOF'
import torch, transformers
print(f"   torch {torch.__version__} | transformers {transformers.__version__}")
if torch.cuda.is_available():
    x = torch.randn(256, 256, device="cuda"); (x @ x).sum().item()
    print(f"   GPU: {torch.cuda.get_device_name(0)} -- matmul ok")
else:
    print("   no CUDA GPU visible -- the model runs on the CPU (still fast: it is tiny)")
EOF

say "Model weights"
if is_real "$OFFICIAL"; then
  echo "   models/uLM-28M already has the weights"
else
  echo "   downloading $REPO_ID @ ${REV:0:12} into models/uLM-28M"
  "$PY" - "$REPO_ID" "$REV" "$OFFICIAL" <<'EOF' || die "download failed: check the network (huggingface.co); if the revision is not found, run:  ULM_REV=main bash ulm_conda_setup.sh"
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1:]
snapshot_download(repo_id=repo, revision=rev, local_dir=out)
EOF
fi
if ! is_real "$LLAMA"; then
  echo "   making the standard Llama copy in models/uLM-28M-llama"
  (cd "$HERE" && "$PY" optimize/convert_to_llama.py)
fi

say "Check against the model card"
(cd "$HERE" && "$PY" inference/ulm_run.py check --model-dir models/uLM-28M && "$PY" inference/ulm_run.py check) \
  || die "check did not match the model card (see above)"

cat <<EOF

Done. Next:
   conda activate $ENV_NAME                                  # enter the environment
   cd "$HERE"
   python inference/ulm_run.py ask "How do vaccines work?"   # try the model
   cat docs/GUIDE.zh.md                                       # the learning guide (training, optimization, deployment)
EOF
