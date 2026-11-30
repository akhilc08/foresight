set -x
source ~/.local/bin/env
cd ~/negot
uv venv -p 3.12 .venv && . .venv/bin/activate && uv pip install torch --index-url https://download.pytorch.org/whl/cu124 && uv pip install laya==0.3.20 numpy datasets && deactivate
uv venv -p 3.12 .vllm && . .vllm/bin/activate && uv pip install vllm && deactivate
echo SETUP_DONE
