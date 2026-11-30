#!/usr/bin/env bash
# Copy the ForeSight Pokémon stack to a fresh DLAMI box and install it.
# usage: scripts/aws_provision.sh SSH_HOST [gpu|cpu]
# Excludes are anchored to the top of local_forecaster so pokemon-showdown/data and pokechamp/poke_env/data survive.
set -euo pipefail
H=$1; KIND=${2:-gpu}
cd "$(dirname "$0")/.."
ssh "$H" 'mkdir -p ~/lf/local_forecaster ~/lf/pokemon_search'
rsync -az --exclude '/.venv' --exclude '/data' --exclude '/data_*' --exclude '/logs' --exclude '/ckpt' \
  --exclude node_modules --exclude __pycache__ --exclude 'pokemon-showdown/dist' ./ "$H":~/lf/local_forecaster/
ssh "$H" 'mkdir -p ~/lf/local_forecaster/ckpt ~/lf/local_forecaster/data ~/lf/local_forecaster/logs'
rsync -az ckpt/value_gbm_v1.pkl "$H":~/lf/local_forecaster/ckpt/
if [ "$KIND" = gpu ]; then rsync -az ckpt/laya_opp_hist_gen8randombattle.pt "$H":~/lf/local_forecaster/ckpt/; fi
uv pip freeze --python .venv/bin/python 2>/dev/null | grep -vE '^(mlx|torch==)' > /tmp/fs_req_main.txt
uv pip freeze --python ../pokemon_search/.venv-pc/bin/python 2>/dev/null > /tmp/fs_req_pc.txt
scp -q /tmp/fs_req_main.txt /tmp/fs_req_pc.txt "$H":~/
ssh "$H" "KIND=$KIND bash -s" <<'EOF' > /dev/null
cat > ~/setup.sh <<'EOS'
set -x
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
curl -fsSL https://deb.nodesource.com/setup_24.x | sudo -E bash - && sudo apt-get install -y nodejs
curl https://sh.rustup.rs -sSf | sh -s -- -y
. $HOME/.cargo/env
cd ~/lf/local_forecaster
uv venv -p 3.11 .venv
if [ "$KIND" = gpu ]; then uv pip install --python .venv/bin/python torch==2.14.0;
else uv pip install --python .venv/bin/python torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu; fi
uv pip install --python .venv/bin/python -r ~/fs_req_main.txt maturin
uv pip install --python .venv/bin/python poke-engine --config-settings="build-args=--features poke-engine/gen8 --no-default-features"
(cd pokemon-showdown && npm install && node build)
(cd ~/lf/pokemon_search && uv venv -p 3.11 .venv-pc && uv pip install --python .venv-pc/bin/python -r ~/fs_req_pc.txt)
for p in 8001 8002 8003 8004; do nohup node pokemon-showdown/pokemon-showdown start $p --no-security > logs/ps_$p.log 2>&1 & done
echo SETUP_DONE
EOS
nohup env KIND=$KIND bash ~/setup.sh > ~/setup.log 2>&1 &
EOF
echo "provisioning $H ($KIND) started; watch ~/setup.log for SETUP_DONE"
