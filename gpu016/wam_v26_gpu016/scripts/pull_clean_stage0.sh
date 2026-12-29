#!/bin/bash
set -euo pipefail
R=/data/wam_v26_gpu016
ST="$R/staging"
TOS=tos://truckops-backup/tmp_wam_v26_migrate_20261227
LOG="$R/logs/pull_clean_stage0.log"
log(){ echo "[$(date -u "+%F %T UTC")] $*" | tee -a "$LOG"; }

wait_and_pull() {
  local remote="$1"
  local local_p="$2"
  local tag="$3"
  if [ -f "$ST/${tag}.done" ]; then
    log "Already pulled $tag"
    return 0
  fi
  log "Waiting for $remote ..."
  while ! tosutil stat "$remote" >/dev/null 2>&1; do sleep 10; done
  mkdir -p "$(dirname "$local_p")"
  log "Pulling $remote -> $local_p ..."
  tosutil cp -f -p=32 -ps=8MB -threshold=8MB "$remote" "$local_p" >> "$LOG" 2>&1
  touch "$ST/${tag}.done"
  log "PULLED_OK $tag ($(du -sh "$local_p" | awk "{print \$1}"))"
}

# 1. clean_src_harvest.tar (~71 MB)
wait_and_pull "$TOS/clean_src_harvest.tar" "$ST/clean_src_harvest.tar" "clean_src"
mkdir -p "$R/assets/harvest_w14"
tar -xf "$ST/clean_src_harvest.tar" -C "$R/assets/harvest_w14"
# Copy key reusable modules directly into $R/src
cp -f "$R/assets/harvest_w14/swapwam_e21_openwam/src/openwam_lib21.py" "$R/src/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_e33_domain_adaptation/src/openwam_e33.py" "$R/src/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_v26_coarse_dem/src/action_space_v26_coarse.py" "$R/src/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_v26_coarse_dem/src/online_memory_v26.py" "$R/src/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_v26_coarse_dem/src/v26_env_bridge.py" "$R/src/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_v26_wam_paper/src/wam_models_v26.py" "$R/src/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_e21d_joint/out/features/proj3072_256_20261221.npz" "$R/assets/" 2>/dev/null || true
cp -f "$R/assets/harvest_w14/swapwam_e21d_joint/out/release/frontend_token_embed.pt" "$R/assets/" 2>/dev/null || true
log "Extracted clean_src_harvest.tar"

# 2. paper_min.tar (~818 MB: OpenWAM deps, compat, vta yaml)
wait_and_pull "$TOS/paper_min.tar" "$ST/paper_min.tar" "paper_min"
mkdir -p "$R/assets/work"
tar -xf "$ST/paper_min.tar" -C "$R/assets/work"
log "Extracted paper_min.tar -> $R/assets/work/paper"

# 3. Wan2.2 VAE (~2.63 GB, exact 2 files under vae/vae/)
if [ ! -f "$ST/vae.done" ]; then
  mkdir -p "$R/assets/work/paper/upstream/assets/front/vae"
  log "Pulling Wan2.2 VAE (config.json + diffusion_pytorch_model.safetensors)..."
  tosutil cp -f "$TOS/vae/vae/config.json" "$R/assets/work/paper/upstream/assets/front/vae/config.json" >> "$LOG" 2>&1
  tosutil cp -f -p=32 -ps=8MB -threshold=8MB "$TOS/vae/vae/diffusion_pytorch_model.safetensors" "$R/assets/work/paper/upstream/assets/front/vae/diffusion_pytorch_model.safetensors" >> "$LOG" 2>&1
  touch "$ST/vae.done"
  log "PULLED_OK vae ($(du -sh "$R/assets/work/paper/upstream/assets/front/vae" | awk "{print \$1}"))"
fi
touch "$ST/VAE_AND_CODE_READY"
log "=== VAE_AND_CODE_READY (Stage 0 QA + 8-GPU WanVAE encoding ready!) ==="

# 4. pipe_base_vta_e42_bf16.pt (15.34 GB bit-exact OpenWAM backbone)
wait_and_pull "$TOS/pipe_base_vta_e42_bf16.pt" "$R/assets/pipe_base_vta_e42_bf16.pt" "pipe_base"
touch "$ST/BACKBONE_READY"
log "=== BACKBONE_READY (Stage 1 4-GPU 256-step training ready!) ==="
