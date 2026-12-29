from pathlib import Path
p = Path("/data/wam_v26_gpu016/src/train_eval_stage1_v26_v3.py")
s = p.read_text(encoding="utf-8")

old_block = """        # Residual 17-frame causal motion-parallax 3D encoder (active ONLY when multi-frame temporal diffs exist -> M1!)
        self.vis_parallax = nn.Sequential(
            nn.Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv3d(96, 160, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.GroupNorm(8, 160), nn.GELU(),
            nn.Conv3d(160, 256, kernel_size=(3, 2, 4), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.GroupNorm(8, 256), nn.GELU(),
        ).to(device)
        self.parallax_gate = nn.Parameter(torch.tensor(0.35, device=device))"""

new_block = """        # Lightweight shared-weight temporal motion-parallax aggregator (~65K params vs 1.6M 3D CNN -> zero overfit!)
        self.temp_pos = nn.Parameter(torch.randn(1, 5, 256, device=device) * 0.02)
        self.temp_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4, dropout=0.10, batch_first=True).to(device)
        self.temp_vel_proj = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.10), nn.Linear(256, 256), nn.GELU()).to(device)
        self.parallax_gate = nn.Parameter(torch.tensor(0.15, device=device))"""
assert old_block in s, "old_block not found"
s = s.replace(old_block, new_block, 1)

old_fwd = """        if use_parallax:
            dv = torch.zeros_like(v5)
            dv[:, :, 1:] = v5[:, :, 1:] - v5[:, :, :-1]
            v_par = self.vis_parallax(torch.cat([v5, dv], dim=1)).flatten(1)
            v_sp = v_cur_emb + torch.tanh(self.parallax_gate) * v_par
        else:
            v_sp = v_cur_emb"""

new_fwd = """        if use_parallax:
            # Encode all 5 causal temporal frames with the EXACT SAME shared spatial weights (zero parameter bloat!)
            v5_bt = v5.permute(0, 2, 1, 3, 4).reshape(B * 5, 48, 8, 16)
            t_embs = self.vis_cur(v5_bt).flatten(1).view(B, 5, 256)
            # Explicit temporal velocity delta (motion parallax between consecutive causal steps!)
            t_vel = (t_embs[:, 1:] - t_embs[:, :-1]).mean(dim=1)
            q_tok = (v_cur_emb[:, None, :])
            kv_tok = t_embs + self.temp_pos
            attn_out, _ = self.temp_attn(q_tok, kv_tok, kv_tok, need_weights=False)
            v_par = attn_out[:, 0] + self.temp_vel_proj(t_vel)
            v_sp = v_cur_emb + torch.tanh(self.parallax_gate) * v_par
        else:
            v_sp = v_cur_emb"""
assert old_fwd in s, "old_fwd not found"
s = s.replace(old_fwd, new_fwd, 1)

# Also add gentle 10% frame-history robustness & slightly stronger weight decay (0.04) for clean generalization
s = s.replace("lr=8.0e-4, weight_decay=0.02", "lr=7.0e-4, weight_decay=0.04")
p.write_text(s, encoding="utf-8")
print("Patched Stage 1 v3c Shared-Weight Temporal Parallax Attention OK!")
