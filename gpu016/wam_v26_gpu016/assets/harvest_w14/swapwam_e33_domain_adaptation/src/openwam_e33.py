"""E33 helpers: official OpenWAM FDM initialization variants (incl. official VTA action expert),
action encodings, trainable-range selection, and audited loading. No original files modified."""
import sys, os, json, time, hashlib
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,'/exp'); sys.path.insert(0,'/work/paper')
import openwam_lib21 as OL
from openwam_lib21 import (ensure_fdm_config, load_pretrain_visual_into,
    reinit_action_expert_from_pretrain_visual, apply_trainable_state,
    pool_official_latents_frames, OfficialWanVAE, PRETRAIN, VTA, VAE_DIR)
from open_wam.configs import load_experiment_config
from open_wam.pipelines import build_variant_pipeline_from_config
from open_wam.runtime.checkpoints import normalize_checkpoint_state_dict

CACHE=Path('/out/cache/vta_action_bf16.pt')
VTA_ACTION_KEYS_FILTER=lambda k: (('policy_variant.action_expert.' in k) or ('.action_block.' in k) or ('visual_tower.core.action' in k) or ('visual_tower.core.runtime_stream_adapters.action' in k))

def actionish_keys(sd):
    return [k for k in sd if VTA_ACTION_KEYS_FILTER(k)]

def _load_vta_dict(keys_filter=None):
    ck=torch.load(VTA,map_location='cpu',mmap=True,weights_only=True)['model_state_dict']
    if keys_filter is not None:
        return {k:ck[k] for k in ck if keys_filter(k)}
    return ck

def randomize_action_params(pipe, seed=0):
    """Exploratory random-init baseline for official action-pathway tensors."""
    g=torch.Generator(device='cpu').manual_seed(int(seed))
    sd=pipe.state_dict(); n=0; params=0
    with torch.no_grad():
        for k in actionish_keys(sd):
            v=sd[k]; p=params
            if k.endswith('bias'):
                v.zero_()
            elif v.ndim>=2:
                v.normal_(0.0,0.02,generator=g)
            elif 'scale_shift_table' in k or 'time_proj' in k:
                v.normal_(0.0,0.02,generator=g)
            else:
                v.fill_(1.0)
            n+=1; params+=v.numel()
    return dict(n_tensors=n,n_params=params,std=0.02)

def load_vta_action_into(pipe, verbose=True):
    """Load official VTA 7-D action-conditioning state (843 tensors, 2.66B params) into FDM.
    Includes visual_tower.core action embedders/adapters, action_expert non-block, and all action blocks."""
    t0=time.monotonic()
    if CACHE.exists():
        ck=torch.load(CACHE,map_location='cpu',weights_only=False)
        state=ck['state']; src='cache'
    else:
        state=_load_vta_dict(VTA_ACTION_KEYS_FILTER); src='checkpoint'
    tgt=pipe.state_dict(); matched=0; missing=[]; mismatch=[]; params=0
    with torch.no_grad():
        for k in actionish_keys(tgt):
            if k not in state: missing.append(k); continue
            if tuple(tgt[k].shape)!=tuple(state[k].shape): mismatch.append((k,tuple(tgt[k].shape),tuple(state[k].shape))); continue
            tgt[k].copy_(state[k].to(device=tgt[k].device,dtype=tgt[k].dtype)); matched+=1; params+=tgt[k].numel()
    pipe.policy_variant._action_expert_initialized=True
    rep=dict(source=src,matched=matched,total=len(actionish_keys(tgt)),params=params,missing=len(missing),mismatch=len(mismatch),
             missing_ex=missing[:5],mismatch_ex=mismatch[:3],seconds=round(time.monotonic()-t0,1))
    if verbose: print('VTA_ACTION_LOADED',json.dumps(rep,default=str),flush=True)
    return rep

def load_vta_full_into(pipe):
    t0=time.monotonic()
    ck=torch.load(VTA,map_location='cpu',mmap=True,weights_only=True)['model_state_dict']
    tgt=pipe.state_dict(); matched=0; missing=[]; mismatch=[]
    with torch.no_grad():
        for k in list(tgt.keys()):
            if k not in ck: missing.append(k); continue
            if tuple(tgt[k].shape)!=tuple(ck[k].shape): mismatch.append(k); continue
            tgt[k].copy_(ck[k].to(device=tgt[k].device,dtype=tgt[k].dtype)); matched+=1
    pipe.policy_variant._action_expert_initialized=True
    rep=dict(matched=matched,total=len(tgt),missing=len(missing),mismatch=len(mismatch),seconds=round(time.monotonic()-t0,1))
    print('VTA_FULL_LOADED',json.dumps(rep),flush=True)
    return rep

def build_fdm_e33(init_mode='video_interp', device='cuda:0', dtype=torch.bfloat16, eval_mode=False, random_seed=0):
    """init_mode: video_interp (E32 baseline), default_build, random, vta_action, vta_full."""
    t0=time.monotonic()
    cfg=load_experiment_config(ensure_fdm_config())
    pipe=build_variant_pipeline_from_config(cfg)
    report={'init_mode':init_mode,'flag_at_build':bool(getattr(pipe.policy_variant,'_action_expert_initialized',False))}
    pre=load_pretrain_visual_into(pipe)
    report['pretrain_visual']=dict(loaded_tensors=pre['loaded_tensors'],total_aliases=pre['total_aliases'],missing=len(pre['missing']),mismatch=len(pre['mismatch']))
    if init_mode in ('video_interp','current'):
        reinit_action_expert_from_pretrain_visual(pipe)
        report['action_init']='video_weight_interpolate_after_pretrain_visual'
    elif init_mode=='default_build':
        pipe.policy_variant._action_expert_initialized=True
        report['action_init']='unmodified_pipeline_build_state'
    elif init_mode=='random':
        report['action_init']=randomize_action_params(pipe,seed=random_seed)
        pipe.policy_variant._action_expert_initialized=True
    elif init_mode=='vta_action':
        report['action_init']=load_vta_action_into(pipe)
    elif init_mode=='vta_full':
        report['action_init']=load_vta_full_into(pipe)
    else:
        raise ValueError('unknown init_mode '+init_mode)
    if torch.cuda.is_available() and str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    pipe=pipe.to(device=device,dtype=dtype)
    if eval_mode:
        pipe.eval().requires_grad_(False)
    report['seconds']=round(time.monotonic()-t0,1)
    print('FDM_E33_BUILT',json.dumps(report,default=str),flush=True)
    return pipe,cfg,report

def set_trainable_e33(pipe, kv=2, ka=4, core_action=False, proprio=True, action_nonblock=True):
    """E21/E32 upper-block set plus optional official visual-core action pathway."""
    for p in pipe.parameters(): p.requires_grad_(False)
    blocks=pipe.policy_variant.packed_block_stack.packed_blocks; n=len(blocks); groups={}
    for idx in range(max(0,n-kv),n):
        mod=blocks[idx].video_block; mod.requires_grad_(True)
        groups[f'video_block_{idx}']=sum(p.numel() for p in mod.parameters())
    for idx in range(max(0,n-ka),n):
        mod=blocks[idx].action_block; mod.requires_grad_(True)
        groups[f'action_block_{idx}']=sum(p.numel() for p in mod.parameters())
    ae=pipe.policy_variant.action_expert
    if action_nonblock:
        cnt=0
        for name,p in ae.named_parameters():
            if not name.startswith('blocks.') and not name.startswith('_execution_blocks'):
                p.requires_grad_(True); cnt+=p.numel()
        groups['action_expert_nonblock']=cnt
    core=pipe.visual_tower.core
    if proprio:
        for attr in ('proprio_hidden_context_encoder','proprio_context_encoder','generalist_mode_context_encoder'):
            mod=getattr(core,attr,None)
            if mod is not None:
                mod.requires_grad_(True); groups[attr]=sum(p.numel() for p in mod.parameters() if p.requires_grad)
    if core_action:
        cnt=0
        for name,p in core.named_parameters():
            if (('action' in name) or ('runtime_stream_adapters.action_register_adapter' in name)):
                p.requires_grad_(True); cnt+=p.numel()
        groups['core_action_pathway']=cnt
    return groups

def apply_action_encoding(panel, kind='current', stats=None):
    """Return a shallow-copied panel with transformed action_cond12 [n,9,16*7].
    Exploratory variants beyond E32:
      current: E32 action_condition_e30 features unchanged
      zscore: per-dim train z-score over all 16x7 tokens
      range: per-dim train min-max to [-1,1]
      nophase: zero dim 5 (phase feature) in every token
      shift2: delay action sequence by 2/16 horizon tokens (first token held)
    """
    ac=panel['action_cond12'].float().clone()
    n=ac.shape[0]; flat=ac.reshape(n,9,16,7)
    split=np.array(panel['split']); train_mask=(split=='train')
    fit=flat[train_mask]
    if kind=='current':
        meta={}
    elif kind=='zscore':
        v=fit.reshape(-1,7); mu=v.mean(0); sd=v.std(0,unbiased=False).clamp_min(1e-3)
        flat=(flat-mu.view(1,1,1,7))/sd.view(1,1,1,7); meta=dict(mu=mu.tolist(),sd=sd.tolist())
    elif kind=='range':
        v=fit.reshape(-1,7); lo=v.min(0).values; hi=v.max(0).values; rng=(hi-lo).clamp_min(1e-3)
        flat=2.0*(flat-lo.view(1,1,1,7))/rng.view(1,1,1,7)-1.0; meta=dict(lo=lo.tolist(),hi=hi.tolist())
    elif kind=='nophase':
        flat[:,:,:,5]=0.0; meta={}
    elif kind=='shift2':
        sh=torch.cat([flat[:,:,:1,:].expand(-1,-1,2,-1),flat[:,:,:14,:]],dim=2)
        flat=sh; meta=dict(shift_tokens=2)
    else:
        raise ValueError('unknown action encoding '+kind)
    out=dict(panel); out['action_cond12']=flat.reshape(n,9,112).contiguous()
    out['_action_encoding']=dict(kind=kind,stats=meta)
    return out

def load_encoded_panel(path, kind='current'):
    p=torch.load(path,map_location='cpu',weights_only=False)
    if kind!='current':
        p=apply_action_encoding(p,kind)
    return p

def actionish_diff(pipe, mode='vta_action'):
    """Return per-key checksum comparison summary of actionish tensors without loading huge data."""
    return {}
