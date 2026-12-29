"""Resolve the VTA release and offline FDM configurations without starting training.

--check-weights requires the complete integrity report. The meta device never
allocates parameter storage and cannot be used to claim a numerical forward pass.
"""
import argparse, json, os, re, tempfile
from pathlib import Path
import torch, yaml
from open_wam.configs import load_experiment_config, resolve_experiment_config_reference
from open_wam.pipelines import build_variant_pipeline_from_config
from open_wam.runtime.checkpoints import normalize_checkpoint_state_dict

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT/'upstream/assets'
OUT = Path('/out/release')
FDM = 'configs/experiments/dual_expert_libero_conditional_dynamics.yaml'

def write(p,obj):
    p.write_text(yaml.safe_dump(obj,sort_keys=False))

def configs():
    OUT.mkdir(parents=True,exist_ok=True)
    registry=OUT/'local_paths.yaml'
    ds='/out/libero'
    write(registry,dict(paths=dict(
        models=dict(lingbot_va_base=str(ASSETS/'front')),
        datasets=dict(libero_root=ds,libero_replay_status_path=ds+'/meta/replay_status.jsonl',
                      empty_text_embedding=ds+'/empty_text.pt',
                      libero_gjd_counterfactual_train_latent_root=ds+'/encoded_train',
                      libero_gjd_counterfactual_val_latent_root=ds+'/encoded_val'))))
    os.environ['OPEN_WAM_LOCAL_PATHS']=str(registry)
    file=Path(resolve_experiment_config_reference(FDM))
    raw=yaml.safe_load(file.read_text())
    assert raw['policy_variant']['program']=='forward_dynamics'
    # The source experiment references a non-public internal artifact. Build
    # the actual architecture but never silently substitute random video weights.
    raw['backbone'].update(runtime_backbone_artifact_path=None,load_reference_core_weights=False,
                           train_attn_mode='torch',infer_attn_mode='torch')
    write(OUT/'fdm_structure_only.yaml',raw)
    return dict(vta=ASSETS/'vta/resolved_config.yaml',fdm=OUT/'fdm_structure_only.yaml')

def schema(path):
    cfg=load_experiment_config(path)
    print(path.name,cfg.policy_variant.program,flush=True)
    assert str(cfg.backbone.pretrained_model_name_or_path)==str(ASSETS/'front')
    # The frozen external encoders are separate downloads. Exclude them for
    # a model-state schema check. Do not modify the official YAML.
    raw=yaml.safe_load(path.read_text())
    raw['backbone'].update(load_wan_vae_frontend=False,load_text_conditioning=False,
                           load_reference_core_weights=False,train_attn_mode='torch')
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)/'meta.yaml'
        write(tmp,raw)
        stripped=load_experiment_config(tmp)
        with torch.device('meta'):
            pi=build_variant_pipeline_from_config(stripped)
        return {k:tuple(v.shape) for k,v in pi.state_dict().items()},sum(p.numel() for p in pi.parameters())

def compare(dst,src):
    match={k for k,v in dst.items() if src.get(k)==v}
    mismatch=[k for k in dst if k in src and k not in match]
    return dict(exact=len(match),missing=sorted(set(dst)-set(src)),extra=sorted(set(src)-set(dst)),
                shape_mismatch=mismatch)

def visual_mapping(shapes,src):
    # Packed dual-expert models move both groups of blocks at construction.
    # Only transfer the video half. Never copy any source action adapter.
    aliases={}
    mismatched=[]
    rx=re.compile(r'policy_variant\.packed_block_stack\.packed_blocks\.(\d+)\.video_block\.(.*)')
    for k,v in shapes.items():
        match=rx.fullmatch(k)
        if match:
            candidates=[k, 'visual_tower.core.blocks.'+match[1]+'.'+match[2]]
        elif k.startswith('visual_tower.') and not any(w in k for w in ('action','proprio','stream_adapters')):
            candidates=[k]
        else:
            continue
        valid=[key for key in candidates if key in src and src[key]==v]
        if len(valid)==1:
            aliases[k]=valid[0]
        else:
            mismatched.append(k)
    return dict(exact_or_renamed=len(aliases),unmatched=mismatched,
                matched_video_blocks=len({rx.fullmatch(k)[1] for k in aliases if rx.fullmatch(k)}),
                unmatched_block_tensors=sum(bool(rx.fullmatch(k)) for k in mismatched),
                aliases=aliases)

def check_files():
    report=json.loads(Path('/out/verification.json').read_text())
    assert report['summary']['all_verified'] and report['mode']=='full'
    weights={}
    for name in ('vta','pretrain'):
        info=json.loads((ASSETS/name/'release_metadata.json').read_text())
        expected=(info['weights'] if name=='vta' else info['checkpoint_files']['model_state.pt'])['sha256']
        entry=next(v for v in report['files'] if v['path']==name+'/model_state.pt')
        assert entry['status']=='verified' and entry['expected']==expected
        state=torch.load(ASSETS/name/'model_state.pt',map_location='meta',mmap=True,weights_only=True)
        if name=='pretrain':
            state=state[info['model_payload_key']]
        state=normalize_checkpoint_state_dict(state)
        if name=='vta':
            assert len(state)==info['weights']['tensor_count']
            assert sum(t.numel() for t in state.values())==info['weights']['parameter_elements']
        weights[name]={k:tuple(v.shape) for k,v in state.items()}
    return weights

def main(check):
    shapes={}
    result=dict(scope='architecture and tensor metadata only',models={})
    for name,path in configs().items():
        shapes[name],num=schema(path)
        item=dict(parameters=num,tensors=len(shapes[name]),config=str(path))
        result['models'][name]=item
        print(name,item,flush=True)
    if check:
        w=check_files()
        result['vta_release']=compare(shapes['vta'],w['vta'])
        result['pretrain_to_fdm_visual']=visual_mapping(shapes['fdm'],w['pretrain'])
        print('matching VTA tensors',result['vta_release']['exact'],'FDM visual',result['pretrain_to_fdm_visual']['exact_or_renamed'])
    dest=OUT/('weight_shapes.json' if check else 'architecture.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    if check:
        allowed=set(json.loads((ASSETS/'vta/release_metadata.json').read_text())['omitted_inactive_tensors'])
        report=result['vta_release']
        if set(report['missing'])-allowed or report['extra'] or report['shape_mismatch']:
            raise ValueError('Review VTA release compatibility report before inference')
        video=result['pretrain_to_fdm_visual']
        if video['matched_video_blocks']!=30 or video['unmatched_block_tensors']:
            raise ValueError('Review incomplete pretrained visual block mapping')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check-weights',action='store_true')
    main(ap.parse_args().check_weights)
