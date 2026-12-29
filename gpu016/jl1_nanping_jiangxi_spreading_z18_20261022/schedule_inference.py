"""Wait for verified downloads, run eight resumable GPU shards, verify and deliver."""
import fcntl,json,os,re,signal,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
STOP=False
def atomic(path,value):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2));p.replace(path)
def stop(*_):
    global STOP
    STOP=True
    subprocess.run(['/usr/bin/docker','exec','test1','python3',str(R/'stop_inference.py')],check=False)
def idle_gpus():
    raw=subprocess.check_output(['/usr/bin/docker','exec','test1','/usr/local/corex-4.4.0/bin/ixsmi'],text=True)
    rows=re.findall(r'\|\s*(\d+)\s+Iluvatar.*?\|.*?\n.*?\|\s*(\d+)MiB\s*/',raw)
    return {int(k) for k,v in rows if int(v)<512 and 4<=int(k)<=11}
def command(script,*args,gpu=None):
    cmd=['/usr/bin/docker','exec','-e','PYTHONUNBUFFERED=1','-e','TZ=Asia/Shanghai','-e',f'N_WORKERS={1 if gpu is not None else 10}',
         '-e','LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64','-e','PYTHONPATH=/usr/local/corex-4.4.0/lib64/python3/dist-packages:/data/sam3:/data/sam3_lora/work:/data/sam3_lora/dinov3:/data/forest_benchmark_20260924/scripts']
    if gpu is not None:cmd+=['-e',f'CUDA_VISIBLE_DEVICES={gpu}']
    return cmd+['-w',str(R),'test1','python3','-u',str(R/script),*map(str,args)]
def main():
    lock=(R/'inference.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    plan=json.loads((R/'manifest.json').read_text());contract=json.loads((R/'inference_contract.json').read_text())['contract_sha256']
    def report(stage,**kwargs):
        value=dict(stage=stage,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),contract_sha256=contract,**kwargs);atomic(R/'inference_progress.json',value);print(json.dumps(value),flush=True)
    assert json.loads((R/'pilot_verified.json').read_text())['contract_sha256']==contract
    assert json.loads((R/'pilot_visual_review.json').read_text())['contract_sha256']==contract
    while not STOP:
        if (R/'completion_summary.json').exists():
            done=json.loads((R/'completion_summary.json').read_text())
            if done.get('status')=='download_verified' and done.get('verified_tiles')==plan['tile_count'] and done.get('coords_sha256')==plan['coords_sha256']:break
        report('waiting_verified_download',required_tiles=plan['tile_count']);time.sleep(60)
    if STOP:return
    (R/'logs').mkdir(exist_ok=True);running={};attempts={};retry_at={};shards=8
    for shard in range(shards):attempts[shard]=0
    while not STOP:
        done=[]
        for shard in range(shards):
            p=R/'predictions'/f'shard_{shard}_complete.json'
            if p.exists():
                row=json.loads(p.read_text())
                if row['contract_sha256']==contract and row['shards']==shards:done.append(shard)
        if len(done)==shards:break
        for gpu,(shard,process,log) in list(running.items()):
            if process.poll() is not None:
                log.close();del running[gpu]
                if process.returncode:
                    attempts[shard]+=1;retry_at[shard]=time.time()+300
                    report('shard_failed',shard=shard,exit_code=process.returncode,attempts=attempts[shard])
        pending=[s for s in range(shards) if s not in done and s not in [r[0] for r in running.values()]]
        failed=[s for s in pending if attempts[s]>=3]
        if failed:
            report('needs_attention',failed_shards=failed,completed_shards=done)
            time.sleep(60);continue
        for gpu in sorted(idle_gpus()-set(running)):
            eligible=[s for s in pending if time.time()>=retry_at.get(s,0)]
            if not eligible:break
            shard=eligible[0];pending.remove(shard);log=(R/'logs'/f'shard_{shard}.log').open('a')
            p=subprocess.Popen(command('infer_worker.py','--shard',shard,'--shards',shards,gpu=gpu),stdout=log,stderr=subprocess.STDOUT)
            running[gpu]=(shard,p,log)
        report('inference',completed_shards=done,running={str(g):s for g,(s,_,_) in running.items()},total_shards=shards)
        time.sleep(30)
    if STOP:return
    report('independent_verification')
    subprocess.run(command('verify_predictions.py'),check=True)
    report('preparing_case_previews')
    subprocess.run(command('make_cases.py'),check=True)
    result=json.loads((R/'inference_completion.json').read_text());assert result['status']=='all_three_models_verified'
    result['status']='delivery_ready';result['previews']=len(list((R/'previews').glob('*.jpg')))
    atomic(R/'delivery_ready.json',result);report('complete',tile_count=plan['tile_count'],model_families=3,previews=result['previews'])
    (R/'完成报告.txt').write_text(f"南平、江西播撒覆盖区：三模型推理和独立核验完成\n影像：吉林一号 2025 一张图，原生 z18\n瓦片：{plan['tile_count']:,} 张；区块：{result['blocks']:,} 个\n模型：泉州地物/道路/云；原生产版 SegFormer-B1；续训 mix_pseudo step1500\n新田埂：0.5、0.4 两档；原版：0.5；概率图均保留\n坐标：EPSG:3857，输出均为原生 z18 网格\n结果：{R/'vrt'}\n案例：{R/'previews/index.html'}\n核验：文件哈希、覆盖数、坐标、无数据、类别值、阈值单调性全部通过\n注意：1 条南平播撒记录缺轨迹；自动预测不等于人工真值。田埂推理沿用 10 月 22 日对照的 bicubic x2、512/384 设置，旧权重保持生产版。\n完成时间：{result['verified_at']}\n")
if __name__=='__main__':main()
