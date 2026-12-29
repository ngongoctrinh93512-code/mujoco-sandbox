from pathlib import Path
import re,collections,os
def search():
 for gi,root in enumerate(sorted([*Path('/data').glob('dji*'),*Path('/data').glob('bamboo*')])):
    q=collections.Counter()
    for p,ds,fs in os.walk(root):
        ds[:]=[d for d in ds if not d.startswith('.') and not re.search('secret|login|pass|cred|session|account|chat|profile|设备|密码|凭据|浏览|cookie|browser|chrome|private|secrets|bak|backup|容器|cache|node_modules|历史账号|tokens?',d,re.I)]
        if len(Path(p).relative_to(root).parts)>7:
            ds[:]=[]
        for f in fs:
            if re.search('secret|login|pass|cred|session|chat|profile|设备|密码|凭据|浏览|cookie|browser|chrome|private|secrets|bak|backup|容器|cache|node_modules|历史账号|tokens?',f,re.I):continue
            cat='other'
            if f=='flight_records_all.json':cat='raw_list'
            elif re.fullmatch(r'batch_.*\.xlsx',f):cat='excel_batch'
            elif re.search('manifest|清单',f,re.I):cat='manifest'
            elif re.search('lifting|吊运|架次|轨迹|flight_record|sample_bamboo',f,re.I):cat='lifting'
            elif re.search('playback|回放|std_detail|视频|replay|detail_url',f,re.I):cat='playback'
            elif f.endswith(('.mp4','.kml','.zip','.sqlite','.db','.parquet','.bin','.xlsx','.geojson')):cat=f.split('.')[-1]
            if cat=='other':continue
            q[cat]+=1
            yield gi,root,Path(p)/f,cat
    print('project',gi,dict(q))
if __name__=='__main__':
 for x in search():pass
