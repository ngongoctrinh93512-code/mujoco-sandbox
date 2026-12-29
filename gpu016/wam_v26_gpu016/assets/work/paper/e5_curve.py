"""Build the offline E5 chart. Reads out/e5/signs.json and writes curve.html."""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'out' / 'e5'


def chart_data(raw):
    """Extract chart values only, checking counts against the underlying panel."""
    n, r = len(raw['sites']), raw['repeats']
    total, bits = n*r, 2*n
    if (n < 1 or r < 1 or raw['groups'] != total or raw['actions_m'] != [0,-30,30]
            or raw['bit_offsets_m'] != [-30,30] or raw['actual']['total_bits'] != bits):
        raise ValueError('Unexpected E5 panel dimensions or candidate order')
    ref, pred, y = raw['history_signs'], raw['predicted_signs'], raw['Y']
    if (len(ref) != n or len(pred) != n or
            any(len(t) != 2 or any(x not in (0,1) for x in t) for t in ref+pred)
            or len(y) != r or any(len(row) != n for row in y)
            or any(len(t) != 3 or any(x not in (0,1) for x in t) for row in y for t in row)):
        raise ValueError('Incomplete or nonbinary E5 inputs')
    k = sum(x != z for a,b in zip(ref,pred) for x,z in zip(a,b))
    base = sum(t[0] for row in y for t in row)
    if (raw['actual']['k'] != k or
            any(raw[key]['zero']['passed'] != base for key in ('history','predicted'))):
        raise ValueError('Inconsistent mismatch count or baseline')
    data = dict(sites=n, repeats=r, total=total, bits=bits, k=k, base=base, modes=[])
    for field, mode, order in [('flips','negative_first',(0,1)),
                               ('flips_positive_first','positive_first',(1,0))]:
        def passed(signs):
            return sum(row[i][next((a+1 for a in order if t[a]),0)]
                       for row in y for i,t in enumerate(signs))
        actual = passed(pred)
        hist = passed(ref)
        if (actual != raw['predicted'][mode]['passed'] or hist != raw['history'][mode]['passed']
                or len(raw[field]) != bits+1):
            raise ValueError('Mode results disagree with supplied panel')
        curve = []
        for j, point in enumerate(raw[field]):
            counts = {int(s): c for s,c in point['count_histogram'].items()}
            ways = math.comb(bits,j)
            avg = sum(s*c for s,c in counts.items())/ways
            if (not counts or point['k'] != j or point['masks'] != ways
                    or any(not isinstance(c,int) or c <= 0 for c in counts.values())
                    or sum(counts.values()) != ways
                    or not 0 <= min(counts) <= max(counts) <= total
                    or min(counts) != point['worst_passed'] or max(counts) != point['best_passed']
                    or not math.isclose(avg,point['mean_passed'],abs_tol=1e-10)
                    or (j == 0 and hist not in counts) or (j == k and actual not in counts)):
                raise ValueError('Invalid success distribution at %s, k=%d' % (mode,j))
            curve.append([min(counts),avg,max(counts),ways])
        data['modes'].append(dict(actual=actual,hist=hist,curve=curve))
    return data


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>省电判断与选路表现 · 竹山调运 E5</title>
<style>
:root{color-scheme:light;--ink:#183531;--sub:#526963;--muted:#69807a;--teal:#056c60;--soft:#d7ede6;--rust:#ac451c;--line:#dce5e1}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f4f7f5;font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:35px 32px}
header,.row,.tabs,.legend,.controls,.legend span,.badge{display:flex;align-items:center}
header,.row{justify-content:space-between;gap:16px}
header{font-weight:650;letter-spacing:.05em;font-size:13px;color:var(--teal)}
.badge{gap:9px}.badge:before{content:"";height:12px;width:12px;background:var(--teal);border-radius:50% 0 50% 50%}
header small{color:var(--sub);font-size:12px;font-weight:500;letter-spacing:.03em}
h1{font-size:clamp(24px,3vw,34px);margin:17px 0 5px;line-height:1.4;letter-spacing:-.03em}
p{margin:0;color:var(--sub)}section{margin-top:24px;padding:22px 27px 20px;background:white;border:1px solid var(--line);border-radius:16px;box-shadow:0 4px 16px #1a3c2f05}
h2{font-size:17px;margin:0}.tabs{padding:3px;background:#edf2ef;border-radius:9px;gap:3px}
button{border:0;color:var(--sub);background:transparent;padding:7px 14px;font:inherit;font-size:13px;white-space:nowrap;cursor:pointer;border-radius:7px}
button[aria-pressed=true]{background:#fff;color:var(--teal);font-weight:650;box-shadow:0 1px 4px #1a3c2f1a}
button:focus-visible,input:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
.legend{margin:16px 0 9px;gap:10px 24px;flex-wrap:wrap;color:var(--sub);font-size:13px}
.legend span{gap:7px}.legend i{display:block;width:19px}.band{height:11px;background:var(--soft);border:1px solid #b6dad0;border-radius:2px}
.mean{border-top:3px solid var(--teal)}.baseline{border-top:2px dashed #687478}.legend .dot{height:10px;width:10px;background:var(--rust);border-radius:50%}
.plot{width:100%;position:relative}svg{display:block;width:100%;height:clamp(260px,34vw,336px);touch-action:pan-y;cursor:crosshair;overflow:visible}
svg text{font-size:12px;fill:#5a716b}svg .marktext{fill:var(--rust);font-weight:650}
.axis{text-align:center;font-size:13px;color:var(--sub)}
.controls{margin:15px 0 17px;gap:18px}.controls label{min-width:70px;font-size:15px;font-weight:650}.controls button{color:var(--rust);background:#fbf1ec;padding:7px 11px;font-weight:600}
input{flex:1;min-width:0;accent-color:var(--teal);height:20px;cursor:ew-resize}
.stats{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--line);padding-top:18px;gap:12px}
.stats article{display:flex;flex-direction:column;row-gap:2px}.stats small,.stats span{font-size:13px;color:var(--sub)}
.stats b{font-size:clamp(19px,2.2vw,26px);letter-spacing:-.025em;font-weight:620;line-height:1.4}
#avg{color:var(--teal)}#actual{color:var(--rust)}#explain{font-size:14px;padding:12px 15px;background:#f5f8f7;border-radius:8px;margin-top:15px}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:25px;margin:18px 3px 0;font-size:13px;line-height:1.75}
.notes strong{color:var(--ink);font-weight:600;display:block;margin-bottom:3px}
@media(max-width:680px){main{padding:20px 12px}section{padding:16px 13px;border-radius:12px;margin-top:17px}.row{align-items:flex-start;flex-direction:column;gap:10px}.legend{gap:5px 14px;font-size:12px}header{flex-wrap:wrap;gap:5px}.stats{grid-template-columns:1fr 1fr}.controls{gap:9px}.controls button{font-size:12px}.notes{grid-template-columns:1fr;gap:12px}.stats b{font-size:22px}p{font-size:14px}}
@media print{body{background:#fff}main{padding:0}section{break-inside:avoid}.controls input{display:none}.controls button{display:none}}
</style></head>
<body><main>
<header><div class="badge">竹山调运　/　E5 仿真诊断</div><small id="sample"></small></header>
<h1>省电方向判断出错，选路会受多大影响？</h1>
<p id="intro"></p>
<section aria-label="判断错误与任务通过率">
<div class="row"><h2>任务通过率</h2>
<div class="tabs" role="group" aria-label="两侧均判断更省电时的优先顺序">
<button type="button" id="neg" aria-pressed="true">负侧优先</button>
<button type="button" id="pos" aria-pressed="false">正侧优先</button></div></div>
<div class="legend"><span><i class="mean"></i>均匀翻转平均值</span><span><i class="band"></i>最坏至最好</span>
<span><i class="dot"></i>模型实际选路</span><span><i class="baseline"></i>始终走直线</span></div>
<div class="plot"><svg id="chart" role="img" aria-label="判断不一致数量与仿真任务通过率"></svg></div>
<div class="axis">与历史参照不一致的判断数 k</div>
<div class="controls"><label for="slider" id="count"></label>
<input type="range" min="0" step="1" id="slider" aria-label="选择不一致的判断数">
<button id="reset" type="button">回到模型位置</button></div>
<div class="stats" aria-live="polite">
<article><small>所选 k · 平均通过率</small><b id="avg"></b><span id="avgN"></span></article>
<article><small>所选 k · 极端范围</small><b id="range"></b><span id="rangeN"></span></article>
<article><small id="modelLabel"></small><b id="actual"></b><span id="actualN"></span></article>
<article><small>始终走直线</small><b id="base"></b><span id="baseN"></span></article></div>
<p id="explain"></p>
</section>
<div class="notes">
<p><strong>如何读取阴影</strong>固定 k 后，枚举所有恰好翻转 k 项的组合，每种组合等权。阴影表示能达到的最低和最高通过率，不是置信区间。橙点只显示模型实际产生的那组判断。</p>
<p><strong>试验范围</strong><span id="scope"></span>历史用电只作为参照。翻转实验描述同一批仿真结果中的敏感性，不能估计未知地点的成功率。</p>
</div>
</main>
<script>
"use strict";
const D=__E5_DATA__;
const $=id=>document.getElementById(id), put=(id,value)=>{$(id).textContent=value};
const pct=(v,p=1)=>(100*v/D.total).toFixed(p)+'%';
const slider=$('slider'),chart=$('chart');
slider.max=D.bits;slider.value=D.k;
let priority=0,geo;
put('sample',D.sites+' 个地点 × '+D.repeats+' 次新扰动　·　'+D.total+' 个任务');
put('intro','每个地点分别判断 −30 m 和 +30 m 绕行是否比直线更省电，共 '+D.bits+' 项。以历史平均用电量为参照，模型有 '+D.k+' 项判断与其不一致。');
put('scope','同一批 '+D.sites+' 个地点各做 '+D.repeats+' 次新扰动。同一地点的选路在各次扰动中保持不变，'+D.total+' 个任务不能当作独立样本。');
put('modelLabel','模型实际 · k = '+D.k);
put('base',pct(D.base));put('baseN',D.base+' / '+D.total+' 个任务');
function draw(){
  const k=Number(slider.value),mode=D.modes[priority],pts=mode.curve,t=pts[k];
  const W=Math.max(240,chart.clientWidth),H=chart.clientHeight,L=42,R=W-15,U=23,B=H-26;
  const X=i=>L+(R-L)*i/D.bits,Y=n=>B-(B-U)*n/D.total;
  geo={L,R,W};
  const path=(idx,rev=false)=>{
    const points=pts.map((p,i)=>X(i)+','+Y(p[idx]));
    return (rev?points.reverse():points).join(' ');
  };
  const ln=(x,y,a,b,col,extra='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+col+'" '+extra+'/>';
  const txt=(x,y,content,anchor='middle',cls='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cls+'">'+content+'</text>';
  const dot=(x,y,r,fill)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'" stroke="#fff" stroke-width="2"/>';
  let out='';
  for(let j=0;j<=4;j++){
    const y=Y(D.total*j/4);
    out+=ln(L,y,R,y,'#dfe9e4')+txt(L-8,y+4,(25*j)+'%','end');
  }
  const step=Math.max(1,Math.ceil(D.bits/Math.max(3,Math.floor((R-L)/74))));
  for(let j=0;j<D.bits;j+=step){
    if(X(D.bits)-X(j)<26)continue;
    out+=txt(X(j),B+20,j);
  }
  out+=txt(R,B+20,D.bits);
  out+='<polygon points="'+path(0)+' '+path(2,true)+'" fill="#d7ede6" opacity=".93"/>';
  out+=ln(L,Y(D.base),R,Y(D.base),'#687478','stroke-width="1.8" stroke-dasharray="6 5"');
  out+='<polyline points="'+path(1)+'" fill="none" stroke="#056c60" stroke-width="2.8" stroke-linejoin="round"/>';
  out+=ln(X(k),U,X(k),B,'#629a8d','stroke-dasharray="3 4"');
  out+=ln(X(k),Y(t[0]),X(k),Y(t[2]),'#398777','stroke-width="1.6"');
  for (const bound of [t[0],t[2]])out+=ln(X(k)-4,Y(bound),X(k)+4,Y(bound),'#398777','stroke-width="1.6"');
  const mx=X(D.k),my=Y(mode.actual),side=D.k>D.bits/2?-1:1;
  out+=dot(X(k),Y(t[1]),k===D.k?7:5,'#056c60');
  out+=dot(mx,my,5.3,'#ac451c')+txt(mx+side*9,my-10,'模型 '+pct(mode.actual),side===1?'start':'end','marktext');
  chart.setAttribute('viewBox','0 0 '+W+' '+H);
  chart.innerHTML=out;
  put('count','k = '+k);
  put('avg',pct(t[1]));put('avgN','平均 '+t[1].toFixed(2)+' 个任务');
  put('range',pct(t[0])+' – '+pct(t[2]));put('rangeN',t[0]+' 至 '+t[2]+' 个任务');
  put('actual',pct(mode.actual));put('actualN',mode.actual+' / '+D.total+' 个任务');
  put('explain','当 k = '+k+'，共有 '+t[3].toLocaleString('zh-CN')+' 种翻转组合。两侧都判断更省电时先走'+(priority?'正侧（+30 m）':'负侧（−30 m）')+'，两侧都不省电时走直线。完全沿用历史判断可通过 '+mode.hist+' 个任务。');
}
function setMode(i){priority=i;$('neg').setAttribute('aria-pressed',String(!i));$('pos').setAttribute('aria-pressed',String(!!i));draw()}
$('neg').onclick=()=>setMode(0);$('pos').onclick=()=>setMode(1);
$('reset').onclick=()=>{slider.value=D.k;draw()};
slider.oninput=draw;
function select(e){
  const x=e.clientX-chart.getBoundingClientRect().left;
  slider.value=Math.max(0,Math.min(D.bits,Math.round((x-geo.L)*D.bits/(geo.R-geo.L))));
  draw();
}
chart.onpointerdown=select;chart.onpointermove=e=>{if(e.buttons===1)select(e)};
window.addEventListener('resize',draw);
draw();
</script></body></html>'''


def main():
    raw=json.loads((OUT/'signs.json').read_text(encoding='utf-8'))
    data=chart_data(raw)
    html=PAGE.replace('__E5_DATA__',json.dumps(data,allow_nan=False,separators=(',',':')))
    path=OUT/'curve.html'
    path.write_text(html,encoding='utf-8')
    print('Wrote',path,'tasks',data['total'],'mismatches',data['k'],flush=True)


if __name__=='__main__':
    main()
