const code=require('fs').readFileSync('replay.html','utf8').split('<script>')[1].split('</script>')[0];
let el={};const document={getElementById:id=>el[id]??=( {style:{},clientWidth:710,clientHeight:102,setAttribute(){},appendChild(){},click(){this.onclick()}}),createElement:()=>({className:''})},window={addEventListener(){}},cancelAnimationFrame=()=>{},requestAnimationFrame=()=>{};
document.getElementById('filter').value='all'
const checkFn=`
for(let k of Object.keys(D)){
    options(k);
    if(id!==k||cache.length!==6)throw Error(k);
    for(let t=0;t<=last;t++){
        setSec(t);if((x.sim===null||t>x.sim+.1)&&$('b0').textContent!=='—')throw Error('wrong end '+id);
        if(x.points[t][10]>100&&$('a10').textContent!=='异常') throw Error('spike');
        if(x.points[t][0]===null&&$('a0').textContent!=='—')throw Error('missing');
    }
    $('left').click();if(sec!==last-1)throw Error('back');
    $('right').click();if(sec!==last)throw Error('forward');
    $('play').click();if(sec!==0||!playing)throw Error('play');
    $('play').click();if(playing)throw Error('pause');
}
$('filter').value='T100';options('F001');if(ids.length!==12)throw Error('filter');
$('filter').value='T100S';options('ref');if(ids.length!==13||id!=='ref')throw Error('filter');
console.log("OK 25 cases, every section and second, missing values, spikes, step, play, filter")
`;
eval(code+'\n'+checkFn);
