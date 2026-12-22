"""A standalone frame inspector. No network, production overlays or labels."""
import json


def viewer(clip, tracks, trial):
    data = {"tracks": {k: tracks[k] for k in ("raw", "held", "joint", "rigid", "body")}, "seconds": clip["seconds"],
            "window": list(map(int, trial.split("-"))) if trial else []}
    return HTML.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c"))


HTML = """<!doctype html><meta charset="utf-8"><title>Racket reconstruction</title>
<style>
body{background:#10161e;color:#ecf4ff;max-width:960px;margin:3vh auto;font:16px system-ui}
canvas,input{width:100%}canvas{background:#172330;border-radius:10px}
select,button{background:#253346;color:inherit;padding:6px;border:0;font:inherit}strong{margin:1em}
table{width:100%;text-align:left;font-variant-numeric:tabular-nums}td,th{padding:4px}
</style>
<h2>Racket reconstruction</h2>
<select id="method" aria-label="Tracker"><option>joint</option><option>rigid</option><option>body</option><option>held</option></select>
<button id="prev">←</button> <button id="next">→</button> <strong id="frame"></strong>
<p id="key"></p><canvas width="960" height="440"></canvas>
<input type="range" id="seek" min="0" aria-label="Source frame">
<table><thead><tr><th>Point<th>Source<th>Position (px)<th>Correction (px)<th>Uncertainty (px)</thead><tbody></tbody></table>
<p>Hollow circles show selected observations. The cross marks the wrist. The shaft starts at the wrist. The separate butt marker shows the physical handle end.
Uncertainty is a heuristic. Use ← and → to step.</p>
<script>
const data=__DATA__, {tracks,seconds}=data, [lo,hi]=data.window;
const $=id=>document.getElementById(id), seek=$('seek'), g=document.querySelector('canvas').getContext('2d');
const colors={observed:'#70e3a3',corrected:'#ffae54',filled:'#64cdff',projected:'#d899ff',unavailable:'#a7b1bf'};
$('key').innerHTML=Object.entries(colors).map(([s,c])=>'<span style="color:'+c+'">● '+s+'</span>').join('　');
const points=r=>r?r.kp.map((p,k)=>k===2 && 'handle_estimate' in r?r.handle_estimate:p):Array(5).fill(null);
const xy=Object.values(tracks).flatMap(t=>t.flatMap(r=>points(r).concat(r?.arm||[]))).filter(Boolean);
const bounds=k=>xy.reduce(([a,b],p)=>[Math.min(a,p[k]),Math.max(b,p[k])],[Infinity,-Infinity]);
const [x,X]=bounds(0),[y,Y]=bounds(1), scale=Math.min(900/(X-x+1),390/(Y-y+1));
const pos=p=>[480+(p[0]-(X+x)/2)*scale,220+(p[1]-(Y+y)/2)*scale];
function draw(){
 const i=+seek.value,r=tracks[$('method').value][i],pts=points(r),raw=points(tracks.raw[i]);
 $('frame').textContent='Frame '+i+' / '+seek.max+'   ·   '+seconds[i].toFixed(3)+' s'+(i>=lo&&i<hi?'   ·   masked':'');
 g.clearRect(0,0,960,440);g.lineWidth=2;
 function line(a,b,color='#86a2bc'){
   if(!a||!b)return;g.strokeStyle=color;g.beginPath();g.moveTo(...pos(a));g.lineTo(...pos(b));g.stroke();
 }
 if(r?.arm){const [s,e,w]=r.arm;line(s,e);line(e,w);const [u,v]=pos(w);
   g.fillStyle='white';g.fillRect(u-7,v-1,14,2);g.fillRect(u-1,v-7,2,14)}
 const wrist=r?.arm?.[2]??r?.kp[2];
 line(wrist,pts[1]??pts[0]);
 if(wrist && pts[2]){g.setLineDash([3,4]);line(wrist,pts[2]);g.setLineDash([])}
 for(const [a,b] of [[1,3],[3,0],[0,4],[4,1],[0,1]])line(pts[a],pts[b]);
 const rows=document.querySelector('tbody');rows.replaceChildren();
 for(const [k,name] of ['Tip','Base','Butt','Left','Right'].entries()){
   const p=pts[k],src=r?.source?.[k]||(!p?'unavailable':r.inferred?'projected':r.tracked?'filled':'observed');
   if(raw[k]){g.strokeStyle='#c4cdda';g.beginPath();g.arc(...pos(raw[k]),9,0,2*Math.PI);g.stroke();line(raw[k],p,colors[src])}
   if(p){g.fillStyle=colors[src];g.beginPath();g.arc(...pos(p),5,0,2*Math.PI);g.fill()}
   const row=rows.insertRow();row.style.color=colors[src];
   for(const item of [name,src,p?.slice(0,2).map(n=>n.toFixed(1)).join(', '),r?.correction_px?.[k]?.toFixed(1),
       r?.uncertainty_px?.[k]?.toFixed(1)])row.insertCell().textContent=item??'—';
 }
}
seek.max=seconds.length-1;seek.value=lo||0;seek.oninput=$('method').onchange=draw;
function step(d){seek.value=+seek.value+d;draw()}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
document.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}};
draw();
</script>"""
