/* === FIXED 16:9 STAGE SCALER === */
const stage=document.getElementById('stage');
function fit(){
  const s=Math.min(innerWidth/1920,innerHeight/1080);
  stage.style.transform=`translate(${(innerWidth-1920*s)/2}px,${(innerHeight-1080*s)/2}px) scale(${s})`;
}
addEventListener('resize',fit);fit();

/* === CONTENT === */
const slides=[...document.querySelectorAll('.slide')];
const TOTAL=slides.length;
let i=0, started=Date.now();

/* === CROSS-WINDOW SYNC (presenter window lives in a separate browser window) === */
const chan=('BroadcastChannel' in window)?new BroadcastChannel('lts-deck'):null;
function broadcast(){
  const msg={type:'slide',i:i,n:slides[i].dataset.n,total:TOTAL,started:started};
  if(chan) chan.postMessage(msg);
  try{localStorage.setItem('lts-deck',JSON.stringify({...msg,t:Date.now()}));}catch(e){}
}
function show(n,quiet){
  i=Math.max(0,Math.min(TOTAL-1,n));
  slides.forEach((s,k)=>s.classList.toggle('active',k===i));
  document.getElementById('prog').style.width=((i+1)/TOTAL*100)+'%';
  document.getElementById('notetext').textContent=NOTES[slides[i].dataset.n]||'(no notes)';
  try{location.hash=i+1;}catch(e){}
  if(!quiet) broadcast();
}
/* the presenter window can drive the main deck too */
if(chan) chan.onmessage=e=>{ if(e.data&&e.data.type==='goto'&&e.data.i!==i) show(e.data.i,true); };
addEventListener('storage',e=>{
  if(e.key==='lts-deck-cmd'&&e.newValue){
    try{const d=JSON.parse(e.newValue); if(d.type==='goto'&&d.i!==i) show(d.i,true);}catch(err){}
  }
});

/* === PRESENTER WINDOW === */
let pres=null;
function openPresenter(){
  if(pres&&!pres.closed){pres.focus();return;}
  pres=window.open('','lts-presenter','width=1100,height=780');
  if(!pres){alert('Allow pop-ups for this page to open the presenter window.');return;}
  pres.document.write(PRESENTER_HTML);
  pres.document.close();
  /* hand the notes across once the presenter document has parsed */
  const inject=()=>{
    try{ if(pres.__inject){ pres.__inject(NOTES,TITLES); broadcast(); } else setTimeout(inject,60); }
    catch(e){ setTimeout(inject,60); }
  };
  setTimeout(inject,80);
}
const PRESENTER_HTML="<!doctype html><html><head><meta charset='utf-8'><title>Presenter &middot; Learning to Screen<\/title>\n<link rel='preconnect' href='https://fonts.googleapis.com'><link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>\n<link href='https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500&family=IBM+Plex+Mono:wght@400;500&family=Source+Serif+4:wght@600&display=swap' rel='stylesheet'>\n<style>\n*{box-sizing:border-box}\nbody{margin:0;background:#0E1526;color:#E2DCD0;font-family:'DM Sans',system-ui,sans-serif;\n display:flex;flex-direction:column;height:100vh;overflow:hidden}\nheader{display:flex;justify-content:space-between;align-items:center;padding:14px 22px;\n border-bottom:1px solid #2E3D5C;font-family:'IBM Plex Mono',monospace;font-size:12px;\n letter-spacing:.16em;text-transform:uppercase;color:#8A96A8;flex:none}\nheader b{color:#C8A870;font-weight:500}\n#clock{font-size:26px;color:#E2DCD0;letter-spacing:.06em}\n#now{flex:none;padding:16px 22px 10px}\n#now .k{font-family:'IBM Plex Mono',monospace;font-size:11px;letter-spacing:.2em;\n text-transform:uppercase;color:#C8A870;margin-bottom:5px}\n#now .t{font-family:'Source Serif 4',Georgia,serif;font-size:26px;font-weight:600;line-height:1.2}\n#notes{flex:1;overflow:auto;padding:6px 22px 20px;white-space:pre-wrap;font-size:16.5px;\n line-height:1.66;color:#CFD6E2;border-top:1px solid #1E2A44;margin-top:10px;padding-top:16px}\n#next{flex:none;border-top:1px solid #2E3D5C;padding:12px 22px 14px;background:#0A1020}\n#next .k{font-family:'IBM Plex Mono',monospace;font-size:10.5px;letter-spacing:.2em;\n text-transform:uppercase;color:#4E5A6E;margin-bottom:4px}\n#next .t{font-size:15px;color:#8A96A8}\nfooter{flex:none;display:flex;gap:10px;padding:12px 22px 16px;border-top:1px solid #2E3D5C}\nbutton{flex:1;background:#16203A;color:#E2DCD0;border:1px solid #2E3D5C;padding:11px;\n font-family:'IBM Plex Mono',monospace;font-size:12px;letter-spacing:.14em;text-transform:uppercase;\n cursor:pointer;border-radius:0}\nbutton:hover{border-color:#C8A870;color:#C8A870}\nbutton:focus-visible{outline:2px solid #C8A870;outline-offset:2px}\n.bar{height:2px;background:#C8A870;width:0;transition:width .3s}\n<\/style><\/head><body>\n<header><span>Presenter &middot; <b id='pos'>1 / 1<\/b><\/span><span id='clock'>00:00<\/span><\/header>\n<div class='bar' id='bar'><\/div>\n<div id='now'><div class='k' id='kick'>\u2014<\/div><div class='t' id='title'>\u2014<\/div><\/div>\n<div id='notes'>Waiting for the deck\u2026<\/div>\n<div id='next'><div class='k'>Next up<\/div><div class='t' id='nextt'>\u2014<\/div><\/div>\n<footer><button id='prev'>&larr; Prev<\/button><button id='next-b'>Next &rarr;<\/button><\/footer>\n<script>\nlet NOTES={},TITLES={},cur=0,total=1,t0=Date.now();\nconst chan=('BroadcastChannel' in window)?new BroadcastChannel('lts-deck'):null;\nfunction paint(){\n  document.getElementById('pos').textContent=(cur+1)+' / '+total;\n  document.getElementById('bar').style.width=((cur+1)/total*100)+'%';\n  const n=String(cur+1);\n  document.getElementById('kick').textContent=TITLES[n]||'\u2014';\n  document.getElementById('title').textContent='Slide '+(cur+1);\n  document.getElementById('notes').textContent=NOTES[n]||'(no notes for this slide)';\n  document.getElementById('nextt').textContent=(cur+2<=total)?(TITLES[String(cur+2)]||'\u2014'):'End of deck';\n}\nfunction goto(i){cur=Math.max(0,Math.min(total-1,i));\n  if(chan)chan.postMessage({type:'goto',i:cur});\n  try{localStorage.setItem('lts-deck-cmd',JSON.stringify({type:'goto',i:cur,t:Date.now()}));}catch(e){}\n  paint();}\nif(chan)chan.onmessage=e=>{const d=e.data;if(d&&d.type==='slide'){cur=d.i;total=d.total;if(d.started)t0=d.started;paint();}};\naddEventListener('storage',e=>{if(e.key==='lts-deck'&&e.newValue){try{const d=JSON.parse(e.newValue);\n  cur=d.i;total=d.total;if(d.started)t0=d.started;paint();}catch(err){}}});\ndocument.getElementById('prev').onclick=()=>goto(cur-1);\ndocument.getElementById('next-b').onclick=()=>goto(cur+1);\naddEventListener('keydown',e=>{if(['ArrowRight','ArrowDown',' '].includes(e.key)){e.preventDefault();goto(cur+1);}\n  else if(['ArrowLeft','ArrowUp'].includes(e.key)){e.preventDefault();goto(cur-1);}});\nsetInterval(()=>{const s=Math.floor((Date.now()-t0)/1000);\n  document.getElementById('clock').textContent=String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');},500);\nwindow.__inject=(n,t)=>{NOTES=n;TITLES=t;paint();};\npaint();\n<\/script><\/body><\/html>";
setTimeout(()=>{},0);

/* === KEYS === */
addEventListener('keydown',e=>{
  if(['ArrowRight','ArrowDown',' ','PageDown'].includes(e.key)){e.preventDefault();show(i+1);}
  else if(['ArrowLeft','ArrowUp','PageUp'].includes(e.key)){e.preventDefault();show(i-1);}
  else if(e.key==='Home')show(0); else if(e.key==='End')show(TOTAL-1);
  else if(e.key==='n'||e.key==='N')document.getElementById('notes').classList.toggle('on');
  else if(e.key==='p'||e.key==='P')openPresenter();
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();}
});
let x0=null;
addEventListener('touchstart',e=>x0=e.touches[0].clientX,{passive:true});
addEventListener('touchend',e=>{if(x0===null)return;const d=e.changedTouches[0].clientX-x0;
  if(Math.abs(d)>55)show(i+(d<0?1:-1));x0=null;},{passive:true});
addEventListener('beforeunload',()=>{if(pres&&!pres.closed)pres.close();});
show(Math.max(0,(parseInt(location.hash.slice(1))||1)-1));
