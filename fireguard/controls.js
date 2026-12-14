(()=>{
const el=id=>document.getElementById(id);
const show=l=>{el('live').setAttribute('aria-pressed',l);el('compare').setAttribute('aria-pressed',!l);el('demo').hidden=l;el('lab').hidden=!l};
el('live').onclick=()=>show(true);el('compare').onclick=()=>show(false);
const src=document.createElement('canvas'),view=el('result'),g=src.getContext('2d'),out=view.getContext('2d');
const size=src.height=src.width=view.width;
let boxes=null,ready=false,busy=false;
const status=text=>{el('summary').textContent=text};
function paint(){
 out.drawImage(src,0,0);
 const threshold=Number(el('threshold').value);
 el('pct').textContent=threshold+'%';
 if(!boxes)return;
 const shown=boxes.filter(b=>b.score>=threshold/100);
 const labels=['火焰','烟雾'],colors=['#ffac51','#54e6ff'];
 out.font='bold 23px system-ui';out.lineWidth=4;
 const labelsDrawn=[];for(const b of shown){
  const x=b.left*size,y=b.top*size,text=labels[b.label]+' '+Math.round(b.score*100)+'%';
  const width=out.measureText(text).width+18,tx=Math.min(x,size-width);
  let ty=Math.max(0,y-34);const overlaps=t=>labelsDrawn.some(r=>tx<r.x+r.w&&tx+width>r.x&&Math.abs(t-r.y)<35);
  if(overlaps(ty))ty=Math.min(size-34,b.bottom*size);
  while(overlaps(ty)&&ty>=36)ty-=36;
  labelsDrawn.push({x:tx,y:ty,w:width});
  out.strokeStyle=out.fillStyle=colors[b.label];out.strokeRect(x,y,(b.right-b.left)*size,(b.bottom-b.top)*size);out.fillRect(tx,ty,width,34);
  out.fillStyle='#051329';out.fillText(text,tx+9,ty+25);
 }
 status(shown.length?'候选框　'+labels.map((k,i)=>k+' '+shown.filter(b=>b.label===i).length).join('　'):'当前阈值下没有候选框');
}
function useImage(pic,sample){
 g.fillStyle='#727272';g.fillRect(0,0,size,size);
 if(sample)g.drawImage(pic,304,189,431,430,0,0,size,size);
 else{
  const scale=size/Math.max(pic.naturalWidth,pic.naturalHeight),w=Math.round(pic.naturalWidth*scale),h=Math.round(pic.naturalHeight*scale);
  g.drawImage(pic,Math.floor((size-w)/2),Math.floor((size-h)/2),w,h);
 }
 ready=true;boxes=null;paint();status(sample?'可直接体验炉火样图':'图片已载入，请点击开始检测');
}
el('threshold').oninput=paint;
el('sample').onclick=async()=>{const i=document.querySelector('figure img:nth-child(2)');try{await i.decode();useImage(i,true)}catch{status('请另选图片')}};
el('pick').onclick=()=>el('photo').click();
el('photo').onchange=async e=>{
 const f=e.target.files[0];e.target.value='';if(!f||busy)return;
 if(!['image/jpeg','image/png','image/webp'].includes(f.type)||f.size>15000000){status('请选择小于 15 MB 的 JPG、PNG 或 WebP');return}
 const img=new Image(),u=URL.createObjectURL(f);
 try{img.src=u;await img.decode();if(!busy)useImage(img,false)}catch{status('图片无法打开，请换一张')}finally{URL.revokeObjectURL(u)}
};
el('run').onclick=async()=>{
 if(!ready||busy)return;busy=true;boxes=null;paint();
 const lock=v=>['pick','sample','run'].forEach(k=>el(k).disabled=v);
 lock(true);status('正在本机识别，首次运行需要一些时间…');el('run').textContent='识别中…';
 try{await new Promise(ok=>setTimeout(ok,50));await tf.setBackend('cpu');await tf.ready();const frame=document.createElement('canvas');frame.width=frame.height=448;
 const ctx=frame.getContext('2d');ctx.drawImage(src,0,0,448,448);
 boxes=await infer(frame);paint()}
 catch(e){console.warn(e);status('无法启动模型，请重载或查看原作对照')}
 finally{busy=false;lock(false);el("run").textContent="开始检测"}
};
el('sample').click();
})();
