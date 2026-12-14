(()=>{
const c=document.querySelector('#mesh'),g=c.getContext('2d'),still=document.createElement('canvas'),x=still.getContext('2d');
let w,h,r,ox,oy,s,seed=128,last=0,px=0,py=0,dx=0,dy=0,raf=0,visible=true;
const reduce=matchMedia('(prefers-reduced-motion: reduce)'),R=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
const rect=(a,b,d,e,color)=>{x.fillStyle=color;x.fillRect(a,b,d,e)};
function line(a,b,d,e,color,l=1){x.strokeStyle=color;x.lineWidth=l;x.beginPath();x.moveTo(a,b);x.lineTo(d,e);x.stroke()}
function radial(a,b,m,color){const z=x.createRadialGradient(a,b,0,a,b,m);z.addColorStop(0,color);z.addColorStop(1,color.slice(0,7)+'00');rect(a-m,b-m,2*m,2*m,z)}
function tower(a,top,b,base,layer){
 const hot=R()>.51?'#fe4da7':'#62e9ff',toward=a>0?-1:1,edge=a>0?a:a+b;
 const body=x.createLinearGradient(0,top,0,base);
 body.addColorStop(0,['#803988','#462166','#1e153e','#101331'][layer]);body.addColorStop(1,['#cb4f99','#64297b','#21104a','#090921'][layer]);
 rect(a,top,b,base-top,body);rect(a+b*.68,top,b*.32,base-top,'#06042066');
 if(R()<.6){rect(a+b*.19,top-7,b*.48,8,body);const pole=a+b*.4,t=top-15-R()*46;line(pole,top,pole,t,'#351741',1.3);rect(pole-1,t-1,2,2,'#fff');radial(pole,t,6,'#ff2085be')}
 if(!layer)return;
 const step=layer===1?3:layer===2?4.3:6;
 for(let yy=top+5;yy<base-1;yy+=step){
 if(R()<.18)continue;
 const tint=R()<.28?'#fee1ac':hot;
 x.globalAlpha=.13+.55*R();
 for(let j=a+2;j<a+b-3;j+=step*.72){if(R()<.45)rect(j,yy,step*.42,layer===1?.8:1.6,tint)}
 x.globalAlpha=1;
 }
 line(edge,top,edge,base,hot+'9a',.7);
 if(layer>1&&b>18){let col=R()>.42?hot:'#8c60ff';let xx=edge-toward*b*.1;
 x.shadowColor=col;x.shadowBlur=9;
 if(R()>.4){rect(xx,top+3,1.8,(base-top)*(.24+.64*R()),col);rect(xx-toward*4,top+3,1,29,col)}
 else{for(let z=0;z<3;z++)rect(a,top+z*3,b,1.5,col)}
 x.shadowBlur=0;
 if(b>42&&R()>.42){let yy=top+24+R()*Math.max(10,base-top-125);rect(a+7,yy,14,69,'#161032');rect(a+7,yy,14,69,col+'35');
 for(let k=0;k<4;k++){x.strokeStyle=col;x.lineWidth=1.6;x.strokeRect(a+10,yy+6+k*15,8,8);rect(a+12,yy+8+k*15,2+k,3,col)}
 }}
}
function city(){
 seed=96;
 const sky=x.createLinearGradient(0,-350,0,155);
 ['#070721','#130f3a','#32155b','#982b85','#fa6493'].forEach((v,i)=>sky.addColorStop(i/4,v));
 rect(-2400,-650,4800,1450,sky);radial(0,-8,374,'#fb2793b3');radial(-435,-20,525,'#264fff77');
 for(let i=0;i<480;i++){let a=R()*1580-1080,b=R()*440-360;rect(a,b,R()*1.65,.6+R(),'#ffceff9b')}
 const sun=x.createLinearGradient(0,-164,0,107);
 sun.addColorStop(0,'#fff1b2');sun.addColorStop(.27,'#ff9784');sun.addColorStop(.62,'#ff3f90');sun.addColorStop(1,'#b20afb');
 radial(0,-28,219,'#ff3d8be6');
 x.save();x.beginPath();x.arc(0,-32,130,0,7);x.clip();rect(-133,-165,266,106,sun);
 for(let j=0,b=-60;b<104;j++){let d=12-j*.46;rect(-132,b,264,d,sun);b+=d+1+j*.48}
 x.restore();
 for(let j=0;j<4;j++){
 x.lineWidth=j===0?.95:.5;x.strokeStyle=['#ff8fb982','#f385df66','#d1e9ff57','#d1e9ff33'][j];x.beginPath();x.arc(0,-32,[145,148,181,227][j],-3.1,1.16);x.stroke()
 }
 for(let j=0;j<74;j++){let a=R()*1100-700,b=R()*271-196;rect(a,b,R()*100+4,R()*1.8,'#ff83c529')}
 for(let l=0;l<4;l++){
 let a=-1250;
 while(a<900){let b=(9+l*5+R()*(19+l*13)),distance=Math.abs(a+b*.5);
 const y=139+l*7-((22+R()*69)+l*13+Math.min(215,distance*(.28+R()*.72)))*(1-.12*l)+l*16;
 if(distance>l*52+R()*31)tower(a,y,b,151+l*7,l);
 a+=b-.4}
 }
 // Paired towers and elevated tracks frame the central avenue.
 for(const side of [-1,1]){
 x.save();x.scale(side,1);const z=side===1?0:49;
 tower(174,-94+z,50,168,2);tower(181,-124+z,36,-93+z,2);
 tower(255,-179+z,69,170,3);tower(264,-201+z,42,-177+z,3);tower(310,-70+z,49,170,3);
 tower(123,-12+z,27,159,2);tower(381,-240,88,176,3);
 line(277,-200+z,277,-257+z,'#b4eaff',1);radial(277,-257+z,11,'#f452aa');
 const a=side===1?'#64eaff':'#ff4798';
 for(let j=0;j<3;j++)rect(260+j*4,-155+z,2,70+j*12,a);
 for(let j=0;j<6;j++){line(0,140+j*1.2,630,42+j*7,'#100929',3)}
 for(let j=0;j<2;j++)line(0,140+j*5,630,42+j*34,j?'#cb45fd':a,1.35);
 for(let j=0;j<7;j++){const u=88*Math.pow(1.36,j);line(u,145-u*.099,u,185,'#100929',u*.035)}
 x.restore()
 }
 radial(0,146,161,'#ff467470');rect(-2200,162,4400,650,'#0c0924');
}
// A projected orbit passes in front of the sun and drops behind it on the far side.
function orbit(t){
 const a=ox+dx,b=oy+dy-s*32,angle=-.34+Math.sin(t*.00043)*.08+dx*.012;
 g.save();g.translate(a,b);g.rotate(angle);g.scale(s,s);
 const glow=g.createLinearGradient(-203,0,203,0);
 ['#52e8ff','#a8ffff','#fff9d8','#ff90ea','#ff3885'].forEach((v,k)=>glow.addColorStop(k*.25,v));
 const project=(q,r)=>{
  const z=110*Math.sin(q),f=530/(530-z);
  return [r*Math.cos(q)*f,(38+dy)*Math.sin(q)*f,f]
 };
 g.globalCompositeOperation='lighter';
 for(const [rad,weight] of [[213,.6],[202,1.8],[198,.7],[188,.55]]){
  g.beginPath();
  for(let j=-45;j<=205;j++){
   let q=Math.PI*j/160;const [u,v]=project(q,rad);
   if(Math.sin(q)<0&&u*u+v*v<130*130)g.moveTo(u,v);else g.lineTo(u,v)
  }
  g.lineWidth=weight;g.strokeStyle=glow;g.globalAlpha=weight>1?.92:.54;g.stroke();
 }
 for(let j=0;j<95;j++){
  const q=t*.00034+j*2.391,[u,v,f]=project(q,192+(j*19)%31);
  if(Math.sin(q)<0&&u*u+v*v<16900)continue;
  const size=j%23===0?4.3*f:1.2*f;
  g.fillStyle=j%2?'#ffacd2':'#8cffff';g.globalAlpha=.8;
  g.beginPath();g.arc(u,v,size,0,Math.PI*2);g.fill();
  if(size>2){g.globalAlpha=.46;g.fillRect(u-size*4,v-.65,size*8,1.3);g.fillRect(u-.6,v-size*2,.9,size*4)}
 }
 g.restore();
}
function lake(t){
 const y0=Math.round(oy+158*s+dy),height=h-y0;
 if(height<=1)return;
 g.save();
 for(let k=0;k<height;k+=1.5){
  const d=k/height,sw=Math.sin(k*.76+Math.sin(k*2.43)+t*.003);
  const wave=Math.sin(k*.3-t*.0024+dx*.11)+sw*.5+Math.sin(k*5.345+t*.0015)*.4;
  const shift=wave*(1+11*d);
  const ysrc=Math.max(0,Math.min(still.height-5,(y0+8-dy-k*1.94+wave*d*5)*r));
  g.drawImage(still,0,ysrc,still.width,4,-12+dx+shift,y0+k,w+24,1.9);
 }
 const tint=g.createLinearGradient(0,y0,0,h);
 tint.addColorStop(0,'#16094196');tint.addColorStop(.6,'#1a0d5277');tint.addColorStop(1,'#09051a');
 g.fillStyle=tint;g.fillRect(0,y0,w,height);
 g.globalCompositeOperation='lighter';
 for(let n=0;n<270;n++){
  const d=(n*137%271)/271,u=ox+Math.sin(n*13.64)*(20+d*113)*s;
  g.globalAlpha=(.25+.2*Math.sin(n*3.21+t*.003))*(1-d*.6);
  g.fillStyle=n%4?'#ff507f':'#ffb65b';g.fillRect(u+Math.sin(n+t*.002)*5,y0+d*height,1+12*d,1.1);
 }
 g.restore()
}
function paint(ms){
 if(!visible||document.querySelector('dialog[open]'))return;
 if(!reduce.matches)raf=requestAnimationFrame(paint);
 if(ms-last<42&&ms!==0)return;last=ms;
 dx+=(px-dx)*.055;dy+=(py-dy)*.055;
 g.setTransform(r,0,0,r,0,0);g.drawImage(still,-12+dx,-10+dy,w+24,h+20);
 orbit(ms);lake(ms);
 g.globalCompositeOperation='lighter';
 for(let j=0;j<98;j++){
  const a=((j*913.13+ms*.006)%w+w)%w,b=h-(ms*.011+j*125.38)%h;
  g.fillStyle=j%2?'#ff7ec5':'#8cefff';g.globalAlpha=.23+.24*Math.sin(ms*.0016+j);g.fillRect(a,b,j%8?1.2:3,1.6)
 }
 g.globalAlpha=1;g.globalCompositeOperation='source-over'
}
function reset(){w=c.clientWidth;h=c.clientHeight;r=Math.min(devicePixelRatio,1.7);c.width=w*r;c.height=h*r;still.width=(w+24)*r;still.height=(h+20)*r;
 let mobile=w<751;s=mobile?Math.min(h/721,w/527):h/569;ox=w*(mobile?.655:.74);oy=h*(mobile?.345:.49);x.setTransform(r*s,0,0,r*s,r*(ox+12),r*(oy+10));city();cancelAnimationFrame(raf);paint(0)}
c.addEventListener('pointermove',e=>{px=(e.offsetX/w-.5)*14;py=(e.offsetY/h-.5)*9});
new IntersectionObserver(([e])=>{visible=e.isIntersecting;cancelAnimationFrame(raf);if(visible)paint(0)}).observe(c);
addEventListener('resize',reset);document.querySelector('dialog').addEventListener('close',reset);reset()
})();

function addDepth(card){
 if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
 const pic=card.querySelector('.still');
 function shimmer(e){
  if(!pic.animate||reduceMotion()||pic.querySelector('.pulse'))return;
  const b=pic.getBoundingClientRect(),spot=document.createElement('span');
  spot.className='pulse';spot.style.left=(e.clientX-b.left)+'px';spot.style.top=(e.clientY-b.top)+'px';
  pic.append(spot);
  const pulse=spot.animate([
    {transform:'translate(-50%,-50%) scale(.04)',opacity:0},
    {transform:'translate(-50%,-50%) scale(.24)',opacity:.8,offset:.2},
    {transform:'translate(-50%,-50%) scale(1.5)',opacity:0}
  ],{duration:1150,easing:'cubic-bezier(.18,.63,.36,1)'});
  pulse.oncancel=pulse.onfinish=()=>spot.remove()
 }
 function reduceMotion(){return matchMedia('(prefers-reduced-motion: reduce)').matches}
 pic.addEventListener('pointerenter',shimmer);
 pic.addEventListener('pointerdown',shimmer);
 card.addEventListener('pointermove',e=>{
  if(e.pointerType==='touch')return;
  const b=card.getBoundingClientRect(),u=(e.clientX-b.x)/b.width,v=(e.clientY-b.y)/b.height;
  card.style.setProperty('--rx',((.5-v)*9)+'deg');card.style.setProperty('--ry',((u-.5)*11)+'deg');
  card.style.setProperty('--u',u*100+'%');card.style.setProperty('--v',v*100+'%')
 });
 card.addEventListener('pointerleave',()=>{for(const key of ['--rx','--ry','--u','--v'])card.style.removeProperty(key)})
}

// Perspective wave field. Pointer impulses travel in the surface plane as damped rings.
(()=>{
 const canvas=document.getElementById('sea'),ctx=canvas.getContext('2d'),panel=document.querySelector('dialog');
 const reduce=matchMedia('(prefers-reduced-motion: reduce)'),waves=[];
 let w,h,raf,last=-100,scroll=scrollY,velocity=0,cursor=0,time=0;
 function draw(ms){
  if(!reduce.matches)raf=requestAnimationFrame(draw);
  if(ms-last<40||panel.open||document.hidden)return;
  last=ms;time=reduce.matches?0:ms*.00064;
  const delta=scrollY-scroll;scroll=scrollY;velocity=.88*velocity+.12*Math.min(65,Math.abs(delta));
  ctx.clearRect(0,0,w,h);
  const rows=w<650?28:37,cols=w<650?42:76,step=w/cols;
  ctx.lineWidth=.8;
  for(let j=0;j<rows;j++){
   const d=(j+.8)/rows,depth=d*d,plane=depth*h*1.34-h*.11;
   const strength=9+depth*24+velocity*.57;
   const fade=Math.sin(Math.PI*d);
   ctx.beginPath();
   const phase=3*d+time+scroll*.004;
   for(let i=0;i<=cols;i++){
    const u=i/cols,z=u*8;
    const y=plane+strength*(Math.sin(z+phase)+.65*Math.sin(1.86*z-2*time+7*d-scroll*.002)+.35*Math.cos(3*z+11*d+time));
    const x=i*step;
    ctx.lineTo(x,y);
    if((i+j)%4===0){ctx.fillStyle='rgba(130,199,255,'+fade*.36+')';ctx.fillRect(x,y,1.45,1.45)}
   }
   ctx.strokeStyle='hsla('+(187+d*122)+',95%,68%,'+fade*(.16+.0025*velocity)+')';ctx.stroke()
  }
  for(let i=waves.length-1;i>=0;i--){
   const q=waves[i],dt=(ms-q.start)/1520;
   if(dt>=1){waves.splice(i,1);continue}
   for(let k=0;k<4;k++){
    const radius=(1-(1-dt)**2)*175-13*k;
    if(radius<=0)continue;
    ctx.beginPath();ctx.ellipse(q.x,q.y+q.scroll-scroll,radius,radius*.48,0,0,Math.PI*2);
    ctx.strokeStyle='hsla('+(188+32*k)+',100%,75%,'+(.57*(1-dt)**2)+')';ctx.stroke()
   }
  }
 }
 function ripple(x,y,force=false){
  const now=performance.now();
  if(reduce.matches||panel.open||(!force&&now-cursor<155))return;
  cursor=now;waves.push({x,y,start:now,scroll:scrollY});if(waves.length>8)waves.shift()
 }
 addEventListener('pointermove',e=>ripple(e.clientX,e.clientY),{passive:true});
 addEventListener('pointerdown',e=>ripple(e.clientX,e.clientY,true),{passive:true});
 addEventListener('scroll',()=>{if(Math.abs(scrollY-scroll)>4)ripple(w*(.5+.4*Math.sin(scrollY*.002)),h*.54)},{passive:true});
 function resize(){
  cancelAnimationFrame(raf);const r=Math.min(devicePixelRatio,1.5);
  w=canvas.clientWidth;h=canvas.clientHeight;canvas.width=w*r;canvas.height=h*r;ctx.scale(r,r);last=-100;draw(0)
 }
 reduce.addEventListener('change',resize);addEventListener('resize',resize);resize()
})();
