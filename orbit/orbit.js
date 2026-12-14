// Sidereal periods in years, JPL https://ssd.jpl.nasa.gov/planets/phys_par.html
const planets=[
 ['水星','Mercury',.2408467,3.6,'#c9b5ab',1.85],['金星','Venus',.61519726,5.7,'#ffbd6b',4.3],
 ['地球','Earth',1.0000174,6.8,'#46adff',.55],['火星','Mars',1.8808476,5.2,'#f16d44',2.85],
 ['木星','Jupiter',11.862615,14.8,'#efad83',5.35],['土星','Saturn',29.447498,12,'#f5d79b',.41],
 ['天王星','Uranus',84.016846,9.3,'#65edde',3.55],['海王星','Neptune',164.79132,9.1,'#537aff',2.05]
];
const $=s=>document.querySelector(s),c=$('canvas'),ctx=c.getContext('2d'),tau=2*Math.PI;
let seed=43;function rand(){seed=seed*16807%2147483647;return seed/2147483647}
let sky=Array.from({length:650},()=>[rand(),rand(),rand()]),belt=Array.from({length:480},()=>[rand()*tau,.538+rand()*.046,rand()]);
let w,h,ratio,points=[],days=0,az=0,tilt=.56,selected=2,drag=null,prev=0,playing=!matchMedia('(prefers-reduced-motion:reduce)').matches;
function resize(){w=c.clientWidth;h=c.clientHeight;ratio=Math.min(devicePixelRatio,2);c.width=w*ratio;c.height=h*ratio;ctx.setTransform(ratio,0,0,ratio,0,0);render()}
function pick(i){selected=i;const p=planets[i];$('#name').textContent=p[0];$('#en').textContent=p[1].toUpperCase();$('#period').textContent='公转周期约 '+(i<4?Math.round(365.25*p[2]*10)/10+' 天':p[2].toFixed(2)+' 年');[...$('nav').children].forEach((b,k)=>b.setAttribute('aria-pressed',k===i));render()}
planets.forEach(([n],i)=>{const b=document.createElement('button');b.textContent=n;b.onclick=()=>pick(i);$('nav').append(b)});
function disc(x,y,r,fill){ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.fillStyle=fill;ctx.fill()}
function glow(x,y,r,clr){let g=ctx.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,clr);g.addColorStop(1,clr.slice(0,7)+'00');disc(x,y,r,g)}
function ball({x,y,r,i}){
 const color=planets[i][4],ux=w/2-x,uy=h/2-y,l=Math.max(1,Math.hypot(ux,uy));
 ctx.save();ctx.translate(x,y);glow(0,0,2.2*r,color+'55');
 function rings(start){ctx.save();ctx.rotate(-.27);for(const [a,b] of [[1.53,.17],[1.87,.23],[2.19,.07]]){ctx.beginPath();ctx.ellipse(0,0,r*a,r*a*.29,0,start,start+Math.PI);ctx.strokeStyle='#f6dfb7bb';ctx.lineWidth=r*b;ctx.stroke()}ctx.restore()}
 if(i===5)rings(Math.PI);
 ctx.save();disc(0,0,r,color);ctx.clip();ctx.rotate(.18);
 if(i===4||i===5){for(let k=-9;k<10;k+=2){ctx.fillStyle=k%3?'#ffe5c777':'#71302070';ctx.fillRect(-r,k*r/10,r*2,r*.14)}}
 if(i===2){ctx.fillStyle='#56daaa';for(const [a,b,s] of [[-.3,-.4,.48],[.4,.36,.31],[-.05,0,.23]])disc(a*r,b*r,s*r,'#85d794')}
 ctx.restore();const g=ctx.createRadialGradient(ux/l*r*.66,uy/l*r*.66,0,0,0,r*1.16);g.addColorStop(0,'#fff8');g.addColorStop(.34,'#ffffff00');g.addColorStop(.86,'#020514c5');g.addColorStop(1,'#000');disc(0,0,r,g);
 if(i===5)rings(0);
 if(i===selected){ctx.beginPath();ctx.arc(0,0,r+6,0,tau);ctx.strokeStyle='#92ffe9';ctx.lineWidth=1.5;ctx.stroke();ctx.font='bold 13px sans-serif';ctx.textAlign='center';ctx.fillStyle='#b2fff0';ctx.fillText(planets[i][0],0,-r-13)}
 ctx.restore()
}
function render(){
 if(!w||!h)return;
 ctx.clearRect(0,0,w,h);
 sky.forEach(([a,b,k])=>{ctx.fillStyle='rgba(206,229,255,'+(.23+k*.64)+')';ctx.fillRect(a*w,b*h,k*k*1.6+.25,k*k*1.6+.25)});
 const cx=w/2,cy=h/2+Math.min(16,h*.04),s=Math.min(w*.437,h*.65)*$('input').value/100,k=Math.max(.69,Math.min(1.48,s/210)),f=Math.sin(tilt);
 const project=(a,t)=>({x:cx+s*t*Math.cos(a+az),y:cy+s*t*Math.sin(a+az)*f,z:Math.sin(a+az)*t});
 for(let [a,t,v] of belt){let {x,y}=project(a+days*.0037,t);ctx.fillStyle='#c4ae9877';ctx.fillRect(x,y,v+0.4,v+0.4)}
 points=planets.map((p,i)=>{
 const t=[.16,.255,.35,.459,.62,.765,.89,1][i],a=p[5]+days/(365.25*p[2])*tau;
 ctx.beginPath();ctx.ellipse(cx,cy,t*s,t*s*f,0,0,tau);ctx.strokeStyle=i===selected?'#70f9e58a':'#9fc8fd44';ctx.lineWidth=i===selected?1.5:.82;ctx.stroke();
 return {...project(a,t),i,r:p[3]*k}
 }).sort((a,b)=>a.z-b.z);
 points.filter(p=>p.z<0).forEach(ball);
 glow(cx,cy,76*k,'#ff6600a0');glow(cx,cy,34*k,'#ffbf3bff');
 const sun=ctx.createRadialGradient(cx-4,cy-4,0,cx,cy,16*k);sun.addColorStop(0,'#fffed3');sun.addColorStop(.78,'#ffda73');sun.addColorStop(1,'#ff8924');disc(cx,cy,15*k,sun);
 points.filter(p=>p.z>=0).forEach(ball);
 const clock='已模拟 '+Math.floor(days).toLocaleString('zh-CN')+' 天';if($('#day').textContent!==clock)$('#day').textContent=clock;
}
function tick(t){if(playing){if(prev)days+=Math.min(.06,(t-prev)/1000)*Number($('select').value);render()}prev=t;requestAnimationFrame(tick)}
function toggle(){playing=!playing;$('#toggle').textContent=playing?'暂停':'继续'}
$('#toggle').onclick=toggle;$('#toggle').textContent=playing?'暂停':'继续';
$('#reset').onclick=()=>{days=az=0;tilt=.56;$('input').value=100;$('select').value=12;pick(2)};
$('input').oninput=render;
c.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,a:az,t:tilt};c.setPointerCapture(e.pointerId)};
c.onpointermove=e=>{if(!drag)return;az=drag.a+(e.clientX-drag.x)/120;tilt=Math.max(.15,Math.min(1.55,drag.t+(e.clientY-drag.y)/160));render()};
c.onpointerup=e=>{if(!drag)return;if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<7){let rect=c.getBoundingClientRect(),near=points.map(p=>[Math.hypot(e.clientX-rect.left-p.x,e.clientY-rect.top-p.y)-p.r,p.i]).sort((a,b)=>a[0]-b[0])[0];if(near&&near[0]<14)pick(near[1])}drag=null};
c.onpointercancel=()=>drag=null;
new ResizeObserver(resize).observe(c);resize();pick(2);requestAnimationFrame(tick);
