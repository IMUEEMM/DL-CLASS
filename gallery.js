const $=s=>document.querySelector(s), works=$('#works'),panel=$('dialog'),stage=$('#stage');
let last,ownHash=false,prevFocus;
const number=n=>String(n).padStart(2,'0');
function insignia(n){
 const flower=n>=3;
 const [dark,mid,light]=[['#a35808','#ffc338','#fff8c1'],['#53689a','#bbd4fc','#fff'],['#83381c','#eb864c','#ffe3be']][n]||['#9c062c','#ff283d','#ff9a7e'];
 const id='enamel'+n,metal='url(#'+id+')';
 const paint='<defs><linearGradient id="'+id+'" x2="1" y2=".26">'+[dark,mid,light,mid,dark,mid,light].map((c,k)=>'<stop offset="'+k/6+'" stop-color="'+c+'"/>').join('')+'</linearGradient></defs>';
 const petals=Array.from({length:6},(_,j)=>'<ellipse transform="rotate('+j*60+' 32 32)" cx="32" cy="18" rx="12.5" ry="15" fill="#ff304a"/><ellipse transform="rotate('+j*60+' 32 32)" cx="30" cy="11" rx="6" ry="3" fill="#ff807b"/>').join('');
 const design=flower?petals+'<circle cx="32" cy="32" r="11" fill="#ce1e30"/><circle cx="32" cy="31" r="9" fill="#ffce44"/><circle cx="30" cy="28" r="4" fill="#fff7b2"/>':
 '<path d="M17 13H5Q5 34 24 35M47 13H59Q59 34 40 35" fill="none" stroke="'+metal+'" stroke-width="5"/><path fill="'+metal+'" d="M13 6H51Q51 33 36 39V44Q36 49 46 50V54H18V50Q28 49 28 44V39Q13 33 13 6ZM15 55H49V61H15Z"/><path d="M12 6H52M19 50H45" stroke="'+light+'" stroke-width="2.4"/><path fill="'+dark+'" d="M32 13l3 6 7 1-5 5 1 7-6-3-6 3 1-7-5-5 7-1Z"/>';
 return '<svg aria-hidden="true" class="emblem" viewBox="0 0 64 64">'+paint+design+'</svg>'
}
function prizes(){
 const order=['冠军','亚军','季军','优秀奖'];
 const group=items.filter(i=>i.award).sort((a,b)=>order.indexOf(a.award)-order.indexOf(b.award));
 const byId=['soft','lotus','time','roster','quit','tune'];
 const top=group.filter(i=>i.award!=='优秀奖'),honors=group.filter(i=>i.award==='优秀奖').sort((a,b)=>byId.indexOf(a.id)-byId.indexOf(b.id));
 for(const [n,it] of [...top,...honors].entries()){
 const b=document.createElement('button');b.className='work '+(n<3?'medal rank'+n:'honor');
 b.innerHTML='<div class="ticket"><span>'+insignia(n)+it.award+'</span><small>↗</small></div><div class="still"><img alt=""></div><div class="meta"><strong></strong><small></small></div>';
 b.querySelector('img').src=it.cover;b.querySelector('strong').textContent=it.title;
 b.querySelector('.meta small').textContent=it.by;
 addDepth(b);b.onclick=()=>openWork(it.id+'-photos');$('#awards').append(b)
 }
 $('.catalog h2 span').textContent=items.length
}
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
let moving=!reduced.matches;
const near=new IntersectionObserver(entries=>{
 for(const {target:v,isIntersecting} of entries){
  if(!v.isConnected||!isIntersecting||v.hasAttribute('src'))continue;
  v.src=v.preview;near.unobserve(v)
 }
},{rootMargin:'240px 0px'});
const inView=new Set();
const visibleVideos=new IntersectionObserver(entries=>{
 for(const e of entries){
  const v=e.target;
  if(e.isIntersecting&&e.intersectionRatio>=.18&&v.isConnected)inView.add(v);
  else{inView.delete(v);v.pause()}
 }
 play()
},{threshold:[0,.18]});
function play(){
 for(const v of inView){
  if(moving&&!panel.open&&!document.hidden&&v.isConnected){
   if(!v.hasAttribute('src'))v.src=v.preview;
   if(v.paused)v.play().catch(()=>{})
  }else v.pause()
 }
}
function previewControls(){
 const b=$('#rolling');b.textContent=moving?'Ⅱ　暂停预览':'▷　播放预览';b.setAttribute('aria-pressed',String(moving));play()
}
$('#rolling').onclick=()=>{moving=!moving;previewControls()};
previewControls();
panel.addEventListener('close',play);document.addEventListener('visibilitychange',play);
$('#locate').onclick=()=>search($('#tools').hidden);
function details(i){return i.genre+(i.id==='zhuoyue'?'，':'　')+i.intro}
function render(){
 const query=$('#search').value.trim().toLowerCase().split(/\s+/);
 near.disconnect();visibleVideos.disconnect();inView.clear();
 for(const v of works.querySelectorAll('video')){v.pause();v.removeAttribute('src');v.load()}
 works.replaceChildren();
 for(const [n,item] of items.entries()){
  if(!query.every(k=>[item.title,item.by,item.genre,item.award,item.intro].join(' ').toLowerCase().includes(k)))continue;
  const b=document.createElement('button');b.className='work';
  const mobileGame=item.keyboard&&matchMedia('(pointer:coarse)').matches;
  const action=mobileGame||item.type==='photos'?'观看演示':item.badge==='主题演示'?'体验示例':item.badge==='实录对比'?'查看对比':'进入作品';
  b.innerHTML='<div class="ticket"><span><b>'+number(n+1)+'</b><i></i></span><small>'+action+' ↗</small></div><div class="still"><video muted loop playsinline preload="metadata" aria-hidden="true"></video><div class="signal"></div></div><div class="meta"><strong></strong><small></small><p></p></div>';
  b.querySelector('i').textContent=item.id==='zhuoyue'?'校园漫游':item.genre;
  b.querySelector('strong').textContent=item.title;
  b.querySelector('.meta small').textContent=item.by;
  b.querySelector('p').textContent=item.id==='zhuoyue'?details(item):item.intro;
  const v=b.querySelector('video');v.muted=true;v.defaultMuted=true;v.disablePictureInPicture=true;v.preview=item.clip;
  v.onloadeddata=()=>v.parentNode.classList.add('ready');
  v.ontimeupdate=()=>{if(v.duration)v.nextElementSibling.style.width=(v.currentTime*100/v.duration)+'%'};
  v.onerror=()=>{if(v.isConnected&&v.hasAttribute('src'))v.parentNode.classList.add('failed')};
  b.onclick=()=>openWork(item.id+(mobileGame?'-video':''));
  addDepth(b);works.append(b);near.observe(v);visibleVideos.observe(v)
 }
 $('#empty').hidden=!!works.childElementCount;
 $('.catalog h2 span').textContent=works.childElementCount
}
$('#search').oninput=render;
function search(on){$('#tools').hidden=!on;$('#find').setAttribute('aria-expanded',on);if(on){$('#search').focus({preventScroll:true});$('#tools').scrollIntoView({block:'start'})}else{$('#search').value='';render();$('#find').focus({preventScroll:true})}}
$('#find').onclick=()=>search($('#tools').hidden);$('#clear').onclick=()=>search(false);
$('#search').onkeydown=e=>{if(e.key==='Escape')search(false)};
function album(item){
 const root=document.createElement('div'),photo=new Image(),strip=document.createElement('div'),count=document.createElement('output');
 root.className='album';strip.className='strip';root.append(photo,strip);if(item.photos.length<2){strip.hidden=true;photo.style.cursor='default'}stage.append(root);
 let current=0,x=null;
 const change=n=>{current=(n+item.photos.length)%item.photos.length;photo.src=item.photos[current];photo.alt=item.title+' · 场景 '+(current+1);
  count.textContent=(current+1)+' / '+item.photos.length;
  [...strip.querySelectorAll('button')].forEach((b,i)=>b.setAttribute('aria-pressed',i===current))
 };
 item.photos.forEach((url,i)=>{let b=document.createElement('button'),im=new Image();im.src=url;im.alt='查看场景 '+(i+1);b.append(im);b.onclick=()=>change(i);strip.append(b)});
 strip.append(count);change(0);photo.draggable=false;photo.onpointerdown=e=>{x=e.clientX;photo.setPointerCapture(e.pointerId)};
 photo.onpointerup=e=>{if(x!==null)change(current+(Math.abs(e.clientX-x)>20?Math.sign(x-e.clientX):1));x=null};
 photo.onpointercancel=()=>x=null;
 panel.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();change(current+(e.key==='ArrowRight'?1:-1));strip.children[current].focus()}};
}
function openWork(id){
 prevFocus=document.activeElement;
 history.pushState(null,'','#'+id);ownHash=true;route()
}
function route(){
 panel.onkeydown=null;
 let id=location.hash.slice(1);let item=items.find(it=>it.id===id||it.clip&&it.id+'-video'===id||it.photos&&it.id+'-photos'===id),info=id==='about';
 if(!item&&!info){ownHash=false;if(panel.open)panel.close();stage.replaceChildren();return}
 stage.replaceChildren();$('#caption').replaceChildren();panel.classList.toggle('info',info);
 $('#heading').textContent=info?'关于展览':item.title;
 if(info){
 $('#caption').innerHTML='<p>2026年秋季深度学习课程项目展演<br>内蒙古大学电子信息工程学院　郭琪</p><p>这场展览收录了 '+items.length+' 件作品。沿雨中的教学楼走进展厅，穿过荷塘与湖区，再走向一幅浮雕、一张图纸和一座微型花园。</p><p>页首是获奖作品图集。下方的全部作品包含每一件获奖作品，保留互动和视频。下滑浏览视频墙，点击任意一件即可观看演示或进入互动。可随时暂停预览。图集支持左右滑动和方向键切换。标注「主题演示」的作品由展厅根据投稿制作。</p>';
 }else{
 last=item.id;
 const isMovie=item.type==='film'||id.endsWith('-video')||(item.type==='photos'&&item.clip&&id===item.id),media=document.createElement(isMovie?'video':'iframe');
 const isAlbum=!isMovie&&(item.type==='photos'||id.endsWith('-photos'));
 if(isAlbum){album(item)}else{
 if(isMovie){media.controls=true;media.playsInline=true;media.autoplay=true;media.poster=item.cover}
 else{media.title=item.title;media.allowFullscreen=true;media.setAttribute('sandbox',item.sandbox||'allow-scripts allow-pointer-lock');media.setAttribute('referrerpolicy','no-referrer')}
 if(!isMovie){
const loading=document.createElement('div');loading.className='loading';loading.textContent='正在打开'+item.title+'…';stage.append(loading);media.addEventListener('load',()=>loading.remove(),{once:true})}
media.src=isMovie&&item.clip?item.clip:item.src;stage.append(media)}
 const caption=$('#caption');
 caption.textContent=details(item);
 function switchTo(label,suffix){
   const sw=document.createElement('button');sw.textContent=label;sw.className='toggle';
   sw.onclick=()=>{history.replaceState(null,'','#'+item.id+suffix);route()};caption.prepend(sw);
 }
 if(item.type==='play'&&(isMovie||isAlbum))switchTo(item.id==='fireguard'?'图片检测':'开始试玩','');
 if(item.photos&&!isAlbum)switchTo('查看图集','-photos');
 if(item.clip&&!isMovie)switchTo('观看演示','-video');
 let auth=document.createElement('p');auth.textContent=[item.award,item.by,isMovie&&item.previewLabel,item.note].filter(Boolean).join('　/　');
 if(item.engine&&!isAlbum&&item.engine!=='offline'){
  const license=document.createElement('a');license.href=item.engine;license.target='_blank';license.rel='noopener noreferrer';license.textContent='Godot 引擎许可';auth.append(' · ',license);
 }
 if(item.id==='orbit'){
 const source=document.createElement('a');source.href='https://ssd.jpl.nasa.gov/planets/phys_par.html';source.target='_blank';source.rel='noopener noreferrer';source.textContent='NASA/JPL 行星参数';auth.append(' · ',source)
 }
 $('#caption').append(auth);
 $('#full').hidden=!stage.requestFullscreen&&!media.webkitEnterFullscreen
 }
 if(!panel.open)panel.showModal();play();panel.scrollTop=0;if(!info&&stage.querySelector('.album')&&item.photos.length>1)stage.querySelector('[aria-pressed=true]').focus({preventScroll:true});
}
function dismiss(){
 ownHash=false;history.replaceState(null,'',location.pathname+location.search);route()
 if(prevFocus)prevFocus.focus({preventScroll:true});
}
panel.oncancel=e=>{e.preventDefault();dismiss()};
panel.onclick=e=>{if(e.target===panel){const r=panel.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dismiss()}};
$('#close').onclick=dismiss;$('#info').onclick=()=>openWork('about');
$('#full').onclick=async()=>{try{if(stage.requestFullscreen)await stage.requestFullscreen();else stage.firstChild.webkitEnterFullscreen()}catch{stage.firstChild.focus()}};
$('#copy').onclick=async()=>{let b=$('#copy'),svg=b.innerHTML;try{await navigator.clipboard.writeText(location.href);b.textContent='已复制';b.disabled=true;setTimeout(()=>{b.innerHTML=svg;b.disabled=false},1300)}catch{prompt('复制作品链接',location.href)}};

prizes();render();addEventListener('hashchange',route);route();


