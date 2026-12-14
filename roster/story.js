
(function(){
'use strict';
/* ==================================================================
   0. 常量 / 剧情数据（后续章节在此扩展）
   ================================================================== */
/* 首尾闭环：第一章店长第一句台词 == 结局二「你成为新店长」的最后一句。
   结局二请直接复用本常量，逐字不要改动。 */
const FIRST_LINE = '新人，欢迎光临。夜班规矩三条：①4点后别开猫眼 ②货架上的东西别吃 ③——别问上一个店员去哪了。';
const W = 480, H = 270;                 // 离屏逻辑分辨率（硬采样放大 → 像素块）
/* 低理智时的「疯癫词典」：选项文字被替换，点击仍按原意执行 */
const MAD_MAP = {
  '记住了'            : '我从来没忘',
  '拒绝回答'          : '接受回答',      // 需求示例：拒绝 → 接受
  '上一个店员去哪了？' : '我就是他',
  '拒绝'              : '接受',
  '收下'              : '全都是我的',
  '别再看了'          : '再看一眼',
  '返回前厅'          : '回不去了',
  '去仓库拿过期牛奶'   : '别去仓库',
  '把过期牛奶递给她'   : '别给她',
  '说卖完了'          : '给她',
  '躲进厕所'          : '别躲了',
  '愣在原地'          : '站住别动',
  '反驳'              : '我也是假的',
  '沉默'              : '听她说',
  '后退'              : '再靠近点',
  '用铁锤砸镜'        : '砸碎她',
  /* 第三～五章（同组选项替换后互不重复） */
  '躲开人影'              : '抱住他',
  '开门'                  : '别开门',
  '不开门'                : '快开门',
  '把六块工牌举起来'       : '把工牌扔了',
  '转身跑'                : '站住别动',
  '别回头看镜子'           : '回头看她',
  '回头'                  : '别回头',
  '说自己叫爱无别'         : '说我不记得了',
  '说不记得了'             : '我叫爱无别',
  '躲开'                  : '迎上去',
  '登记名册'               : '撕了它',
  '撕毁名册'               : '签下去',
  '把自己的名字写在名册上' : '把她的名字擦掉'
};
/* 全部关键道具（第三～五章继续在此扩展） */
const ITEM_DB = {
  paperweight:{ name:'铜镇纸', desc:'铜的，沉得不像这家店该有的东西。压着一叠空白单据。' },
  hairpin:    { name:'发卡',   desc:'银的，齿断了一根。第 1 枚 / 共 3 枚。' },
  hammer:     { name:'铁锤',   desc:'柄上缠着旧胶布。镜面怕它。' },
  milk:       { name:'过期牛奶',desc:'日期被刮掉了。递给谁，谁就不说话。' },
  heart:      { name:'猪心',   desc:'冷藏柜最里层，还在渗水。' },
  badge:      { name:'刻名工牌',desc:'名字一栏，是空的。' },
  photo:      { name:'黑白照片',desc:'车祸现场，日期三天前。背面有字。' },
  note:       { name:'猫眼纸条',desc:'「你已经死了，这里是地狱便利店。」背面还有一行小字。' }
};
/* ==================================================================
   1. 状态
   ================================================================== */
const state = {
  started : false,
  chapter : 1,
  scene   : 'front',        // 'front' | 'stock' | 'basement' | 'toilet'
  sanity  : 100,
  inv     : [],             // [{id,count}]，最多 8 格
  selected: -1,
  badgeNames : [],          // 已获得的刻名工牌名字（最多 6）
  flags   : { askDone:false, noteRead:false, plaqueStares:0, gotPaperweight:false, gotHairpin:false, ended:false, fridgeSeen:false },
  /* 第二章状态机 */
  ch2 : {
    enabled:false,
    grandma:'idle',         // idle | waiting（在场/去拿牛奶）| done
    faceless:'idle',        // idle | done
    mirror:'idle',          // idle | broken
    milkPending:false,
    gotMilk:false, gotHeart:false, gotHammer:false, gotPhoto:false,
    rotten:false,           // 拒绝冥币 / 点错 → 腐烂内脏视觉层
    toiletDone:false, nameCleared:false, ended:false,
    crackAt:-1              // 镜面碎裂动画起始时间
  },
  busy    : false,          // 对话播放中
  choosing: false,          // 选项等待中
  lines   : [], li:0, onDone:null,
  typing  : false, tokens:[], ti:0, curMode:-1, nextAt:0,
  hover   : null,
  choiceTimer:null,
  t       : 0,
  /* 第三章：红光偏室 */
  ch3 : { enabled:false, phase:'idle', usedHairpin:false, killed:false,
          hairpin2:false, ended:false, mistAt:-1 },
  /* 第四章：名册真相 */
  ch4 : { enabled:false, register:false, truthDone:false, plaquesTurned:false, ended:false },
  /* 第五章：4:00 敲门 */
  ch5 : { enabled:false, door:'idle', resolve:0, phase:0, gotNote:false,
          faces:false, clerkOut:false, final:false },
  ending  : null,            // 1 登记 / 2 撕毁 / 3 真结局
  /* 交互运行时 */
  urgent  : null,
  visited : new Set(),
  tapFlash: null,
  rantTimer:null,
  subTimer:null,
  truthTimer:null
};
/* ==================================================================
   2. DOM
   ================================================================== */
const $ = id => document.getElementById(id);
const wrap=$('sceneWrap'), cv=$('scene'), ctx=cv.getContext('2d',{alpha:false});
const off=document.createElement('canvas'); off.width=W; off.height=H;
const o=off.getContext('2d'); o.imageSmoothingEnabled=false;
const sanNum=$('sanNum'), sanWrap=$('sanWrap'), sanBar=$('sanBar'),
      flash=$('flash'), toast=$('toast'), hotLabel=$('hotLabel'),
      dialog=$('dialog'), speaker=$('speaker'), textEl=$('text'), cont=$('cont'),
      choicesEl=$('choices'), timerRow=$('timerRow'), timerFill=$('timerFill'), timerNum=$('timerNum'),
      invEl=$('inv'), itemInfo=$('itemInfo'), invLabel=$('invLabel'),
      titleEl=$('title'), helpEl=$('help'), endEl=$('chapterEnd'), backBtn=$('backBtn'),
      chapEl=$('chap'), badgeCountEl=$('badgeCount'), clockEl=$('clock'),
      endTitle=$('endTitle'), endSub=$('endSub'), endWhisper=$('endWhisper'), endBtns=$('endBtns'),
      nameClearEl=$('nameClear'), ncGrid=$('ncGrid'), ncLog=$('ncLog'), ncGo=$('ncGo'),
      photoCardEl=$('photoCard'), photoCv=$('photoCv'), photoBack=$('photoBack'),
      photoFlip=$('photoFlip'), photoTake=$('photoTake'),
      urgentHint=$('urgentHint'), rippleLayer=$('rippleLayer'),
      registerCardEl=$('registerCard'), regNames=$('regNames'), regBlank=$('regBlank'),
      regPin=$('regPin'), regTake=$('regTake'), regGo=$('regGo'), regWhisper=$('regWhisper'),
      truthCardEl=$('truthCard'), truthNo=$('truthNo'), truthText=$('truthText'), truthFill=$('truthFill'),
      plaqueFlipEl=$('plaqueFlip'), pfRow=$('pfRow'), pfGo=$('pfGo'), pfHead=$('pfHead'), pfWhisper=$('pfWhisper'),
      peepNoteEl=$('peepNote'), noteFront=$('noteFront'), noteBack=$('noteBack'),
      noteFlip=$('noteFlip'), noteTake=$('noteTake'), noteWhisper=$('noteWhisper'),
      finalChoiceEl=$('finalChoice'), fcBtns=$('fcBtns'), fcWhisper=$('fcWhisper'), fcSub=$('fcSub'),
      endingCardEl=$('endingCard'), edTag=$('edTag'), edSpeaker=$('edSpeaker'), edText=$('edText'),
      edFill=$('edFill'), edBtns=$('edBtns');
let cw=0, ch=0, dpr=1, scale=1, ox=0, oy=0;
/* ==================================================================
   3. 自适应尺寸
   ================================================================== */
function resize(){
  const r=wrap.getBoundingClientRect();
  cw=Math.max(1,r.width); ch=Math.max(1,r.height);
  dpr=Math.min(window.devicePixelRatio||1,2);
  cv.width=Math.round(cw*dpr); cv.height=Math.round(ch*dpr);
  cv.style.width=cw+'px'; cv.style.height=ch+'px';
  /* 竖屏稍微放大并裁掉左右 8% 边缘，让手机画面更饱满（所有热点中心仍在可见区） */
  const portrait = ch > cw*1.15;
  scale = Math.min(cw/W,ch/H) * (portrait?1.08:1);
  ox=(cw-W*scale)/2; oy=(ch-H*scale)/2;
}
window.addEventListener('resize',resize);
window.addEventListener('orientationchange',()=>setTimeout(resize,120));
/* ==================================================================
   4. 像素绘制工具（全部画在离屏 o 上）
   ================================================================== */
function R(x,y,w,h,c){ o.fillStyle=c; o.fillRect(Math.round(x),Math.round(y),Math.ceil(w),Math.ceil(h)); }
function glow(x,y,r,c0,c1){
  const g=o.createRadialGradient(x,y,0,x,y,r);
  g.addColorStop(0,c0); g.addColorStop(1,c1); o.fillStyle=g; o.fillRect(x-r,y-r,r*2,r*2);
}
function lampFlicker(t){
  let v=0.93+0.055*Math.sin(t*7.1)+0.025*Math.sin(t*27.3);
  const p=(t*1000)%9100;
  if(p<70 || (p>4100&&p<4155) || (p>7230&&p<7260)) v*=0.14;
  return v;
}
/* 像素虚线框：热点高亮 */
function dashRect(x,y,w,h,c){
  const s=5;
  for(let i=0;i<w;i+=s*2){ R(x+i,y,Math.min(s,w-i),2,c); R(x+i,y+h-2,Math.min(s,w-i),2,c); }
  for(let j=0;j<h;j+=s*2){ R(x,y+j,2,Math.min(s,h-j),c); R(x+w-2,y+j,2,Math.min(s,h-j),c); }
}
/* 雨丝 */
const rain=[];
for(let i=0;i<150;i++) rain.push({x:Math.random()*W,y:Math.random()*H,l:5+Math.random()*11,s:2.4+Math.random()*3.4,a:.12+Math.random()*.3});
const dust=[];
for(let i=0;i<34;i++) dust.push({x:Math.random()*W,y:Math.random()*H,s:.12+Math.random()*.25,p:Math.random()*6.28});
/* ---------- 场景 A：雨夜便利店前厅 ---------- */
function drawFront(t){
  const fl=lampFlicker(t);
  /* 墙 / 天花板 / 地 */
  R(0,0,W,H,'#0a110e');
  R(0,24,W,152,'#132019');
  R(0,0,W,24,'#0a100d');
  R(0,176,W,94,'#0e1714');
  /* 墙裙 */
  R(0,168,W,8,'#1a2a21');
  /* 地砖（透视线 + 湿反光） */
  for(let i=0;i<9;i++){
    const y=180+i*11, a=Math.max(0,.20-i*.02);
    o.fillStyle='rgba(120,160,140,'+a+')'; o.fillRect(0,y,W,1);
  }
  for(let i=-2;i<14;i++){
    const bx=W/2+(i-5)*58;
    o.strokeStyle='rgba(110,150,130,.10)'; o.lineWidth=1;
    o.beginPath(); o.moveTo(W/2+(i-5)*9,176); o.lineTo(bx,H); o.stroke();
  }
  /* 灯光倒影（湿地板） */
  o.fillStyle='rgba(210,235,215,'+(0.055*fl)+')';
  o.fillRect(60,180,140,90); o.fillRect(280,180,140,90);
  /* 惨白荧光灯 + 光晕 */
  glow(130,16,190,'rgba(224,240,224,'+(0.19*fl)+')','rgba(224,240,224,0)');
  glow(350,16,190,'rgba(224,240,224,'+(0.16*fl)+')','rgba(224,240,224,0)');
  function tube(x,w){ R(x,7,w,9,'#1b2a22'); R(x+2,9,w-4,5,fl>.4?'#e8f2e6':'#4a5b50'); R(x+2,9,w-4,1,'#ffffff'); }
  tube(58,144); tube(278,144);
  /* 灯下的锥光 */
  o.fillStyle='rgba(226,242,228,'+(0.035*fl)+')';
  o.beginPath();o.moveTo(58,16);o.lineTo(202,16);o.lineTo(258,176);o.lineTo(0,176);o.closePath();o.fill();
  o.beginPath();o.moveTo(278,16);o.lineTo(422,16);o.lineTo(480,176);o.lineTo(222,176);o.closePath();o.fill();
  /* 左侧雨夜玻璃窗 + 玻璃门 */
  R(10,36,116,140,'#060c15');
  /* 窗外楼影与霓虹 */
  R(14,86,20,90,'#0b1520'); R(36,70,16,106,'#0a121c'); R(54,96,26,80,'#0c1722'); R(84,78,18,98,'#09121b');
  glow(30,102,26,'rgba(190,60,60,.20)','rgba(190,60,60,0)');
  glow(96,112,30,'rgba(50,150,170,.18)','rgba(50,150,170,0)');
  R(22,96,3,3,'#6a2a2a'); R(92,104,3,3,'#2e6a72');
  /* 雨（裁剪在窗内） */
  o.save(); o.beginPath(); o.rect(10,36,116,140); o.clip();
  o.lineWidth=1;
  for(const p of rain){
    p.y+=p.s; if(p.y>H+20){p.y=-20;p.x=Math.random()*W;}
    o.strokeStyle='rgba(168,198,214,'+p.a+')';
    o.beginPath(); o.moveTo(p.x,p.y); o.lineTo(p.x-1.5,p.y+p.l); o.stroke();
  }
  /* 玻璃水痕 */
  for(let i=0;i<9;i++){
    const x=14+i*13, y=(t*9+i*23)%150;
    o.fillStyle='rgba(190,220,225,.055)'; o.fillRect(x,36+y,1,16+((i*7)%20));
  }
  o.restore();
  /* 窗框 / 反光 */
  R(10,36,116,3,'#26382e'); R(10,173,116,3,'#1d2b23');
  R(10,36,3,140,'#26382e'); R(123,36,3,140,'#26382e');
  R(66,36,2,140,'#1c2a22'); R(10,104,116,2,'#1c2a22');
  o.fillStyle='rgba(226,242,228,.045)';
  o.beginPath();o.moveTo(16,38);o.lineTo(40,38);o.lineTo(20,172);o.lineTo(12,172);o.closePath();o.fill();
  /* 24H 霓虹 */
  R(78,46,38,13,'#101d1c');
  o.fillStyle='#d2504a'; o.font='bold 9px monospace'; o.fillText('24H',82,56);
  glow(97,52,22,'rgba(210,70,60,'+(0.16+0.05*Math.sin(t*3))+')','rgba(210,70,60,0)');
  /* 墙上三块空白木牌 */
  const px=[132,172,212];
  px.forEach((x,i)=>{
    R(x,44,34,30,'#0c1510'); R(x+1,45,32,28,'#5c4c37'); R(x+3,47,28,24,'#7a6849');
    R(x+3,47,28,2,'#9b875f'); R(x+3,69,28,2,'#4a3d2b');
    R(x+16,42,2,3,'#2a3a31');
    /* 理智够低时，极淡的刻痕开始显形 */
    if(state.sanity<45){ o.fillStyle='rgba(20,30,24,'+(0.10+(45-state.sanity)/300)+')';
      o.fillRect(x+7,55,18,1); o.fillRect(x+9,60,12,1); }
    /* 第四章木牌翻过来之后：背面刻着字 */
    if(state.ch4.plaquesTurned){
      o.fillStyle='#2a1c16'; o.font='bold 11px monospace';
      o.fillText(['爱','无','别'][i],x+11,63);
      R(x+3,69,28,2,'#6a3a30');
    }
  });
  /* 挂钟（永夜：永远 23:00，秒针不动） */
  R(266,30,38,30,'#0b130f'); R(268,32,34,26,'#1b2a22'); R(270,34,30,22,'#0f1b15');
  R(284,35,2,20,'#dfe9e2'); R(270,44,30,1,'#35503f');
  R(284,44,2,9,'#dfe9e2'); R(284,44,10,1,'#8aa897');
  R(284,44,2,2,'#d0463a');
  /* 后墙告示（几行刻痕，不写中文，保持像素感） */
  R(300,44,64,34,'#16241d'); R(302,46,60,30,'#0f1b15');
  for(let i=0;i<4;i++) R(306,50+i*6,(i%2?34:48),1,'#314a3b');
  /* 仓库门 */
  R(382,48,88,126,'#0a120e'); R(386,52,80,118,'#233029');
  R(389,55,74,112,'#18241e');
  R(389,55,74,3,'#2f4236'); R(389,164,74,3,'#101912');
  R(396,64,60,16,'#2b3a31'); R(398,66,56,12,'#16221c');
  R(402,70,48,1,'#3b5a49'); R(402,73,36,1,'#3b5a49');
  R(452,112,4,12,'#9aa89c'); R(450,113,2,10,'#d8e4dc');
  R(386,52,3,118,'#31473a');
  /* 门缝里透出的冷光 */
  o.fillStyle='rgba(150,200,190,.05)'; o.fillRect(389,168,74,6);
  /* 货架（深绿，两排，带低饱和商品） */
  function shelf(x,y,w,h){
    R(x,y,w,h,'#0d1a14'); R(x+2,y+2,w-4,h-4,'#1b3327');
    R(x+2,y+2,w-4,3,'#2c4a38');
    for(let k=1;k<=3;k++) R(x+2,y+2+k*(h/4),w-4,3,'#2c4a38');
    const cols=['#6d7a58','#8a6a54','#5b6f6a','#7a7360','#4f6a58','#8c8270','#5a5f4a'];
    for(let row=0;row<3;row++){
      for(let i=0;i<Math.floor((w-10)/13);i++){
        if((i+row*3)%7===5) continue;
        const bx=x+6+i*13, by=y+7+row*(h/4);
        R(bx,by,9,Math.max(4,h/4-9),cols[(i*3+row*2)%cols.length]);
        R(bx,by,9,1,'rgba(255,255,255,.10)');
      }
    }
  }
  shelf(126,92,78,84);
  shelf(206,92,78,84);
  /* 收银台（前景） */
  R(286,162,130,10,'#2a3d32'); R(288,164,126,2,'#4a6552');
  R(290,172,122,44,'#16241d'); R(292,174,118,2,'#243a2d');
  R(300,182,2,30,'#0d1712'); R(400,182,2,30,'#0d1712');
  /* 收银机 */
  R(300,148,34,16,'#1b2a22'); R(303,150,28,7,'#3a6b52'); R(303,150,28,1,'#7fc79b');
  R(304,158,10,3,'#2b3d33');
  /* 台面上一叠空白单据 */
  R(360,157,26,6,'#c9cdbf'); R(362,155,22,2,'#e3e6d8');
  /* 黑衣掌柜（矩形 + 白点眼） */
  const blink = (t*1000)%4300 < 110;
  const look  = state.sanity<30 ? 1 : 0;   // 低理智时，眼睛会朝你偏一点
  R(316,116,44,58,'#050807');             // 袍身
  R(312,120,52,8,'#070b09');              // 肩
  R(324,100,28,20,'#050807');             // 头
  R(322,98,32,4,'#070b09');
  /* 轮廓微光，让黑衣从深绿背景里分离 */
  R(316,116,1,58,'#16211b'); R(359,116,1,58,'#16211b');
  if(!blink){
    R(330+look,107,3,3,'#e8f2e6'); R(343+look,107,3,3,'#e8f2e6');
    R(330+look,107,1,1,'#ffffff'); R(343+look,107,1,1,'#ffffff');
  }
  /* 柜台后的手（两只白点） */
  R(320,160,4,3,'#c9d6cd'); R(352,160,4,3,'#c9d6cd');
  /* 第二章：站在店里的「客人」 */
  drawVisitors(t);
  /* 漂浮尘埃 */
  for(const d of dust){
    d.y-=d.s; if(d.y<0){d.y=H;d.x=Math.random()*W;}
    const a=.10+.08*Math.sin(t*1.5+d.p);
    o.fillStyle='rgba(226,242,228,'+a+')'; o.fillRect(Math.round(d.x),Math.round(d.y),1,1);
  }
  /* 第五章后门 / 商品人脸 / 店长走出 / 结局变体 */
  drawBackDoor(t); drawFaces(t); drawClerkOut(t); drawEndingFx(t);
  /* 暗角 */
  const vg=o.createRadialGradient(W/2,H/2,90,W/2,H/2,330);
  vg.addColorStop(0,'rgba(0,0,0,0)'); vg.addColorStop(1,state.ending?'rgba(20,14,6,.40)':'rgba(0,0,0,.62)');
  o.fillStyle=vg; o.fillRect(0,0,W,H);
}
/* ---------- 场景 B：仓库 / 储物间 ---------- */
function drawStock(t){
  const fl=lampFlicker(t*1.35);
  R(0,0,W,H,'#070d0a');
  R(0,20,W,156,'#101c16'); R(0,0,W,20,'#080f0b');
  R(0,176,W,94,'#0b1410');
  R(0,170,W,6,'#1a2a21');
  for(let i=0;i<9;i++){ o.fillStyle='rgba(110,150,130,'+Math.max(0,.16-i*.017)+')'; o.fillRect(0,180+i*11,W,1); }
  /* 冷白灯 */
  glow(240,12,210,'rgba(200,230,225,'+(0.15*fl)+')','rgba(200,230,225,0)');
  R(150,5,180,8,'#16241d'); R(153,7,174,4,fl>.4?'#dcece6':'#3d5148'); R(153,7,174,1,'#ffffff');
  o.fillStyle='rgba(200,230,225,'+(0.03*fl)+')';
  o.beginPath();o.moveTo(150,13);o.lineTo(330,13);o.lineTo(400,176);o.lineTo(80,176);o.closePath();o.fill();
  /* 铁架 + 纸箱 */
  function crate(x,y,w,h,c){ R(x,y,w,h,c); R(x,y,w,2,'rgba(255,255,255,.06)'); R(x,y+h-2,w,2,'rgba(0,0,0,.35)'); R(x+3,y+6,w-6,1,'rgba(0,0,0,.25)'); }
  R(20,58,100,120,'#0b1510'); R(22,60,96,116,'#182a20');
  for(let k=0;k<3;k++) R(22,60+k*38,96,4,'#2b4434');
  crate(28,68,38,30,'#5b4c36'); crate(70,68,42,30,'#4a4230');
  crate(30,108,34,30,'#514531'); crate(68,108,44,30,'#3f3a2c');
  crate(26,148,50,26,'#4a4131');
  R(130,54,8,122,'#1d3025'); R(326,54,8,122,'#1d3025');
  /* 工作台 */
  R(150,146,180,10,'#2b3d32'); R(152,148,176,2,'#4a6552');
  R(156,156,172,48,'#16241d'); R(160,160,164,2,'#22362a');
  R(170,166,2,34,'#0d1712'); R(312,166,2,34,'#0d1712');
  /* 空白单据 */
  R(262,138,30,8,'#c9cdbf'); R(264,136,26,2,'#e3e6d8');
  /* 铜镇纸（未拾取时） */
  if(!state.flags.gotPaperweight){
    R(206,138,44,8,'#8a6a24'); R(208,139,40,3,'#d8ae4a'); R(206,145,44,2,'#4a3712');
    R(210,140,4,1,'#f2d888');
    glow(228,142,18,'rgba(220,175,70,.16)','rgba(220,175,70,0)');
  } else { R(206,140,44,4,'#2a2a22'); }
  /* 冷藏柜（第二章猪心伏笔） */
  R(356,62,108,114,'#0c1512'); R(360,66,100,106,'#1d3230');
  R(363,69,94,100,'#0e1d1e');
  o.fillStyle='rgba(150,205,205,.07)'; o.fillRect(363,69,94,100);
  for(let k=0;k<3;k++) R(363,69+k*33,94,2,'#2c4a48');
  o.fillStyle='rgba(210,240,240,.09)';
  o.beginPath();o.moveTo(370,69);o.lineTo(392,69);o.lineTo(372,169);o.lineTo(364,169);o.closePath();o.fill();
  R(452,112,4,14,'#9aa89c');
  /* 角落的第一枚发卡 */
  if(!state.flags.gotHairpin){
    const pulse=.55+.45*Math.sin(t*2.6);
    glow(66,214,22,'rgba(215,235,230,'+(0.20*pulse)+')','rgba(215,235,230,0)');
    R(48,212,34,2,'#b9c9c2'); R(50,210,3,4,'#d8e6df'); R(78,211,3,3,'#8fa39a');
    R(52,214,2,5,'#9fb2a9'); R(58,214,2,4,'#9fb2a9'); R(64,214,2,4,'#9fb2a9');
    R(80,213,4,1,'#e8f2e6');
  }
  /* 地面水渍 */
  o.fillStyle='rgba(120,170,160,.05)'; o.fillRect(30,230,120,3); o.fillRect(300,244,140,2);
  /* ---- 第二章追加：冷藏柜里的猪心 / 纸箱里的牛奶 / 向下的台阶 ---- */
  if(state.chapter>=2){
    if(!state.ch2.gotHeart){
      const p=.55+.45*Math.sin(t*2.2);
      glow(408,112,20,'rgba(150,40,45,'+(0.18*p)+')','rgba(150,40,45,0)');
      R(398,104,20,14,'#5a1a1e'); R(401,101,6,5,'#7a2226'); R(413,101,6,5,'#7a2226');
      R(401,107,18,7,'#8a2a2e'); R(405,116,10,3,'#4a1418');
    }
    if(!state.ch2.gotMilk){
      const p=.5+.5*Math.sin(t*1.7);
      glow(64,162,18,'rgba(220,230,215,'+(0.14*p)+')','rgba(220,230,215,0)');
      R(56,152,14,20,'#d8dcd0'); R(56,152,14,3,'#a9b8ac'); R(59,158,8,6,'#5b8f6a');
      R(66,168,3,3,'#b0403a');
    }
    R(250,202,96,52,'#070d0a'); R(254,204,88,48,'#111b16');
    for(let k=0;k<5;k++){
      const y=206+k*9;
      R(258+k*3,y,80-k*6,3,'#24362b'); R(258+k*3,y+3,80-k*6,3,'#0a120e');
    }
    R(246,200,8,56,'#1c2b22'); R(342,200,8,56,'#1c2b22');
    R(250,200,96,3,'#3a5142');
    o.fillStyle='rgba(120,180,170,.09)'; o.fillRect(254,204,88,48);
    glow(298,224,46,'rgba(110,190,175,.14)','rgba(110,190,175,0)');
  }
  /* 尘埃 + 暗角 */
  for(const d of dust){
    d.y-=d.s*.6; if(d.y<0){d.y=H;d.x=Math.random()*W;}
    o.fillStyle='rgba(210,235,225,'+(.08+.07*Math.sin(t*1.6+d.p))+')'; o.fillRect(Math.round(d.x),Math.round(d.y),1,1);
  }
  const vg=o.createRadialGradient(W/2,H/2,80,W/2,H/2,330);
  vg.addColorStop(0,'rgba(0,0,0,0)'); vg.addColorStop(1,'rgba(0,0,0,.72)');
  o.fillStyle=vg; o.fillRect(0,0,W,H);
}
/* ---------- 第二章：前厅里的「客人」 ---------- */
function drawVisitors(t){
  const c=state.ch2;
  if(!c.enabled) return;
  /* 冥币老太：佝偻黑影 + 一叠黄纸 */
  if(c.grandma==='waiting'){
    const x=258,y=120;
    R(x,y+34,32,34,'#070b09'); R(x+3,y+26,26,10,'#0b100d');
    R(x+8,y+14,17,14,'#090d0b'); R(x+6,y+11,21,5,'#57564c');
    R(x+9,y+17,2,2,'#1a1a18'); R(x+21,y+17,2,2,'#1a1a18');
    R(x+28,y+44,14,9,'#b8a055'); R(x+29,y+45,12,1,'#e0c979'); R(x+29,y+48,12,1,'#8f7c3c');
    R(x+26,y+46,10,2,'#8e8c80');
    glow(x+34,y+48,16,'rgba(210,180,90,.10)','rgba(210,180,90,0)');
  }
  /* 无脸女：长发 + 一片空白的脸 */
  if(c.faceless==='idle'){
    const x=166,y=98;
    R(x,y+22,28,54,'#060a08'); R(x+3,y+10,22,26,'#080c0a');
    R(x+7,y+14,14,16,'#dfe4dc'); R(x+2,y+7,24,6,'#060a08');
    R(x+24+Math.round(7*Math.sin(t*1.05)),y+60,4,3,'#dfe4dc');
    R(238+Math.round(6*Math.sin(t*1.05)),163,12,1,'rgba(190,60,55,.6)');
  }
}
/* ---------- 场景 C：地下室 · 镜子 ---------- */
function drawBasement(t){
  const c=state.ch2, fl=lampFlicker(t*.7);
  R(0,0,W,H,'#080b0a');
  R(0,14,W,162,'#171d1a'); R(0,0,W,14,'#0a0e0c');
  R(0,176,W,94,'#0d1210');
  for(let i=0;i<7;i++){ o.fillStyle='rgba(90,110,100,.07)'; o.fillRect(20+i*68,20,1,150); }
  for(let i=0;i<5;i++){ o.fillStyle='rgba(40,70,60,.10)'; o.fillRect(10+i*96,150+(i%2)*8,60,3); }
  for(let i=0;i<8;i++){ o.fillStyle='rgba(110,140,125,.09)'; o.fillRect(0,180+i*12,W,1); }
  /* 裸灯泡 */
  glow(240,26,120,'rgba(220,230,215,'+(0.13*fl)+')','rgba(220,230,215,0)');
  R(238,4,4,16,'#2a332c'); R(234,18,12,8,fl>.4?'#e8eee2':'#4a554b');
  /* 镜框与镜面 */
  R(146,26,188,150,'#0a0f0c'); R(150,30,180,142,'#2a3630'); R(154,34,172,134,'#131c1a');
  const mg=o.createLinearGradient(154,34,326,168);
  mg.addColorStop(0,'#1b2826'); mg.addColorStop(.5,'#0e1717'); mg.addColorStop(1,'#1a2522');
  o.fillStyle=mg; o.fillRect(154,34,172,134);
  o.fillStyle='rgba(210,230,225,.045)';
  o.beginPath();o.moveTo(160,34);o.lineTo(210,34);o.lineTo(170,168);o.lineTo(154,168);o.closePath();o.fill();
  o.save(); o.beginPath(); o.rect(154,34,172,134); o.clip();
  /* 镜中你慢半拍：前景按 t，镜内按 t-0.45 */
  const sway=Math.sin(t*1.15)*2, swayM=Math.sin((t-0.45)*1.15)*2;
  if(c.mirror!=='broken'){
    R(226+swayM,74,28,44,'#080d0b'); R(222+swayM,78,36,8,'#0a100d');
    R(230+swayM,58,20,18,'#080d0b');
    if((t*1000)%5200>180){ R(234+swayM,64,3,3,'#e8f2e6'); R(243+swayM,64,3,3,'#e8f2e6'); }
    R(248+swayM,96,4,3,'#c9d6cd');
    o.fillStyle='rgba(200,220,215,.05)'; o.fillRect(154,34,172,134);
  } else { o.fillStyle='#050807'; o.fillRect(154,34,172,134); }
  /* 镜面裂纹动画 */
  if(c.crackAt>=0){
    const p=Math.min(1,(t-c.crackAt)/1.35), cx=240, cy=100;
    o.strokeStyle='rgba(226,238,230,'+(0.85-p*.45)+')'; o.lineWidth=1;
    const rays=[[-70,-45],[-30,-60],[20,-58],[68,-38],[80,10],[52,52],[-10,60],[-66,44],[-84,-6],[8,-20],[-40,20],[36,28]];
    rays.forEach(r=>{
      const ex=cx+r[0]*p, ey=cy+r[1]*p;
      o.beginPath(); o.moveTo(cx,cy); o.lineTo(ex,ey); o.stroke();
      if(p>.6){ o.beginPath(); o.moveTo(cx+r[0]*.45,cy+r[1]*.45); o.lineTo(ex+r[1]*.12,ey-r[0]*.12); o.stroke(); }
    });
    R(cx-3,cy-3,6,6,'#e8f2e6');
  }
  o.restore();
  /* 镜前的你（背影） */
  R(230+Math.round(sway),188,20,40,'#050807');
  R(226+Math.round(sway),192,28,8,'#070b09');
  R(234+Math.round(sway),180,12,12,'#050807');
  if(c.mirror==='broken'){
    for(let i=0;i<16;i++){ const x=160+(i*37)%170,y=170+((i*29)%70); R(x,y,3+(i%3),2,'#9fb2a9'); R(x,y,1,1,'#e8f2e6'); }
  }
  /* 墙上的旧告示 / 回仓库的台阶 */
  R(28,44,84,54,'#0d1512'); R(30,46,80,50,'#1a2420');
  for(let i=0;i<5;i++) R(34,52+i*8,(i%2?44:62),1,'#33463b');
  R(392,60,76,116,'#0a100d'); R(396,64,68,108,'#16211c');
  for(let k=0;k<5;k++) R(398+k*4,70+k*20,62-k*8,3,'#2b3d33');
  const vg=o.createRadialGradient(W/2,H/2,70,W/2,H/2,320);
  vg.addColorStop(0,'rgba(0,0,0,0)'); vg.addColorStop(1,'rgba(0,0,0,.75)');
  o.fillStyle=vg; o.fillRect(0,0,W,H);
}
/* ---------- 场景 D：厕所（躲进厕所） ---------- */
function drawToilet(t){
  const fl=lampFlicker(t*1.1);
  R(0,0,W,H,'#0b100e'); R(0,16,W,160,'#1c2623'); R(0,0,W,16,'#121a17'); R(0,176,W,94,'#101815');
  for(let y=18;y<176;y+=14){ o.fillStyle='rgba(160,190,180,.07)'; o.fillRect(0,y,W,1); }
  for(let x=0;x<W;x+=22){ o.fillStyle='rgba(160,190,180,.05)'; o.fillRect(x,16,1,160); }
  glow(240,14,170,'rgba(226,240,232,'+(0.15*fl)+')','rgba(226,240,232,0)');
  R(150,4,180,8,'#26332c'); R(153,6,174,4,fl>.4?'#e8f2e6':'#4a5b50');
  R(230,54,120,122,'#0c1310'); R(234,58,112,114,'#1d2a25');
  R(236,60,108,4,'#31443a'); R(344,58,4,114,'#31443a'); R(340,110,4,14,'#b9c9c2');
  R(250,70,96,38,'#25332d'); R(252,72,92,34,'#d3ddd5'); R(252,72,92,3,'#eef4ec');
  R(270,108,8,4,'#8a9a90');
  if(!state.ch2.toiletDone){ const p=.5+.5*Math.sin(t*2.4); glow(300,90,26,'rgba(200,220,210,'+(0.18*p)+')','rgba(200,220,210,0)'); }
  R(36,86,120,10,'#c9d6cd'); R(40,96,112,26,'#1b2923');
  R(52,104,18,10,'#0d1712'); R(66,104,2,6,'#8a9a90');
  R(46,44,100,34,'#111a16'); R(48,46,96,30,'#0b1210');
  [[52,50],[136,50],[52,70],[136,70]].forEach(p=>R(p[0],p[1],3,3,'#5a6b62'));
  o.fillStyle='rgba(180,210,200,.06)'; o.fillRect(0,220,W,3); o.fillRect(60,244,180,2);
  R(392,40,80,136,'#0a100d'); R(396,44,72,128,'#1a2822');
  R(400,48,64,16,'#26382e'); R(460,104,4,14,'#b9c9c2');
  const vg=o.createRadialGradient(W/2,H/2,80,W/2,H/2,320);
  vg.addColorStop(0,'rgba(0,0,0,0)'); vg.addColorStop(1,'rgba(0,0,0,.7)');
  o.fillStyle=vg; o.fillRect(0,0,W,H);
}
/* ---------- 腐烂内脏视觉层 ---------- */
function drawRotten(t){
  if(!state.ch2.rotten) return;
  const pulse=.24+.11*Math.sin(t*2.1);
  const blobs=[[6,178,50,28],[418,36,56,32],[128,196,64,22],[300,146,44,20],[36,54,32,20],[392,190,60,26]];
  blobs.forEach((b,i)=>{
    const s=Math.sin(t*1.6+i*1.3)*2;
    o.fillStyle='rgba(88,20,26,'+pulse+')';
    o.fillRect(b[0],b[1]+s,b[2],b[3]); o.fillRect(b[0]+6,b[1]-4+s,b[2]-12,b[3]+8);
    o.fillStyle='rgba(54,18,40,'+(pulse+.08)+')'; o.fillRect(b[0]+11,b[1]+8+s,b[2]-22,b[3]-13);
    o.fillStyle='rgba(140,44,44,'+(pulse*.5)+')'; o.fillRect(b[0]+14,b[1]+12+s,b[2]-30,2);
  });
  o.fillStyle='rgba(120,30,30,.16)';
  for(let i=0;i<8;i++){ const x=26+i*62; o.fillRect(x,22+(i%3)*9,1,16+((i*13)%28)); }
}
/* ---------- 场景 E：红光偏室（第三章） ---------- */
function drawChamber(t){
  const c=state.ch3;
  R(0,0,W,H,'#0d0606');
  R(0,16,W,158,'#241012'); R(0,0,W,16,'#170909'); R(0,174,W,96,'#180b0b');
  const pulse=.78+.22*Math.sin(t*2.3);
  glow(240,20,200,'rgba(210,40,36,'+(0.22*pulse)+')','rgba(210,40,36,0)');
  R(237,3,6,14,'#2a1414'); R(233,15,14,9,'#d0463a'); R(235,17,10,3,'#f0846a');
  o.fillStyle='rgba(180,30,26,'+(0.05*pulse)+')';
  o.beginPath();o.moveTo(226,24);o.lineTo(254,24);o.lineTo(360,190);o.lineTo(120,190);o.closePath();o.fill();
  for(let y=20;y<174;y+=14){ o.fillStyle='rgba(120,40,38,.09)'; o.fillRect(0,y,W,1); }
  for(let x=0;x<W;x+=34){ o.fillStyle='rgba(120,40,38,.06)'; o.fillRect(x,16,1,158); }
  for(let i=0;i<8;i++){ o.fillStyle='rgba(150,50,46,'+Math.max(0,.10-i*.012)+')'; o.fillRect(0,180+i*12,W,1); }
  /* 墙上一排空白木牌 */
  for(let i=0;i<4;i++){
    const x=44+i*104;
    R(x,34,72,30,'#0c0708'); R(x+1,35,70,28,'#5c3630'); R(x+3,37,66,24,'#7a4a3d');
    R(x+3,37,66,2,'#9b5f4c'); R(x+3,59,66,2,'#3a211d');
  }
  /* 旧货架 / 木箱 */
  R(16,92,74,84,'#170a0b'); R(18,94,70,80,'#2a1416');
  for(let k=1;k<=3;k++) R(18,94+k*20,70,3,'#3a1c1c');
  R(390,92,74,84,'#170a0b'); R(392,94,70,80,'#2a1416');
  for(let k=1;k<=3;k++) R(392,94+k*20,70,3,'#3a1c1c');
  R(24,140,32,26,'#3a241c'); R(410,140,32,26,'#3a241c');
  /* 地上的旧痕迹 */
  o.fillStyle='rgba(90,16,18,.5)'; o.fillRect(196,214,88,4); o.fillRect(210,208,54,3);
  R(232,218,22,2,'#4a1214');
  /* 蹲着抽搐的人影 */
  if(c.phase!=='dead'){
    const jx=Math.round(Math.sin(t*13)*1.6), jy=Math.round(Math.sin(t*19)*1.2);
    const lunging=c.phase==='lunging';
    const bx=222+jx, by=(lunging?150:178)+jy;
    o.fillStyle='rgba(0,0,0,.55)'; o.fillRect(212,214,56,6);
    R(bx,by,38,34,'#050405'); R(bx-4,by+8,46,8,'#080607');
    R(bx+8,by-14,24,18,'#050405'); R(bx+6,by-16,28,4,'#080607');
    R(bx+13,by-8,3,3,'#e8f2e6'); R(bx+23,by-7,2,2,'#d0463a');
    R(bx+34,by+18,6,4,'#9a8a7c'); R(bx+38,by+19,4,1,'#e8f2e6');
    if(lunging){ o.fillStyle='rgba(180,40,36,.20)'; o.fillRect(bx-14,by-4,66,40); }
  } else {
    const mt=state.ch3.mistAt>=0?t-state.ch3.mistAt:9;
    for(let i=0;i<7;i++){
      const a=Math.max(0,.42-Math.max(0,mt-1)*.05);
      const x=214+i*9+Math.sin(t*1.2+i)*6, y=200-((t*10+i*17)%70);
      o.fillStyle='rgba(12,10,12,'+a+')'; o.fillRect(x,y,22,14); o.fillRect(x+5,y-5,12,22);
    }
    R(236,222,16,10,'#8c9a92'); R(238,224,12,2,'#d8e4dc');
    R(262,224,14,2,'#b9c9c2'); R(264,222,3,4,'#e8f2e6');
  }
  /* 回前厅的门 */
  R(0,60,10,116,'#0a0506'); R(2,62,6,112,'#2a1214'); R(6,116,3,10,'#9aa89c');
  const vg=o.createRadialGradient(W/2,H/2,60,W/2,H/2,320);
  vg.addColorStop(0,'rgba(0,0,0,0)'); vg.addColorStop(1,'rgba(30,2,4,.82)');
  o.fillStyle=vg; o.fillRect(0,0,W,H);
}
/* ---------- 第五章：后门 / 猩红猫眼 / 敲门抖动 ---------- */
function drawBackDoor(t){
  if(!state.ch5.enabled) return;
  const knock=state.ch5.door==='knocking';
  const sh=knock?Math.round(Math.sin(t*37)*1.8):0;
  const x=10+sh;
  R(x,36,116,140,'#0a0c0b'); R(x+3,39,110,134,'#1e2622'); R(x+6,42,104,128,'#141b18');
  R(x+6,42,104,3,'#334038'); R(x+6,167,104,3,'#0c1210');
  for(let k=0;k<3;k++) R(x+12,54+k*36,92,1,'#243029');
  o.save(); o.translate(x+58,86); o.rotate(-.09);
  R(-44,-7,88,14,'#b9ae86'); R(-42,-5,84,2,'#d8cda4');
  o.fillStyle='#5a4a30'; o.font='bold 8px monospace'; o.fillText('4:00 后勿开',-38,4);
  o.restore();
  const p=.65+.35*Math.sin(t*(knock?9:2.2));
  glow(x+68,126,34,'rgba(220,30,24,'+(0.55*p)+')','rgba(220,30,24,0)');
  R(x+62,120,12,12,'#0a0808'); R(x+64,122,8,8,'#d0463a'); R(x+66,124,4,4,'#ffd0c0');
  o.fillStyle='rgba(210,40,34,'+(0.18*p)+')'; o.fillRect(x+3,170,110,4);
  if(knock){ o.fillStyle='rgba(200,40,34,.10)'; o.fillRect(0,0,W,H); }
}
/* ---------- 第五章：不开门 → 商品变人脸 ---------- */
function drawFaces(t){
  if(!state.ch5.faces) return;
  for(let i=0;i<28;i++){
    const sx=132+(i%9)*17, sy=99+Math.floor(i/9)*24+(i%3)*3;
    const blink=((t*1000+i*337)%3900)<130;
    R(sx,sy,9,11,'#c9c2b0'); R(sx+1,sy+1,7,9,'#a89f8a');
    if(!blink){ R(sx+2,sy+4,2,2,'#1a1410'); R(sx+6,sy+4,2,2,'#1a1410'); }
    R(sx+3,sy+8,3,1,'#4a3830');
  }
}
/* ---------- 第五章：店长从休息室走出 ---------- */
function drawClerkOut(t){
  if(!state.ch5.clerkOut) return;
  const x=402;
  R(x-6,84,42,96,'#050706'); R(x-10,92,50,8,'#080b09');
  R(x+2,68,28,20,'#050706'); R(x,66,32,4,'#080b09');
  R(x+8,75,3,3,'#e8f2e6'); R(x+21,75,3,3,'#e8f2e6');
  R(x+8,75,1,1,'#fff'); R(x+21,75,1,1,'#fff');
  o.fillStyle='rgba(0,0,0,.5)'; o.fillRect(x-14,176,58,5);
}
/* ---------- 结局变体：晨光 / 定格 ---------- */
function drawEndingFx(t){
  const e=state.ending; if(!e) return;
  if(e===3){
    o.fillStyle='rgba(250,226,166,.20)'; o.fillRect(0,0,W,H);
    o.fillStyle='rgba(255,238,190,.34)';
    o.beginPath();o.moveTo(10,36);o.lineTo(126,36);o.lineTo(300,270);o.lineTo(120,270);o.closePath();o.fill();
    R(52,120,20,52,'#2a2820'); R(48,124,28,8,'#2a2820'); R(55,106,14,16,'#2a2820');
    R(50,104,24,4,'#2a2820'); R(69,112,2,2,'#e8f2e6');
  } else if(e===1){
    R(132,44,34,30,'#0c1510'); R(134,46,30,26,'#5c4c37'); R(136,48,26,22,'#7a6849');
    R(140,56,18,1,'#3a2c1c'); R(140,60,12,1,'#3a2c1c');
    o.fillStyle='rgba(210,235,220,.10)'; o.fillRect(40,110,26,66);
    R(44,100,18,14,'#0c1510');
  } else if(e===2){
    glow(338,108,48,'rgba(232,242,230,.13)','rgba(232,242,230,0)');
    R(330,107,3,3,'#ffffff'); R(343,107,3,3,'#ffffff');
  }
}
/* ---------- 低理智：红色像素噪点 ---------- */
const nc=document.createElement('canvas'); nc.width=120; nc.height=68;
const nx=nc.getContext('2d'); let noiseTick=0;
function drawMadness(t){
  if(state.sanity>=30) return;
  noiseTick++;
  if(noiseTick%3===0){
    const id=nx.createImageData(120,68);
    for(let i=0;i<id.data.length;i+=4){
      const r=Math.random();
      if(r<.52){ id.data[i]=210+Math.random()*45; id.data[i+1]=20+Math.random()*30; id.data[i+2]=20; id.data[i+3]=45+Math.random()*95; }
      else { id.data[i]=10; id.data[i+1]=10; id.data[i+2]=10; id.data[i+3]=r<.7?0:70; }
    }
    nx.putImageData(id,0,0);
  }
  o.globalAlpha=.20+(30-state.sanity)/30*.26;
  o.drawImage(nc,Math.random()*8-4,Math.random()*6-3,W,H);
  o.globalAlpha=1;
  const g=o.createRadialGradient(W/2,H/2,55,W/2,H/2,300);
  g.addColorStop(0,'rgba(130,0,0,0)');
  g.addColorStop(1,'rgba(160,12,10,'+(0.20+0.06*Math.sin(t*4.2))+')');
  o.fillStyle=g; o.fillRect(0,0,W,H);
}
/* ==================================================================
   5. 热点（逻辑坐标；数组靠后的优先命中）
   ================================================================== */
const HOTSPOTS = {
  front:[
    {id:'plaque', name:'空白木牌',  x:128,y:38,w:122,h:42},
    {id:'clock',  name:'挂钟',      x:262,y:26,w:46,h:38},
    {id:'shelf',  name:'货架',      x:124,y:90,w:164,h:88, name2:'货架 · 她站在那儿'},
    {id:'door',   name:'仓库门',    x:380,y:46,w:92,h:130, name2:'仓库门 · 门后有台阶'},
    {id:'counter',name:'收银台 · 店长',x:286,y:96,w:132,h:122, name2:'收银台 · 有客人'},
    {id:'backdoor',name:'后门 · 猫眼猩红', x:10,y:36,w:116,h:140, ch:5}
  ],
  stock:[
    {id:'paperweight',name:'铜镇纸', x:196,y:130,w:66,h:32, once:'gotPaperweight'},
    {id:'hairpin',    name:'角落里有东西', x:36,y:196,w:62,h:40, once:'gotHairpin'},
    {id:'fridge',     name:'冷藏柜', x:352,y:58,w:116,h:122},
    {id:'crates',     name:'纸箱堆', x:18,y:54,w:108,h:126},
    {id:'stairs',     name:'向下的台阶', x:244,y:198,w:104,h:60, ch:2}
  ],
  basement:[
    {id:'notice',   name:'墙上的旧告示', x:24,y:40,w:92,h:62},
    {id:'mirror',   name:'镜子', x:146,y:26,w:188,h:150},
    {id:'shards',   name:'地上的碎玻璃', x:120,y:192,w:130,h:58},
    {id:'stairsUp', name:'回仓库的台阶', x:388,y:56,w:84,h:124}
  ],
  toilet:[
    {id:'sink',    name:'洗手台', x:36,y:40,w:124,h:78},
    {id:'tank',    name:'水箱后面', x:244,y:64,w:108,h:52},
    {id:'doorOut', name:'回前厅', x:388,y:36,w:86,h:142}
  ],
  chamber:[
    {id:'plaqueRow', name:'墙上的空白木牌', x:40,y:30,w:400,h:40},
    {id:'stain',     name:'地上的旧痕迹', x:190,y:204,w:100,h:26},
    {id:'chamberOut',name:'回前厅的门', x:0,y:56,w:24,h:124},
    {id:'shade',     name:'蹲着的人影', x:196,y:142,w:92,h:88}
  ]
};
function hotName(h){
  if(state.chapter<2) return h.name;
  if(h.id==='door' && state.chapter===3) return '偏室的门 · 红光';
  if(h.id==='counter' && state.chapter>=4) return '收银台 · 黑皮名册';
  if(h.id==='counter' && state.ch2.grandma==='done') return '收银台 · 店长';
  if(h.id==='shelf'   && state.ch2.faceless==='done') return '货架';
  if(h.id==='shade'   && state.ch3.phase==='dead') return '地上的黑雾';
  return h.name2||h.name;
}
function isOnce(k){ return !!(state.flags[k] || state.ch2[k]); }
function hotspots(){ return HOTSPOTS[state.scene]||[]; }
function hit(x,y){
  const list=hotspots();
  const pad = cw<640 ? 8 : 3;      /* 手机端放宽命中容差，手指更好点 */
  for(let i=list.length-1;i>=0;i--){
    const h=list[i];
    if(h.ch && state.chapter<h.ch) continue;
    if(h.once && isOnce(h.once)) continue;
    if(x>=h.x-pad&&x<=h.x+h.w+pad&&y>=h.y-pad&&y<=h.y+h.h+pad) return h;
  }
  return null;
}
function drawHotspots(t){
  if(!state.started || state.busy || state.choosing) return;
  const list=hotspots();
  /* 未访问过的热点：极淡微光点，帮玩家发现哪里能点 */
  for(const h of list){
    if(h.ch && state.chapter<h.ch) continue;
    if(h.once && isOnce(h.once)) continue;
    if(state.visited.has(h.id)) continue;
    const a=.16+.15*Math.sin(t*2.2+h.x*.03);
    R(h.x+h.w/2-1,h.y+h.h/2-1,3,3,'rgba(150,226,183,'+a+')');
  }
  /* 选中物品的可用热点：金色脉冲虚线 */
  const useIds=usableHotspots();
  for(const h of list){
    if(useIds.indexOf(h.id)<0) continue;
    const c='rgba(230,190,80,'+(0.55+0.35*Math.sin(t*5))+')';
    dashRect(h.x,h.y,h.w,h.h,c);
  }
  if(state.hover){
    const h=state.hover, c='rgba(150,226,183,'+(0.55+0.25*Math.sin(t*5))+')';
    dashRect(h.x,h.y,h.w,h.h,c);
    R(h.x-2,h.y-2,4,4,'#9fe3c0'); R(h.x+h.w-2,h.y-2,4,4,'#9fe3c0');
    R(h.x-2,h.y+h.h-2,4,4,'#9fe3c0'); R(h.x+h.w-2,h.y+h.h-2,4,4,'#9fe3c0');
  }
  /* 点击瞬间的确认框 */
  if(state.tapFlash && t-state.tapFlash.at<0.22){
    const h=state.tapFlash.h, a=1-(t-state.tapFlash.at)/0.22;
    const cc='rgba(232,242,230,'+a+')';
    R(h.x,h.y,h.w,3,cc); R(h.x,h.y+h.h-3,h.w,3,cc);
    R(h.x,h.y,3,h.h,cc); R(h.x+h.w-3,h.y,3,h.h,cc);
  }
}
/* ==================================================================
   6. 主渲染循环
   ================================================================== */
let last=0, lastScene=null;
function frame(ts){
  state.t=ts/1000;
  const t=state.t;
  if(state.scene!==lastScene){ lastScene=state.scene; updateBack(); }
  o.setTransform(1,0,0,1,0,0);
  o.clearRect(0,0,W,H);
  if(state.scene==='chamber') drawChamber(t);
  else if(state.scene==='stock') drawStock(t);
  else if(state.scene==='basement') drawBasement(t);
  else if(state.scene==='toilet') drawToilet(t);
  else drawFront(t);
  drawRotten(t);
  drawHotspots(t);
  drawMadness(t);
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.imageSmoothingEnabled=false;
  /* 画面外的黑边也下着雨 —— 竖屏手机 / 宽屏桌面都保持氛围 */
  const bg=ctx.createLinearGradient(0,0,0,ch);
  bg.addColorStop(0,'#050a10'); bg.addColorStop(.5,'#050a09'); bg.addColorStop(1,'#030706');
  ctx.fillStyle=bg; ctx.fillRect(0,0,cw,ch);
  ctx.lineWidth=1; ctx.strokeStyle='rgba(150,190,205,.13)';
  for(let i=0;i<56;i++){
    const x=(i*113.7 + t*46)%cw;
    const y=(t*250 + i*61.3)%ch;
    ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(x-2,y+11); ctx.stroke();
  }
  const sx=state.sanity<30?(Math.random()*2-1)*1.3:0;
  const sy=state.sanity<30?(Math.random()*2-1)*1.0:0;
  ctx.drawImage(off,ox+sx,oy+sy,W*scale,H*scale);
  ctx.strokeStyle='rgba(70,105,85,.55)'; ctx.lineWidth=2;
  ctx.strokeRect(ox-.5,oy-.5,W*scale+1,H*scale+1);
  requestAnimationFrame(frame);
}
/* ==================================================================
   7. 程序化音效（无外部资源，首次点击后启动）
   ================================================================== */
const Sfx=(function(){
  let ac=null,master=null,enabled=true,rainGain=null,hum=[];
  function init(){
    if(ac) { if(ac.state==='suspended') ac.resume(); return; }
    try{
      ac=new (window.AudioContext||window.webkitAudioContext)();
      master=ac.createGain(); master.gain.value=.5; master.connect(ac.destination);
      /* 雨：白噪 + 低通 */
      const len=ac.sampleRate*2, buf=ac.createBuffer(1,len,ac.sampleRate), d=buf.getChannelData(0);
      for(let i=0;i<len;i++) d[i]=(Math.random()*2-1)*.6;
      const src=ac.createBufferSource(); src.buffer=buf; src.loop=true;
      const lp=ac.createBiquadFilter(); lp.type='lowpass'; lp.frequency.value=760;
      rainGain=ac.createGain(); rainGain.gain.value=.085;
      src.connect(lp); lp.connect(rainGain); rainGain.connect(master); src.start();
      /* 荧光灯 50Hz 嗡鸣 */
      [50,100.7].forEach((f,i)=>{
        const osc=ac.createOscillator(), g=ac.createGain();
        osc.type='sine'; osc.frequency.value=f; g.gain.value=i?.008:.018;
        osc.connect(g); g.connect(master); osc.start(); hum.push(g);
      });
      /* 灯管轻微电流抖动 */
      const lfo=ac.createOscillator(), lg=ac.createGain();
      lfo.frequency.value=.13; lg.gain.value=.006; lfo.connect(lg); lg.connect(hum[0].gain); lfo.start();
    }catch(e){ ac=null; }
  }
  function blip(freq,dur,type,vol){
    if(!ac||!enabled) return;
    try{
      const osc=ac.createOscillator(), g=ac.createGain();
      osc.type=type||'sine'; osc.frequency.value=freq;
      g.gain.setValueAtTime(vol||.05,ac.currentTime);
      g.gain.exponentialRampToValueAtTime(.0001,ac.currentTime+(dur||.08));
      osc.connect(g); g.connect(master); osc.start(); osc.stop(ac.currentTime+(dur||.08));
    }catch(e){}
  }
  return {
    init,
    toggle(){ enabled=!enabled; if(rainGain&&ac) rainGain.gain.value=enabled?.085:0; if(ac) hum.forEach((g,i)=>g.gain.value=enabled?(i?.008:.018):0); return enabled; },
    isOn(){return enabled;},
    type(){ blip(620+Math.random()*180,.025,'square',.012); },
    pickup(){ blip(660,.09,'sine',.07); setTimeout(()=>blip(990,.12,'sine',.06),90); },
    hurt(){ if(!ac||!enabled) return; try{
      const osc=ac.createOscillator(),g=ac.createGain();
      osc.type='sine'; osc.frequency.setValueAtTime(105,ac.currentTime);
      osc.frequency.exponentialRampToValueAtTime(38,ac.currentTime+.45);
      g.gain.setValueAtTime(.12,ac.currentTime); g.gain.exponentialRampToValueAtTime(.0001,ac.currentTime+.5);
      osc.connect(g);g.connect(master);osc.start();osc.stop(ac.currentTime+.5);
    }catch(e){} },
    heal(){ blip(520,.1,'sine',.05); setTimeout(()=>blip(780,.14,'sine',.045),100); },
    door(){ blip(150,.16,'triangle',.06); },
    shatter(){ blip(190,.12,'square',.08); setTimeout(()=>blip(88,.26,'sawtooth',.06),60); setTimeout(()=>blip(260,.09,'square',.05),140); },
    tap(){ blip(430,.03,'square',.018); },
    knock(){ blip(92,.09,'square',.09); setTimeout(()=>blip(78,.09,'square',.08),170); setTimeout(()=>blip(92,.12,'square',.09),330); },
    rumble(){ if(!ac||!enabled) return; try{
      const osc=ac.createOscillator(),g=ac.createGain();
      osc.type='sawtooth'; osc.frequency.setValueAtTime(58,ac.currentTime);
      osc.frequency.exponentialRampToValueAtTime(24,ac.currentTime+.8);
      g.gain.setValueAtTime(.09,ac.currentTime); g.gain.exponentialRampToValueAtTime(.0001,ac.currentTime+.9);
      osc.connect(g);g.connect(master);osc.start();osc.stop(ac.currentTime+.9);
    }catch(e){} },
    chime(){ blip(523,.3,'sine',.05); setTimeout(()=>blip(659,.3,'sine',.045),180); setTimeout(()=>blip(784,.5,'sine',.04),360); }
  };
})();
/* ==================================================================
   8. 理智 / 物品栏 UI
   ================================================================== */
for(let i=0;i<20;i++) sanBar.appendChild(document.createElement('i'));
function renderSanity(){
  const s=state.sanity;
  sanNum.textContent=s;
  const segs=sanBar.children;
  for(let i=0;i<20;i++){
    const on=i<Math.round(s/5);
    segs[i].className=on?'':'off';
    segs[i].style.background = s<30?'#d0463a':(s<60?'#d8b34a':'#4fbf7f');
  }
  document.body.classList.toggle('low',s<30);
}
function changeSanity(d){
  const before=state.sanity;
  state.sanity=Math.max(0,Math.min(100,state.sanity+d));
  if(state.sanity===before) return;
  renderSanity();
  flash.className=''; void flash.offsetWidth;
  flash.className=d<0?'red':'green';
  sanWrap.classList.remove('hit','up'); void sanWrap.offsetWidth;
  sanWrap.classList.add(d<0?'hit':'up');
  if(d<0){ Sfx.hurt(); } else { Sfx.heal(); }
}
/* 16×16 像素图标 */
const ICONS={
  paperweight(c){ c.fillStyle='#6a4e18';c.fillRect(1,6,14,6);c.fillStyle='#c9a227';c.fillRect(2,6,12,4);c.fillStyle='#f2d888';c.fillRect(3,6,8,1);c.fillStyle='#3a2a0c';c.fillRect(1,11,14,1);c.fillStyle='#8a6a24';c.fillRect(1,5,2,7);c.fillRect(13,5,2,7); },
  hairpin(c){ c.fillStyle='#8fa39a';c.fillRect(1,7,13,1);c.fillStyle='#e8f2e6';c.fillRect(2,6,11,1);c.fillStyle='#c8d6d0';c.fillRect(1,5,3,3);c.fillStyle='#9fb2a9';c.fillRect(4,8,1,3);c.fillRect(7,8,1,4);c.fillRect(10,8,1,3);c.fillStyle='#ffffff';c.fillRect(13,7,2,1); },
  hammer(c){ c.fillStyle='#5b4630';c.fillRect(7,6,2,9);c.fillStyle='#3c3020';c.fillRect(7,13,2,2);c.fillStyle='#9aa8a0';c.fillRect(3,3,10,4);c.fillStyle='#d8e4dc';c.fillRect(4,3,8,1); },
  milk(c){ c.fillStyle='#e3e6d8';c.fillRect(4,2,8,13);c.fillStyle='#a9b8ac';c.fillRect(4,2,8,2);c.fillStyle='#5b8f6a';c.fillRect(5,6,6,4);c.fillStyle='#d0463a';c.fillRect(10,12,2,2); },
  heart(c){ c.fillStyle='#7a1f22';c.fillRect(3,4,4,3);c.fillRect(9,4,4,3);c.fillRect(2,7,12,5);c.fillStyle='#a83235';c.fillRect(4,5,3,2);c.fillRect(9,5,3,2);c.fillRect(4,8,8,3);c.fillStyle='#5a1417';c.fillRect(6,12,4,2); },
  badge(c){ c.fillStyle='#8c9a92';c.fillRect(2,3,12,10);c.fillStyle='#d8e4dc';c.fillRect(3,4,10,1);c.fillStyle='#4a5b52';c.fillRect(4,7,8,1);c.fillRect(4,9,6,1);c.fillStyle='#2c3a32';c.fillRect(7,2,2,2); },
  photo(c){ c.fillStyle='#d8d8cc';c.fillRect(1,1,14,14);c.fillStyle='#3a3a36';c.fillRect(2,8,12,6);c.fillStyle='#17171a';c.fillRect(4,4,8,4);c.fillRect(6,3,4,2);c.fillStyle='#8a8a80';c.fillRect(3,12,10,1);c.fillStyle='#b0403a';c.fillRect(12,2,2,2); },
  note(c){ c.fillStyle='#d8d4c0';c.fillRect(2,2,12,12);c.fillStyle='#a8a48c';c.fillRect(2,2,12,1);c.fillStyle='#6a6252';c.fillRect(4,5,8,1);c.fillRect(4,8,8,1);c.fillRect(4,11,5,1);c.fillStyle='#b0403a';c.fillRect(10,11,2,2); },
  unknown(c){ c.fillStyle='#3a4a40';c.fillRect(3,3,10,10); }
};
function makeIcon(id){
  const c=document.createElement('canvas'); c.width=16;c.height=16;
  (ICONS[id]||ICONS.unknown)(c.getContext('2d')); return c;
}
for(let i=0;i<8;i++){
  const s=document.createElement('div'); s.className='slot'; s.dataset.n=i+1; s.dataset.i=i;
  s.addEventListener('click',()=>selectSlot(i));
  invEl.appendChild(s);
}
function renderInv(){
  const slots=invEl.children;
  for(let i=0;i<8;i++){
    const s=slots[i], it=state.inv[i];
    s.innerHTML=''; s.className='slot'+(it?' filled':'')+(state.selected===i?' sel':'');
    if(it){
      s.appendChild(makeIcon(it.id));
      if(it.count>1){ const n=document.createElement('span'); n.className='cnt'; n.textContent='×'+it.count; s.appendChild(n); }
    }
  }
  invLabel.textContent='物品 '+state.inv.length+' / 8';
  renderItemInfo();
}
function renderItemInfo(){
  const it=state.inv[state.selected];
  if(!it){ itemInfo.innerHTML='<b>物品栏</b>点击格子选中物品。'; return; }
  const d=ITEM_DB[it.id]||{name:'?',desc:''};
  let desc=d.desc;
  if(it.id==='badge') desc='×'+it.count+'　【'+state.badgeNames.join('／')+'】。名字一栏是空的。';
  if(it.id==='hairpin') desc='第 '+it.count+' 枚 / 共 3 枚。银的，齿断了一根。';
  let extra = state.selected>=0?'<br><span style="color:#5f7a6a">再点一次取消选中</span>':'';
  if(state.selected>=0){
    const ids=usableHotspots();
    if(ids.length){
      const nm=ids.map(id=>{ const h=hotspots().find(v=>v.id===id); return h?hotName(h):id; }).join('／');
      extra='<br><span style="color:#e0b54a">→ 点【'+nm+'】使用</span>'+extra;
    }
  }
  itemInfo.innerHTML='<b>'+d.name+(it.count>1?' ×'+it.count:'')+'</b>'+desc+extra;
}
function selectSlot(i){
  const it=state.inv[i];
  /* 限时点击物品栏：点中目标立即结算 */
  if(state.urgent && state.urgent.active && it && it.id===state.urgent.itemId){
    const u=state.urgent; stopUrgent(); Sfx.tap();
    if(u.onWin) u.onWin();
    return;
  }
  if(state.urgent && state.urgent.active){ toastMsg('不是这个……快！'); return; }
  if(!it){ state.selected=-1; renderInv(); return; }
  state.selected = state.selected===i ? -1 : i;
  renderInv(); Sfx.tap();
}
function giveItem(id,count){
  count=count||1;
  const ex=state.inv.find(v=>v.id===id);
  if(ex){ ex.count+=count; }
  else{
    if(state.inv.length>=8){ toastMsg('物品栏满了'); return false; }
    state.inv.push({id,count});
  }
  renderInv();
  toastMsg('获得物品：'+ITEM_DB[id].name+(count>1?' ×'+count:''));
  Sfx.pickup();
  return true;
}
let toastTimer=null;
function toastMsg(msg){
  toast.textContent=msg; toast.classList.add('show');
  clearTimeout(toastTimer); toastTimer=setTimeout(()=>toast.classList.remove('show'),1900);
}
/* ---------- 章节 / 工牌 / 物品工具 ---------- */
function renderHud(){
  const names={1:'第一章 接班',2:'第二章 工牌收集',3:'第三章 偏室',4:'第四章 名册',5:'第五章 4:00 敲门'};
  chapEl.textContent = names[state.chapter]||'';
  badgeCountEl.textContent = state.chapter===1?'雨':('工牌 '+state.badgeNames.length+'/6');
  clockEl.textContent = state.chapter>=5?'04:00':'23:00';
}
function hasItem(id){ return state.inv.some(v=>v.id===id && v.count>0); }
function removeItem(id){
  const i=state.inv.findIndex(v=>v.id===id);
  if(i<0) return false;
  state.inv[i].count--;
  if(state.inv[i].count<=0) state.inv.splice(i,1);
  if(state.selected>=state.inv.length) state.selected=-1;
  renderInv(); return true;
}
function giveBadge(name){
  if(state.badgeNames.length>=6) return;
  state.badgeNames.push(name);
  giveItem('badge');
  renderHud();
  toastMsg('刻名工牌 +1　'+state.badgeNames.length+'/6　「'+name+'」');
}
function showChapterEnd(ch){
  const cfg = {
    1:['第一章 · 23:00 接班　完','待续：工牌收集','……她今天，也来过。','继续 · 进入第二章',2],
    2:['第二章 · 工牌收集　完','待续：偏室 · 击杀上一轮自己','……她今天，也在镜子里。','继续 · 进入第三章',3],
    3:['第三章 · 红光偏室　完','待续：名册真相','……他又坐回了柜台后面。','继续 · 进入第四章',4],
    4:['第四章 · 名册真相　完','待续：4:00 敲门','……木牌背面，写着你的名字。','继续 · 进入第五章',5]
  }[ch];
  if(!cfg) return;
  endTitle.textContent=cfg[0]; endSub.textContent=cfg[1]; endWhisper.textContent=cfg[2];
  endBtns.innerHTML='<button class="bigbtn" id="toCh'+cfg[4]+'">'+cfg[3]+'</button><div style="margin-top:12px">'+
    '<button class="ghostbtn" id="endStay">留在店里继续探索</button>'+
    '<button class="ghostbtn" id="endHelp">查看验收说明</button></div>';
  endEl.classList.remove('hidden');
  const go=$('toCh'+cfg[4]);
  if(go) go.addEventListener('click',()=>{ endEl.classList.add('hidden'); startChapter(cfg[4],false); });
  $('endStay').onclick=()=>endEl.classList.add('hidden');
  $('endHelp').onclick=()=>{ endEl.classList.add('hidden'); helpEl.classList.remove('hidden'); };
}
/* ==================================================================
   8-B. 通用工具：章节推进 / 可用热点 / 自动字幕 / 限时点物品栏
   ================================================================== */
function hairpinCount(){
  const it=state.inv.find(v=>v.id==='hairpin');
  return it?it.count:0;
}
/* 选中物品时，哪些热点「可以用」→ 画金色脉冲框 */
function usableHotspots(){
  const it=state.inv[state.selected];
  if(!it) return [];
  const id=it.id;
  if(id==='milk'   && state.chapter>=2 && state.ch2.grandma!=='done') return ['counter'];
  if(id==='heart'  && state.chapter>=2 && state.ch2.faceless!=='done') return ['shelf'];
  if(id==='hammer' && state.ch2.mirror!=='broken') return ['mirror'];
  if(id==='hairpin'){
    if(state.chapter>=3 && state.ch3.phase!=='dead') return ['shade'];
    return ['plaque'];
  }
  return [];
}
/* 静默补齐：跳章验收用，不弹 toast、不叠音效 */
function grantSilent(id,n){
  n=n||1;
  const ex=state.inv.find(v=>v.id===id);
  if(ex) ex.count+=n;
  else if(state.inv.length<8) state.inv.push({id,count:n});
}
function grantBadgeSilent(name){
  if(state.badgeNames.length>=6 || state.badgeNames.indexOf(name)>=0) return;
  state.badgeNames.push(name); grantSilent('badge');
}
function prepFor(ch,trueEnd){
  /* 跳到第 ch 章：只补齐到第 ch-1 章「已结束」，本保持可玩 */
  state.flags.gotPaperweight=true; state.flags.gotHairpin=true;
  grantSilent('paperweight');
  if(hairpinCount()<1) grantSilent('hairpin',1-hairpinCount());
  const done=ch-1;
  if(done>=2){
    state.ch2.enabled=true;
    state.ch2.grandma='done'; state.ch2.faceless='done'; state.ch2.mirror='broken';
    state.ch2.gotMilk=true; state.ch2.gotHeart=true; state.ch2.gotHammer=true;
    state.ch2.gotPhoto=true; state.ch2.nameCleared=true; state.ch2.ended=true;
    grantSilent('hammer'); grantSilent('photo');
    ['守夜人','妇人','无','别'].forEach(grantBadgeSilent);
  }
  if(done>=3){
    state.ch3.enabled=true; state.ch3.killed=true; state.ch3.phase='dead';
    state.ch3.hairpin2=true; state.ch3.ended=true; state.ch3.usedHairpin=!!trueEnd;
    grantBadgeSilent('前任');
    if(hairpinCount()<2) grantSilent('hairpin',2-hairpinCount());
  }
  if(done>=4){
    state.ch4.enabled=true; state.ch4.register=true; state.ch4.truthDone=true;
    state.ch4.plaquesTurned=true; state.ch4.ended=true;
    grantBadgeSilent('爱无别');
    if(hairpinCount()<3) grantSilent('hairpin',3-hairpinCount());
  }
  if(ch>=5) state.ch5.enabled=true;
  state.selected=-1;
  renderInv(); renderHud();
}
function startChapter(n,fromJump,opt){
  if(n===2) startChapter2(fromJump);
  else if(n===3) startChapter3(fromJump,opt);
  else if(n===4) startChapter4(fromJump,opt);
  else if(n===5) startChapter5(fromJump,opt);
}
function jumpTo(n,trueEnd){
  helpEl.classList.add('hidden'); titleEl.classList.add('hidden');
  $('console').classList.remove('dim');
  stopRant(); hideChoices(); stopUrgent();
  state.started=true; Sfx.init();
  state.scene='front'; state.hover=null; hotLabel.style.display='none';
  if(n>1) prepFor(n,trueEnd);
  startChapter(n,true,trueEnd);
}
/* ---------- 自动字幕：逐句弹出，不需点击、不可跳过 ---------- */
function renderInstant(t){
  const toks=parseText(t); let mode=-1;
  textEl.innerHTML='';
  for(const tk of toks){
    if(tk.mode!==mode){
      const sp=document.createElement('span');
      sp.className=tk.mode===1?'whisper':(tk.mode===2?'blood':'');
      textEl.appendChild(sp); mode=tk.mode;
    }
    (textEl.lastChild||textEl).appendChild(document.createTextNode(tk.ch));
  }
}
function startRant(lines,done,ms){
  clearTimeout(state.rantTimer);
  state.busy=true; state.choosing=false; state.rantActive=true; hideChoices();
  dialog.style.display='block'; cont.style.display='none';
  let i=0;
  function step(){
    if(i>=lines.length){ state.rantActive=false; state.busy=false; if(done) done(); return; }
    const l=lines[i++];
    speaker.textContent=l.n||''; speaker.classList.toggle('empty',!l.n);
    renderInstant(l.t);
    textEl.classList.remove('rantIn'); void textEl.offsetWidth; textEl.classList.add('rantIn');
    Sfx.type();
    state.rantTimer=setTimeout(step,l.ms||ms||1250);
  }
  step();
}
function stopRant(){ clearTimeout(state.rantTimer); state.rantActive=false; state.busy=false; }
/* ---------- 限时：点击物品栏中的指定物品 ---------- */
function startUrgentItem(itemId,seconds,hint,onWin,onLose){
  stopUrgent();
  state.urgent={ itemId, onWin, onLose, active:true, deadline:performance.now()+seconds*1000 };
  urgentHint.textContent=hint; urgentHint.classList.add('on');
  $('timerTxt').textContent='快！点物品栏里的「'+ITEM_DB[itemId].name+'」';
  timerRow.classList.add('on');
  highlightUrgentSlots(itemId);
  state.choiceTimer=setInterval(()=>{
    const u=state.urgent; if(!u||!u.active) return;
    const left=Math.max(0,u.deadline-performance.now());
    timerFill.style.width=(left/(seconds*1000)*100)+'%';
    timerNum.textContent=(left/1000).toFixed(1)+'s';
    timerRow.classList.toggle('danger',left<2200);
    if(left<=0){ const s=u; stopUrgent(); if(s.onLose) s.onLose(); }
  },80);
}
function stopUrgent(){
  if(state.urgent) state.urgent.active=false;
  state.urgent=null;
  clearInterval(state.choiceTimer); state.choiceTimer=null;
  timerRow.classList.remove('on','danger'); timerFill.style.width='100%';
  $('timerTxt').textContent='店长在等你回答';
  urgentHint.classList.remove('on');
  const slots=invEl.children;
  for(let i=0;i<8;i++) slots[i].classList.remove('urgent');
}
function highlightUrgentSlots(id){
  const slots=invEl.children;
  for(let i=0;i<8;i++){
    const it=state.inv[i];
    if(it && it.id===id) slots[i].classList.add('urgent');
  }
}
/* ==================================================================
   9. 对话引擎（逐字 / 灰色小字暗线 / 继续）
   ================================================================== */
/* [[……]] = 灰色小字暗线；<<……>> = 血字 */
function parseText(s){
  const out=[]; let i=0, mode=0;
  while(i<s.length){
    if(s.startsWith('[[',i)){ mode=1; i+=2; continue; }
    if(s.startsWith(']]',i)){ mode=0; i+=2; continue; }
    if(s.startsWith('<<',i)){ mode=2; i+=2; continue; }
    if(s.startsWith('>>',i)){ mode=0; i+=2; continue; }
    out.push({ch:s[i],mode:mode}); i++;
  }
  return out;
}
function play(lines,done){
  state.busy=true; state.choosing=false;
  hideChoices();
  state.lines=lines.map(l=>typeof l==='string'?{n:'',t:l}:l);
  state.li=0; state.onDone=done||null;
  dialog.style.display='block';
  nextLine();
}
function nextLine(){
  if(state.li>=state.lines.length){ finishPlay(); return; }
  const line=state.lines[state.li++];
  if(line.n){ speaker.textContent=line.n; speaker.classList.remove('empty'); }
  else { speaker.textContent=''; speaker.classList.add('empty'); }
  textEl.innerHTML=''; cont.style.display='none';
  state.tokens=parseText(line.t); state.ti=0; state.curMode=-1; state.typing=true;
  state.nextAt=performance.now()+30;
  typeStep(performance.now());
}
function typeStep(now){
  if(!state.typing) return;
  while(state.ti<state.tokens.length && now>=state.nextAt){
    const tk=state.tokens[state.ti++];
    if(tk.mode!==state.curMode){
      const sp=document.createElement('span');
      sp.className=tk.mode===1?'whisper':(tk.mode===2?'blood':'');
      textEl.appendChild(sp); state.curMode=tk.mode;
    }
    const node=textEl.lastChild||textEl;
    node.appendChild(document.createTextNode(tk.ch));
    if(state.ti%3===0) Sfx.type();
    const pause='，。、；：？！—…'.indexOf(tk.ch)>=0?140:('\n'===tk.ch?90:29);
    state.nextAt=now+pause;
  }
  if(state.ti>=state.tokens.length){ state.typing=false; cont.style.display='block'; return; }
  requestAnimationFrame(typeStep);
}
function showAll(){
  if(!state.typing) return;
  while(state.ti<state.tokens.length){
    const tk=state.tokens[state.ti++];
    if(tk.mode!==state.curMode){
      const sp=document.createElement('span');
      sp.className=tk.mode===1?'whisper':(tk.mode===2?'blood':'');
      textEl.appendChild(sp); state.curMode=tk.mode;
    }
    (textEl.lastChild||textEl).appendChild(document.createTextNode(tk.ch));
  }
  state.typing=false; cont.style.display='block';
}
function advance(){
  if(!state.busy) return;
  if(state.typing){ showAll(); return; }
  nextLine();
}
function finishPlay(){
  state.busy=false; state.typing=false;
  const cb=state.onDone; state.onDone=null;
  if(cb) cb();
}
dialog.addEventListener('click',()=>{ if(state.rantActive) return; advance(); });
function uiBlocked(){
  return !titleEl.classList.contains('hidden')||!helpEl.classList.contains('hidden')||
         !endEl.classList.contains('hidden')||!nameClearEl.classList.contains('hidden')||
         !photoCardEl.classList.contains('hidden')||!registerCardEl.classList.contains('hidden')||
         !truthCardEl.classList.contains('hidden')||!plaqueFlipEl.classList.contains('hidden')||
         !peepNoteEl.classList.contains('hidden')||!finalChoiceEl.classList.contains('hidden')||
         !endingCardEl.classList.contains('hidden');
}
document.addEventListener('keydown',e=>{
  if(e.code==='Space'||e.code==='Enter'){
    if(uiBlocked()||state.rantActive) return;
    e.preventDefault(); advance();
  }
});
/* ==================================================================
   10. 选项（含限时倒计时 + 低理智疯癫文字）
   ================================================================== */
function madLabel(label){ return state.sanity<30 && MAD_MAP[label] ? MAD_MAP[label] : label; }
function showChoices(list,seconds,onTimeout){
  state.choosing=true; hideChoices();
  choicesEl.classList.add('on');
  const deadline=performance.now()+seconds*1000;
  if(seconds>0){ timerRow.classList.add('on'); }
  list.forEach(c=>{
    const b=document.createElement('button');
    b.className='choice';
    const mad=state.sanity<30 && !!MAD_MAP[c.label];
    b.textContent=madLabel(c.label);
    if(mad) b.classList.add('mad');
    b.addEventListener('click',()=>{
      if(!state.choosing) return;
      hideChoices();
      state.choosing=false;
      if(mad){
        /* 文字骗了你，动作仍是原来的那个 */
        play([{n:'',t:'[[你明明想点的是「'+c.label+'」。]]'}],()=>c.act());
      } else c.act();
    });
    choicesEl.appendChild(b);
  });
  if(seconds>0){
    clearInterval(state.choiceTimer);
    state.choiceTimer=setInterval(()=>{
      const left=Math.max(0,deadline-performance.now());
      timerFill.style.width=(left/(seconds*1000)*100)+'%';
      timerNum.textContent=(left/1000).toFixed(1)+'s';
      timerRow.classList.toggle('danger',left<2200);
      if(left<=0){
        clearInterval(state.choiceTimer); hideChoices(); state.choosing=false;
        if(onTimeout) onTimeout();
      }
    },80);
  }
}
function hideChoices(){
  clearInterval(state.choiceTimer); state.choiceTimer=null;
  choicesEl.innerHTML=''; choicesEl.classList.remove('on');
  timerRow.classList.remove('on','danger'); timerFill.style.width='100%';
}
/* ==================================================================
   11. 第一章剧情事件
   ================================================================== */
const N={ clerk:'店长（沙哑平淡）', self:'爱无别', inner:'爱无别（心声）', note:'纸条 · 褪色的字', narration:'', };
function opening(){
  play([
    {n:N.narration,t:'雨没有停过。便利店的灯是惨白的，白得像没干透的纸。'},
    {n:N.narration,t:'你站在门口，胸前工牌上是三个字：爱无别。[[爱情的爱，没有的无，别离的别。]]'},
    {n:N.inner,t:'我来找一个人。姐姐，爱无离。[[……找了很久了。久到不像这一辈子。]]'},
    {n:N.clerk,t:FIRST_LINE},
    {n:'',t:'[[（他没抬头。白点似的两只眼睛，一直落在你身上。）]]'}
  ],()=>askRules());
}
/* 店长的提问：8 秒限时；可反复触发，用来验证理智与疯癫文字 */
function askRules(){
  state.flags.askDone=true;
  play([{n:N.clerk,t:'规矩，记住了吗？'}],()=>{
    showChoices([
      {label:'记住了',act:()=>{
        changeSanity(+6);
        play([{n:N.clerk,t:'嗯。补货吧。'},{n:'',t:'[[……你答得太快了。]]'}]);
      }},
      {label:'拒绝回答',act:()=>{
        play([{n:N.clerk,t:'……好。'},{n:'',t:'[[荧光灯亮了一下。他也没有抬头。]]'}]);
      }},
      {label:'上一个店员去哪了？',act:()=>{
        changeSanity(-12);
        play([{n:N.clerk,t:'……'},
              {n:'',t:'[[荧光灯亮了一下。他的眼睛没有动。]]'},
              {n:N.inner,t:'胸口闷了一下。像少了点什么。'}]);
      }}
    ],8,()=>{
      changeSanity(-10);
      play([{n:N.clerk,t:'不说话，也算记住了。'},
            {n:'',t:'[[有人在等你开口。不是他。]]'}]);
    });
  });
}
function onCounter(){
  play([{n:N.clerk,t:'……规矩，记住了吗？'}],()=>{
    showChoices([
      {label:'记住了',act:()=>{ changeSanity(+6); play([{n:N.clerk,t:'嗯。补货吧。'},{n:'',t:'[[……你答得太快了。]]'}]); }},
      {label:'拒绝回答',act:()=>{ play([{n:N.clerk,t:'……好。'},{n:'',t:'[[他重复这句话的时候，语气和上次一模一样。]]'}]); }},
      {label:'上一个店员去哪了？',act:()=>{
        changeSanity(-12);
        play([{n:N.clerk,t:'……'},{n:'',t:'[[荧光灯亮了一下。他的眼睛没有动。]]'},
              {n:N.inner,t:'胸口闷了一下。像少了点什么。'}]);
      }}
    ],8,()=>{ changeSanity(-10); play([{n:N.clerk,t:'不说话，也算记住了。'},{n:'',t:'[[有人在等你开口。不是他。]]'}]); });
  });
}
function onShelf(){
  if(!state.flags.noteRead){
    state.flags.noteRead=true;
    changeSanity(-5);
    play([
      {n:N.narration,t:'货架第三层塞着一张纸条，纸边发潮。[[……纸角折过很多次。]]'},
      {n:N.note,t:'这里可以换掉所有痛苦。代价是——没人再记得你。'},
      {n:'',t:'[[下面还有一行，被水洇开了：「有人已经替你付过了。」]]'},
      {n:N.inner,t:'……谁会写这种东西。放回去了。手指有点凉。'}
    ]);
  }else{
    play([{n:N.narration,t:'纸条还在原位。字好像比刚才多了一点。[[……别数。]]'}]);
  }
}
function onPlaque(){
  state.flags.plaqueStares++;
  if(state.flags.plaqueStares===1){
    play([
      {n:N.narration,t:'三块空白木牌挂在墙上，钉子很新。没有名字。'},
      {n:'',t:'[[……空着的位置，刚好三个。]]'}
    ]);
  }else{
    changeSanity(-12);
    play([
      {n:N.inner,t:'你又看了一眼。木牌上什么都没有。'},
      {n:N.narration,t:'……真的什么都没有吗？'},
      {n:'',t:'[[……无……别……]]'},
      {n:'',t:'[[（别看了。）]]'}
    ]);
  }
}
function onClock(){
  play([{n:N.narration,t:'挂钟指着 23:00。秒针不动。[[……你进来多久了？]]'}]);
}
function onCrates(){
  if(state.chapter>=2 && !state.ch2.gotMilk){
    state.ch2.gotMilk=true;
    giveItem('milk');
    play([
      {n:N.narration,t:'纸箱最底下有一盒牛奶。日期被刮掉了。'},
      {n:'',t:'[[……谁放进来的？]]'},
      ...(state.ch2.milkPending
        ? [{n:'',t:'[[……拿去吧。她等着。]]'}]
        : [{n:'',t:'[[……还没过期吧？]]'}])
    ],()=>{ if(state.ch2.milkPending) toastMsg('回前厅，把牛奶递给她'); });
  } else {
    play([{n:N.narration,t:'纸箱都是空的，封条却贴得很整齐。[[……像刚被人搬空。]]'}]);
  }
}
function onFridge(){
  state.flags.fridgeSeen=true;
  if(state.chapter>=2 && !state.ch2.gotHeart){
    state.ch2.gotHeart=true;
    giveItem('heart');
    play([
      {n:N.narration,t:'冷藏柜最里层，多了一颗猪心。还在渗水。'},
      {n:'',t:'[[……谁放进来的？刚才明明是空的。]]'},
      {n:N.inner,t:'……先拿着。[[（别问。）]]'}
    ],()=>{ if(state.ch2.faceless==='idle') toastMsg('货架那位，也许要这个'); });
  } else {
    play([{n:N.narration,t:'冷藏柜空着，只有一层白霜。[[……还没到货。]]'}]);
  }
}
/* 拾取：铜镇纸 */
function onPaperweight(){
  if(state.flags.gotPaperweight) return;
  state.flags.gotPaperweight=true;
  giveItem('paperweight');
  play([
    {n:N.narration,t:'工作台上压着一叠空白单据。铜镇纸，沉得不像这个价位的店会有的东西。'},
    {n:'',t:'[[……谁留的？]]'}
  ],maybeFinishChapter);
}
/* 拾取：第一枚发卡（顺序不限，两件齐全才收束） */
function onHairpin(){
  if(state.flags.gotHairpin) return;
  state.flags.gotHairpin=true;
  giveItem('hairpin');
  play([
    {n:N.narration,t:'角落里有一枚发卡，银的，齿断了一根。[[……有点眼熟。别想了。]]'}
  ],maybeFinishChapter);
}
/* 两件齐 → 独白 → 回前厅 → 章末卡 */
function maybeFinishChapter(){
  if(!(state.flags.gotPaperweight && state.flags.gotHairpin) || state.flags.ended) return;
  state.flags.ended=true;
  play([
    {n:N.self,t:'谁的东西？好像有点眼熟……算了，先补货。'},
    {n:'',t:'[[（把发卡放进口袋时，手抖了一下。）]]'}
  ],()=>{
    Sfx.door();
    state.scene='front'; backBtn.style.display='none';
    state.hover=null; hotLabel.style.display='none';
    setTimeout(()=>showChapterEnd(1),420);
  });
}
/* 仓库门 / 返回 */
function enterStock(){
  Sfx.door();
  state.scene='stock'; state.hover=null; hotLabel.style.display='none';
  play([
    {n:N.narration,t:'门轴很轻，像被人经常推开。[[……比你还熟。]]'},
    ...(state.chapter>=2
      ? [{n:N.narration,t:'门后多了一段向下的台阶，冷光从底下渗上来。[[……以前没有。]]'}]
      : [])
  ]);
}
function leaveStock(){
  Sfx.door();
  state.scene='front'; state.hover=null; hotLabel.style.display='none';
  play([
    {n:N.narration,t:'你回到前厅。雨声还在。[[……灯比刚才白了一点。]]'},
    ...(state.chapter>=2 && state.ch2.grandma==='waiting'
      ? [{n:'',t:'[[……她还站在柜台前，没走。]]'}]
      : [])
  ]);
}
/* ==================================================================
   11-B. 第二章：工牌收集（冥币老太 / 无脸女 / 镜子 / 名字栏清空）
   ================================================================== */
N.grandma='冥币老太'; N.faceless='无脸女'; N.mirror='镜中人';
N.shade='人影（疯话）'; N.newClerk='新店长（你）'; N.sister='姐姐的字迹';
function startChapter2(fromJump){
  state.chapter=2;
  state.ch2.enabled=true;
  state.flags.ended=false;
  renderHud();
  if(fromJump){
    if(!hasItem('paperweight')) giveItem('paperweight');
    if(!hasItem('hairpin')) giveItem('hairpin');
    state.flags.gotPaperweight=true; state.flags.gotHairpin=true;
    state.scene='front'; state.hover=null; hotLabel.style.display='none';
  }
  play([
    {n:N.narration,t:'钟还是 23:00。雨还在下。'},
    {n:N.narration,t:'柜台上的登记簿自己翻了一页。你没碰它。[[……第二轮，开始了。]]'},
    {n:N.clerk,t:'今晚有客人。'},
    {n:'',t:'[[（他好像一直在等这一句。）]]'},
    {n:N.inner,t:'工牌。得把今晚的工牌收齐。[[……谁规定的？]]'}
  ]);
}
/* ---------- 收银台：冥币老太（姐姐形态之一：想塞钱给弟弟） ---------- */
function onCounterCh2(){
  play([
    {n:N.clerk,t:'牌子收得怎么样了？'},
    {n:'',t:'[[……他没问你收的是谁的牌子。]]'}
  ]);
}
function onGrandma(){
  const c=state.ch2;
  if(c.grandma==='done'){ onCounterCh2(); return; }
  if(c.grandma==='waiting'){
    if(hasItem('milk')) grandmaChoices();
    else play([{n:N.narration,t:'她还站在那儿。手里的冥币没放下。[[……她一直在等你回来。]]'}],()=>grandmaChoices());
    return;
  }
  c.grandma='waiting';
  play([
    {n:N.narration,t:'门铃没响。柜台前已经站了个老太太，背驼得很低，手里攥着一叠黄纸。'},
    {n:'',t:'[[……她把钱往你这边推，像怕你路上没钱。]]'},
    {n:N.grandma,t:'夜班辛苦。拿着，别嫌少。'},
    {n:'',t:'[[……和之前那个一样，总觉得你会饿。]]'},
    {n:'',t:'[[（黄纸上是烧给死人的钱。）]]'}
  ],()=>grandmaChoices());
}
function grandmaChoices(){
  showChoices([
    {label:'收下',act:()=>{ changeSanity(-15); finishGrandma('收下'); }},
    {label:'拒绝',act:()=>{ changeSanity(-10); state.ch2.rotten=true; finishGrandma('拒绝'); }},
    {label:hasItem('milk')?'把过期牛奶递给她':'去仓库拿过期牛奶',act:()=>{
      if(hasItem('milk')){ removeItem('milk'); changeSanity(+5); finishGrandma('牛奶'); }
      else goGetMilk();
    }}
  ],0,null);
}
function goGetMilk(){
  state.ch2.milkPending=true;
  play([
    {n:N.self,t:'……我去仓库看看，有没有能给她喝的。'},
    {n:'',t:'[[……她在你背后，没跟上来。]]'}
  ],()=>{
    Sfx.door(); state.scene='stock'; state.hover=null; hotLabel.style.display='none';
    toastMsg('仓库：纸箱堆里有东西');
  });
}
function finishGrandma(how){
  const c=state.ch2;
  if(c.grandma==='done') return;
  c.grandma='done'; c.milkPending=false;
  giveBadge('守夜人');
  const extra=[];
  if(how==='拒绝') extra.push({n:'',t:'[[（你没接。工牌却已经在口袋里了。）]]'});
  if(how==='牛奶') extra.push({n:'',t:'[[（她把牛奶攥在手里，一直没喝。）]]'});
  play([
    {n:N.grandma,t:'你是个好店员……和之前那个一样好。'},
    {n:'',t:'[[……和之前那个一样好。]]'},
    {n:'',t:'[[……她叫的是谁？]]'},
    ...extra,
    {n:N.narration,t:'她的影子淡下去，像被水洇开。柜台上留着一块刻名工牌：守夜人。'}
  ],maybeEndCh2);
}
/* ---------- 货架：无脸女（姐姐形态之二：脸被剥夺，血字是提醒） ---------- */
function onFaceless(){
  const c=state.ch2;
  if(c.faceless==='done'){ onShelf(); return; }
  play([
    {n:N.narration,t:'货架前站着个女人。长发。脸是空白的——不是被遮住，是没有。'},
    {n:'',t:'[[……脸被拿走了。]]'},
    {n:N.narration,t:'她用指甲刮柜台，一下，一下。柜台上慢慢浮出一行红字。'},
    {n:'',t:'<<『你也是假的』>>'},
    {n:'',t:'[[……她是在提醒你。]]'},
    {n:'',t:'[[……无……别……]]'},
    {n:N.faceless,t:'……猪心。有吗。'}
  ],()=>facelessChoices());
}
function facelessChoices(){
  showChoices([
    {label:hasItem('heart')?'给猪心':'给猪心（冷藏柜里还有）',act:()=>{
      if(hasItem('heart')){ removeItem('heart'); finishFaceless('heart'); }
      else play([{n:N.narration,t:'你手上没有。[[……她好像早就知道。]]'}],()=>facelessChoices());
    }},
    {label:'说卖完了',act:()=>{
      play([
        {n:N.self,t:'「卖完了。」你听见自己这么说。'},
        {n:'',t:'[[……她抬起那张空白的脸。]]'}
      ],()=>showChoices([
        {label:'躲进厕所',act:()=>hideInToilet()},
        {label:'愣在原地',act:()=>facelessWrong(false)},
        {label:'问她要什么',act:()=>facelessWrong(false)},
        {label:'报警',act:()=>facelessWrong(false)}
      ],8,()=>facelessWrong(true)));
    }}
  ],0,null);
}
function finishFaceless(how){
  const c=state.ch2;
  if(c.faceless==='done') return;
  c.faceless='done';
  if(!hasItem('hammer')) giveItem('hammer');
  c.gotHammer=true;
  giveBadge('妇人');
  const desc = how==='heart'  ? '她接过猪心，双手捧着，像捧着什么会凉掉的东西。'
             : how==='toilet' ? '你从隔间出来时，她已经不在了。台面上留着工牌和一把铁锤。'
             : '她退开了。柜台下滚出一把铁锤，柄上缠着旧胶布。';
  play([
    {n:N.narration,t:desc},
    {n:'',t:'[[……她的手指是凉的。]]'},
    {n:'',t:'[[……无……别……]]'},
    {n:N.narration,t:'工牌刻着「妇人」。铁锤也在。[[……两样都像是提前放好的。]]'}
  ],maybeEndCh2);
}
function facelessWrong(timeout){
  changeSanity(-30);
  state.ch2.rotten=true;
  play([
    {n:N.narration,t:timeout?'你没动。八秒过去了。':'你动错了。'},
    {n:'',t:'[[……她凑得很近。空白的脸上，什么都没有。]]'},
    {n:N.narration,t:'货架上的东西开始变软、发暗，像放坏的内脏。'},
    {n:'',t:'[[……别看货架。]]'}
  ],()=>finishFaceless('wrong'));
}
function hideInToilet(){
  Sfx.door(); state.scene='toilet'; state.hover=null; hotLabel.style.display='none';
  play([
    {n:N.narration,t:'你退进厕所，把隔间门带上。外面刮柜台的声音停了。'},
    {n:'',t:'[[……她没有跟过来。]]'},
    {n:N.inner,t:'隔着门板，听见很轻的一句：「……别怕。」[[……是谁说的？]]'}
  ],()=>toastMsg('水箱后面好像有东西'));
}
function onTank(){
  if(state.ch2.toiletDone){ play([{n:N.narration,t:'水箱后面空了。[[……只剩一圈灰。]]'}]); return; }
  state.ch2.toiletDone=true;
  giveItem('hammer'); state.ch2.gotHammer=true;
  play([
    {n:N.narration,t:'水箱后面摸出一把铁锤，柄上缠着旧胶布。'},
    {n:'',t:'[[……有人替你藏在这儿的。]]'}
  ],()=>{ state.scene='front'; finishFaceless('toilet'); });
}
function leaveToilet(){
  Sfx.door(); state.scene='front';
  play([{n:N.narration,t:'你推门回前厅。雨声又回来了。[[……刚才那句别怕，还在耳朵里。]]'}],
    ()=>{ if(state.ch2.faceless!=='done') finishFaceless('toilet'); });
}
/* ---------- 仓库 → 地下室 → 镜子（姐姐形态之三：慢半拍的是她） ---------- */
function enterBasement(){
  Sfx.door(); state.scene='basement'; state.hover=null; hotLabel.style.display='none';
  play([
    {n:N.narration,t:'台阶往下，灯只有一颗裸灯泡。空气比上面干。'},
    {n:'',t:'[[……这里不该在便利店下面。]]'},
    {n:N.narration,t:'台阶尽头是一面镜子。镜子里有个你，慢半拍。'},
    {n:'',t:'[[……不。是慢的那一个，在等你先动。]]'}
  ]);
}
function leaveBasement(){
  Sfx.door(); state.scene='stock';
  play([{n:N.narration,t:'你爬回仓库。冷光还在。[[……镜子里少了一个人。]]'}]);
}
function onMirror(){
  if(state.ch2.mirror==='broken'){
    play([{n:N.narration,t:'镜子只剩一个黑窟窿，和满地碎玻璃。[[……她不在里面了。]]'}]);
    return;
  }
  play([
    {n:N.narration,t:'你抬手。镜子里的手慢了半拍才抬起来。'},
    {n:'',t:'[[……姐……在镜子里……]]'},
    {n:'',t:'[[……别砸。]]'},
    {n:N.inner,t:'……不对。哪里不对。'}
  ],()=>mirrorChoices());
}
function mirrorChoices(){
  showChoices([
    {label:'反驳',act:()=>{
      changeSanity(-10);
      play([{n:N.inner,t:'「你不是我。」'},
            {n:'',t:'[[……她张了张嘴，没有声音。]]'},
            {n:'',t:'[[……慢半拍的，其实是你。]]'}],()=>mirrorChoices());
    }},
    {label:'沉默',act:()=>{
      changeSanity(-5);
      play([{n:N.narration,t:'你不说话。镜中人慢慢把脸贴到镜面上。'},
            {n:'',t:'[[……她把手贴在玻璃上。你的手没有抬。]]'}],()=>mirrorClose());
    }},
    {label:hasItem('hammer')?'用铁锤砸镜':'用铁锤砸镜（没有铁锤）',act:()=>{
      if(hasItem('hammer')) breakMirror();
      else play([{n:N.inner,t:'你手里没有铁锤。[[……她好像松了口气。]]'}],()=>mirrorChoices());
    }}
  ],0,null);
}
function mirrorClose(){
  showChoices([
    {label:'后退',act:()=>play([{n:N.narration,t:'你后退一步。她也退了一步，慢半拍。'}],()=>mirrorChoices())},
    {label:'抬手贴上去',act:()=>{
      changeSanity(-8);
      play([{n:N.narration,t:'你抬手贴住玻璃。两边同时抬的。'},
            {n:'',t:'[[……她慢了半拍。你也是。]]'}],()=>mirrorChoices());
    }},
    {label:'用铁锤砸镜',act:()=>{
      if(hasItem('hammer')) breakMirror();
      else play([{n:N.inner,t:'你手里没有铁锤。'}],()=>mirrorChoices());
    }}
  ],5,()=>{
    changeSanity(-8);
    play([{n:'',t:'[[……五秒。你没动。她也没有。]]'}],()=>mirrorChoices());
  });
}
function breakMirror(){
  const c=state.ch2;
  if(c.mirror==='broken') return;
  c.mirror='broken'; c.crackAt=state.t;
  Sfx.shatter();
  flash.className=''; void flash.offsetWidth; flash.className='white';
  changeSanity(-15);
  giveBadge('无'); giveBadge('别');
  play([
    {n:N.narration,t:'铁锤落下去的时候，镜面没有声音。只有光碎了。'},
    {n:'',t:'[[……姐……]]'},
    {n:'',t:'[[（雨声停了一瞬。）]]'},
    {n:N.narration,t:'碎片里滚出两块工牌，刻着「无」和「别」。名字一栏，正在变空。'}
  ],()=>nameClearAnim());
}
/* ---------- 名字栏清空 UI 动画 ---------- */
function nameClearAnim(){
  state.ch2.nameCleared=true;
  const names=state.badgeNames.slice(0,6);
  ncGrid.innerHTML='';
  for(let i=0;i<6;i++){
    const d=document.createElement('div');
    d.className='ncSlot'+(i>=names.length?' emptySlot':'');
    d.innerHTML='<span class="ncNo">NO.'+(i+1)+'</span><span class="ncName">'+(names[i]||'——')+'</span><span class="ncWipe"></span>';
    ncGrid.appendChild(d);
  }
  ncLog.innerHTML='<span>姓名栏正在清空……</span>';
  ncGo.style.display='none';
  nameClearEl.classList.remove('hidden');
  const slots=ncGrid.children;
  let step=0;
  function tick(){
    if(step<names.length){
      const slot=slots[step];
      slot.classList.add('clearing','cleared');
      const nm=slot.querySelector('.ncName');
      if(nm) nm.textContent='——';       // 不依赖 CSS 动画，确定性清空
      const p=document.createElement('span');
      p.textContent='……第 '+(step+1)+' 位　「'+names[step]+'」　已抹除';
      ncLog.appendChild(p);
      step++;
      setTimeout(tick,620);
    }else{
      const a=document.createElement('span'); a.textContent='姓名栏：空。'; ncLog.appendChild(a);
      const b=document.createElement('span'); b.textContent='……第 6 块工牌，在你身上。'; ncLog.appendChild(b);
      ncGo.style.display='inline-block';
    }
  }
  setTimeout(tick,520);
}
function drawPhoto(){
  const c=photoCv.getContext('2d');
  c.fillStyle='#c9c9c0'; c.fillRect(0,0,96,60);
  c.fillStyle='#4a4a46'; c.fillRect(0,36,96,24);
  c.fillStyle='#b8b8ae'; for(let i=0;i<6;i++) c.fillRect(i*18+2,47,10,1);
  c.fillStyle='#1b1b1a'; c.fillRect(26,26,46,13); c.fillRect(33,20,28,8);
  c.fillStyle='#2e2e2b'; c.fillRect(39,22,13,5);
  c.fillStyle='#111'; c.fillRect(30,24,8,8); c.fillRect(60,24,8,8);
  c.fillStyle='#2a2a28'; c.fillRect(82,27,4,11);
  c.strokeStyle='rgba(40,40,40,.45)'; c.lineWidth=1;
  for(let i=0;i<24;i++){ const x=(i*17)%96,y=(i*11)%36; c.beginPath(); c.moveTo(x,y); c.lineTo(x-2,y+6); c.stroke(); }
  c.fillStyle='rgba(20,20,20,.16)';
  for(let i=0;i<90;i++) c.fillRect((i*37)%96,(i*23)%60,1,1);
}
function showPhoto(){
  drawPhoto();
  photoBack.textContent='（正面：雨夜的车祸现场。）';
  $('photoWhisper').textContent='……照片上，好像少了一个人。';
  photoFlip.style.display='inline-block';
  photoTake.style.display='none';
  photoCardEl.classList.remove('hidden');
}
/* ---------- 地下室 / 厕所的次要热点 ---------- */
function onShards(){
  play([{n:N.narration,t:state.ch2.mirror==='broken'
    ? '碎玻璃里映出很多张脸，都不是你的。[[……每一张都慢半拍。]]'
    : '地上早就有几片碎玻璃，边都磨旧了。[[……以前也碎过。]]'}]);
}
function onNotice(){
  play([{n:N.narration,t:'墙上一张旧告示，字被水泡没了。[[……别问上一个店员去哪了。]]'}]);
}
function onSink(){
  play([{n:N.narration,t:'洗手台上面的镜面被拆走了，只剩四个螺丝孔。[[……这里本来也有镜子。]]'}]);
}
/* ---------- 返回按钮 / 第二章章末判定 ---------- */
function updateBack(){
  if(state.scene==='front'){ backBtn.style.display='none'; return; }
  backBtn.style.display='block';
  backBtn.textContent = state.scene==='basement'?'← 回仓库':(state.chapter>=3?'← 回前厅':'← 返回前厅');
}
function goBack(){
  if(state.busy||state.choosing) return;
  if(state.scene==='stock') leaveStock();
  else if(state.scene==='basement') leaveBasement();
  else if(state.scene==='toilet') leaveToilet();
  else if(state.scene==='chamber') leaveChamber();
}
function maybeEndCh2(){
  const c=state.ch2;
  if(c.ended || !c.enabled) return;
  if(c.mirror==='broken' && c.gotPhoto && state.badgeNames.length>=4){
    c.ended=true;
    setTimeout(()=>showChapterEnd(2),480);
  }
}
/* 选中物品后点热点：第一、二章扩展钩子
   返回 true 表示「使用」已消费这次点击；返回 false 则热点按原事件响应，不挡路。
   后续章节在此扩展：
     发卡 → 疯癫人影（真结局条件）／铁锤 → 镜子／铜镇纸 → 5 秒限时点击
     过期牛奶 → 冥币老太／猪心 → 无脸女／六块工牌 → 收银台名册 */
function tryUseItem(h){
  const it=state.inv[state.selected];
  if(!it) return false;
  const c=state.ch2;
  /* 第一章暗线：手持发卡凝视空白木牌 */
  if(it.id==='hairpin' && h.id==='plaque'){
    play([{n:N.narration,t:'你捏着发卡，抬头看那三块空木牌。'},
          {n:'',t:'[[……齿断的那一截，和牌上的划痕像是同一副手留下的。]]'}]);
    return true;
  }
  /* 第三章：先对人影使用发卡（真结局条件之一），多出一句隐藏台词 */
  if(it.id==='hairpin' && h.id==='shade' && state.ch3.phase!=='dead'){
    if(state.ch3.usedHairpin){
      play([{n:'',t:'[[……他不说话了。只是把那枚发卡，攥得更紧。]]'}]);
      return true;
    }
    state.ch3.usedHairpin=true;
    play([
      {n:N.narration,t:'你蹲下来，把发卡递过去。他没有接，只是攥紧了自己手里那一枚。'},
      {n:N.shade,t:'姐……姐在镜子里……别砸……'},
      {n:'',t:'[[……他攥着的那枚，齿也断了一根。]]'},
      {n:'',t:'[[……他认得这东西。他也认得你。]]'},
      {n:'',t:'[[（你好像听懂了，又好像没有。）]]'}
    ]);
    return true;
  }
  /* 第二章：选中后点对应热点＝使用 */
  if(it.id==='milk' && h.id==='counter' && state.chapter>=2 && c.grandma!=='done'){
    removeItem('milk'); changeSanity(+5); finishGrandma('牛奶'); return true;
  }
  if(it.id==='heart' && h.id==='shelf' && state.chapter>=2 && c.faceless!=='done'){
    removeItem('heart'); finishFaceless('heart'); return true;
  }
  if(it.id==='hammer' && h.id==='mirror' && c.mirror!=='broken'){
    breakMirror(); return true;
  }
  return false;
}
/* 热点总分发 */
function onCounterDispatch(){
  if(state.ending) return;
  if(state.chapter>=5) return showFinalChoice();
  if(state.chapter===4) return onRegister();
  if(state.chapter===3) return onCounterCh3();
  if(state.chapter>=2 && state.ch2.enabled) return onGrandma();
  return onCounter();
}
function onHotspot(h){
  if(state.busy||state.choosing||!state.started) return;
  if(state.urgent && state.urgent.active) return;   /* 限时点物品栏期间，画布热点锁住 */
  if(state.selected>=0 && tryUseItem(h)) return;
  const ch2 = state.chapter>=2 && state.ch2.enabled;
  switch(h.id){
    case 'counter': onCounterDispatch(); break;
    case 'backdoor': onBackDoor(); break;
    case 'shade': onShade(); break;
    case 'plaqueRow': onPlaqueRow(); break;
    case 'stain': onStain(); break;
    case 'chamberOut': leaveChamber(); break;
    case 'shelf':   (ch2 && state.ch2.faceless!=='done')?onFaceless():onShelf(); break;
    case 'plaque':  onPlaque(); break;
    case 'clock':   onClock(); break;
    case 'door':    state.chapter===3?enterChamber():enterStock(); break;
    case 'paperweight': onPaperweight(); break;
    case 'hairpin': onHairpin(); break;
    case 'fridge':  onFridge(); break;
    case 'crates':  onCrates(); break;
    case 'stairs':  enterBasement(); break;
    case 'mirror':  onMirror(); break;
    case 'shards':  onShards(); break;
    case 'notice':  onNotice(); break;
    case 'stairsUp':leaveBasement(); break;
    case 'tank':    onTank(); break;
    case 'sink':    onSink(); break;
    case 'doorOut': leaveToilet(); break;
  }
}
/* ==================================================================
   11-C. 第三章：红光偏室 · 击杀上一轮自己
   ================================================================== */
N.newKeeper='新掌柜（爱无别）';
/* 疯话：逐句自动弹出，不需点击、不可跳过 */
const RANT = [
  {n:N.shade,t:'……别捡牌子……',ms:1050},
  {n:N.shade,t:'……他不是店长……',ms:1050},
  {n:N.shade,t:'……你就是我……我就是你……',ms:1200},
  {n:N.shade,t:'……我全想起来了……每一次……',ms:1200},
  {n:N.shade,t:'……全是同一个……',ms:1000},
  {n:N.shade,t:'……杀了我……',ms:950},
  {n:N.shade,t:'……下一次，轮到你忘……',ms:1250},
  {n:'',t:'[[（他手里攥着一枚发卡。齿断了一根。）]]',ms:1300},
  {n:'',t:'[[……每一次，她都站在门后，想拦住你。]]',ms:1400}
];
function startChapter3(fromJump,opt){
  state.chapter=3; state.ch3.enabled=true; state.flags.ended=false;
  state.scene='chamber'; state.hover=null; hotLabel.style.display='none';
  renderHud();
  play([
    {n:N.narration,t:'仓库最里头还有一扇门。门后是红光，像谁把灯泡浸在血里。'},
    {n:'',t:'[[……这扇门，你进来时没有。]]'},
    {n:N.narration,t:'地中央蹲着一个人影，背对着你，一下一下地抽搐。'},
    {n:'',t:'[[……他在说话。不是对你说的，是对着上一轮的自己说的。]]'},
    {n:N.inner,t:'……又是疯子。先把牌子收齐。'}
  ],()=>{
    state.ch3.phase='raving';
    startRant(RANT,()=>shadeStandoff(),1150);
  });
}
function onCounterCh3(){
  play([
    {n:N.clerk,t:'偏室里的，处理完了？'},
    {n:'',t:'[[……他没说「处理谁」。]]'},
    {n:N.inner,t:'……你怎么知道有偏室。'}
  ]);
}
function onShade(){
  if(state.ch3.phase==='dead'){
    play([{n:N.narration,t:'黑雾还没散尽。[[……他刚才坐的那块地，是温的。]]'}]);
    return;
  }
  if(state.ch3.phase==='standoff'){ shadeLunge(); return; }
  play([
    {n:N.narration,t:'你靠近一步。他抖得更厉害了，指甲在地上刮出细白的痕。'},
    {n:'',t:'[[……他嘴里反复念着同一句，像卡住的带子。]]'},
    {n:'',t:'[[（口袋里的发卡，硌了一下手心。）]]'}
  ]);
}
function onPlaqueRow(){
  play([
    {n:N.narration,t:'墙上四块空白木牌，钉子很新。没有名字。'},
    {n:'',t:'[[……和前厅那三块，是同一副手钉的。]]'},
    {n:'',t:'[[……空着的位置，好像在等谁来填。]]'}
  ]);
}
function onStain(){
  play([
    {n:N.narration,t:'地上一道旧痕迹，擦过很多次，没擦掉。'},
    {n:'',t:'[[……形状，和你现在站的位置一模一样。]]'}
  ]);
}
function leaveChamber(){
  Sfx.door(); state.scene='front'; state.hover=null; hotLabel.style.display='none';
  play([{n:N.narration,t:'你退回前厅。红光被门切断，雨声又回来了。[[……他还在里面说着。]]'}]);
}
/* 疯话播完后的自由窗口：可先对人影使用发卡（真结局条件），也可直接推进 */
function shadeStandoff(){
  state.ch3.phase='standoff';
  play([
    {n:N.narration,t:'他不说了。蹲在那里，攥着手里那枚东西，等你先动。'},
    {n:'',t:'[[……他手里，是一枚发卡。齿也断了一根。]]'},
    {n:N.inner,t:'……他到底在等什么。[[（口袋里那枚，硌得手心生疼。）]]'},
    {n:'',t:'[[▸ 选中「发卡」点他，或者直接点他。]]'}
  ],()=>{ toastMsg('▸ 点人影继续｜选中发卡点他有暗线'); });
}
function enterChamber(){
  Sfx.door(); state.scene='chamber'; state.hover=null; hotLabel.style.display='none';
  play([{n:N.narration,t:'你又推开那扇红光的门。[[……他还在里面等你。]]'}]);
}
function shadeLunge(){
  state.ch3.phase='lunging'; Sfx.rumble();
  play([
    {n:N.narration,t:'人影突然不抖了。他慢慢转过头，白点似的一只眼睛，直直落在你身上。'},
    {n:'',t:'[[……他认出你了。]]'},
    {n:N.narration,t:'下一秒，他扑了过来。'}
  ],()=>{
    startUrgentItem('paperweight',5,
      '▾ 5 秒内点击下方物品栏里的【铜镇纸】！',
      ()=>killShade(true),
      ()=>killShade(false));
  });
}
function killShade(onTime){
  if(state.ch3.killed) return;
  state.ch3.killed=true; state.ch3.phase='dead'; state.ch3.mistAt=state.t;
  Sfx.shatter();
  changeSanity(onTime?-10:-25);
  flash.className=''; void flash.offsetWidth; flash.className='red';
  const lead = onTime
    ? '你抄起铜镇纸砸下去。他没躲，像是等这一下等了很久。'
    : '你没来得及。他把你扑倒在地——然后自己不动了。';
  play([
    {n:N.narration,t:lead},
    {n:N.narration,t:'他倒下去，脸上竟是解脱的样子。'},
    {n:N.shade,t:'又……开始了。'},
    {n:'',t:'[[……他又说了一遍。上一轮，他也说过。]]'},
    {n:'',t:'[[……「又」。]]'},
    {n:N.narration,t:'身体化成一团黑雾，贴着地面散开。地上留下最后一块工牌，和一枚发卡。'},
    {n:'',t:'[[……发卡的齿，也断了一根。]]'}
  ],()=>{
    giveBadge('前任');
    state.ch3.hairpin2=true;
    giveItem('hairpin');
    play([
      {n:N.self,t:'我除掉了一个害人的疯鬼……对吧？'},
      {n:'',t:'[[（没有人回答。）]]'},
      {n:'',t:'[[……工牌的名字栏是空的。和你胸前那块，一样。]]'}
    ],maybeEndCh3);
  });
}
function maybeEndCh3(){
  const c=state.ch3;
  if(c.ended || !c.enabled) return;
  if(c.killed && state.badgeNames.length>=5 && hairpinCount()>=2){
    c.ended=true;
    setTimeout(()=>showChapterEnd(3),480);
  }
}
/* ==================================================================
   11-D. 第四章：名册真相（五条全屏字幕 + 木牌翻转）
   ================================================================== */
const TRUTHS = [
  '你没有姐姐的线索。\n「找姐姐」只是执念拼出来的幻觉。',
  '店里消散的幽灵、顾客、疯癫人影——\n全是历轮轮回里，你自己的碎片。',
  '你杀死的疯癫人影，是上一轮恢复全部记忆的你自己。\n他认出了你，但已经疯了。',
  '你早就没有名字。\n这一轮入局，是轮到你去清理上一任。',
  '柜台后的店长，也是你自己。\n只是走到了轮回的终点。'
];
function startChapter4(fromJump,opt){
  state.chapter=4; state.ch4.enabled=true;
  state.scene='front'; state.hover=null; hotLabel.style.display='none';
  renderHud();
  play([
    {n:N.narration,t:'灯比刚才更白。白得像纸，像还没写字的名册。'},
    {n:N.narration,t:'胸前的工牌沉了一点。牌子，快凑齐了。'},
    {n:'',t:'[[……第六块，一直挂在你自己身上。]]'},
    {n:N.clerk,t:'牌子齐了，就过来吧。'},
    {n:'',t:'[[（他第一次，主动叫你过去。）]]'}
  ]);
}
function onRegister(){
  const c=state.ch4;
  if(c.register){
    play([{n:N.narration,t:'名册还摊着，停在空白那一页。[[……等你写完。]]'}]);
    return;
  }
  if(state.badgeNames.length===5){
    play([
      {n:N.clerk,t:'还差一块。'},
      {n:'',t:'[[……他看着你的胸口。]]'},
      {n:N.clerk,t:'第六块，一直挂在你身上。你从来没低头看过。'}
    ],()=>{ giveBadge('爱无别'); openRegister(); });
    return;
  }
  if(state.badgeNames.length<5){
    play([{n:N.clerk,t:'还差牌子。[[……去收齐。]]'}]);
    return;
  }
  openRegister();
}
function openRegister(){
  state.ch4.register=true;
  Sfx.door();
  play([
    {n:N.narration,t:'店长翻开黑皮名册。纸页自己往回翻，名字一行行滚过去，快得看不清。'},
    {n:'',t:'[[……每一个名字，你都觉得眼熟。]]'},
    {n:N.narration,t:'最后停在一页——空白。一个字都没有。'},
    {n:N.clerk,t:'第一页，你自己看。'}
  ],()=>showRegister());
}
function showRegister(){
  regNames.innerHTML=''; regBlank.textContent='　';
  regPin.style.display='block'; regTake.style.display='inline-block';
  regGo.style.display='none';
  regWhisper.textContent='……名字滚得很快。每一个，你都觉得眼熟。';
  registerCardEl.classList.remove('hidden');
  const pool=['守夜人','妇人','无','别','前任','爱无别','爱无离','爱无别','守夜人','爱无别'];
  let i=0;
  clearInterval(state.subTimer);
  state.subTimer=setInterval(()=>{
    const n=document.createElement('span'); n.className='rn';
    n.textContent='· '+pool[i%pool.length]+'　';
    regNames.appendChild(n);
    if(regNames.children.length>5) regNames.removeChild(regNames.firstChild);
    i++;
    if(i>=26){
      clearInterval(state.subTimer);
      regNames.innerHTML='<span class="rn">· ……</span>';
      regBlank.textContent='（空白页 · 无人登记）';
      regWhisper.innerHTML='……名字停了。<span class="whisper">停在空白页。</span>';
      regGo.style.display='inline-block';
    }
  },110);
}
function takeRegisterHairpin(){
  if(state.ch4.registerHairpin) return;
  state.ch4.registerHairpin=true;
  regPin.style.display='none';
  giveItem('hairpin');
  regWhisper.textContent='……名册第一页，夹着她的发卡。';
}
function onRegGo(){
  clearInterval(state.subTimer);
  registerCardEl.classList.add('hidden');
  if(!state.ch4.registerHairpin){ state.ch4.registerHairpin=true; giveItem('hairpin'); }
  showTruth();
}
function showTruth(){
  state.ch4.truthDone=false;
  truthCardEl.classList.remove('hidden');
  let i=0; const DUR=2700;
  function step(){
    if(i>=TRUTHS.length){
      clearTimeout(state.truthTimer);
      truthFill.style.width='100%';
      state.ch4.truthDone=true;
      setTimeout(()=>{ truthCardEl.classList.add('hidden'); showPlaqueFlip(); },700);
      return;
    }
    const idx=i++;
    truthNo.textContent=String(idx+1).padStart(2,'0')+' / 05';
    truthText.textContent=TRUTHS[idx];
    truthText.classList.remove('in'); void truthText.offsetWidth; truthText.classList.add('in');
    truthFill.style.width=(idx/5*100)+'%';
    Sfx.rumble();
    state.truthTimer=setTimeout(step,DUR);
  }
  step();
}
/* 点击不改变进度，只给一句「躲不掉」的反馈 */
truthCardEl.addEventListener('click',()=>{
  const tip=truthCardEl.querySelector('.truthTip');
  tip.textContent='……躲不掉的';
  setTimeout(()=>{ tip.textContent='不 可 跳 过'; },700);
});
function showPlaqueFlip(){
  state.ch4.plaquesTurned=true;
  pfRow.innerHTML=''; pfRow.classList.remove('turn');
  pfHead.textContent='墙上所有空白木牌，同时转了过来';
  pfWhisper.textContent='每一块背面，都刻着字。';
  pfGo.style.display='none';
  ['爱','无','别','爱','无','离'].forEach(ch=>{
    const d=document.createElement('div'); d.className='pfCard';
    d.innerHTML='<div class="pfFace front"><span class="pfNail"></span></div>'+
                '<div class="pfFace back">'+ch+'</div>';
    pfRow.appendChild(d);
  });
  plaqueFlipEl.classList.remove('hidden');
  Sfx.rumble();
  setTimeout(()=>{
    pfRow.classList.add('turn');
    /* 确定性兜底：不依赖 3D 动画是否推进，正面也直接刻上背面的字 */
    const cards=pfRow.querySelectorAll('.pfCard');
    for(let i=0;i<cards.length;i++){
      const f=cards[i].querySelector('.pfFace.front');
      f.classList.add('showBack'); f.textContent=['爱','无','别','爱','无','离'][i];
    }
    pfHead.textContent='每一块背面，都是同一个名字';
    pfWhisper.textContent='「爱无离」——和「爱无别」。只差一个字。';
    Sfx.shatter();
    setTimeout(()=>{ pfRow.classList.add('done'); pfGo.style.display='inline-block'; },1250);
  },420);
}
function afterPlaques(){
  play([
    {n:N.self,t:'我……为什么在哭？'},
    {n:'',t:'[[（你不记得哭的是什么。可眼泪停不下来。）]]'},
    {n:'',t:'[[……有人替你哭过很多次了。]]'},
    {n:N.narration,t:'店长把名册合上，推向你。'},
    {n:N.clerk,t:'4:00 就到了。到时候，你会自己签的。'}
  ],()=>{
    state.ch4.ended=true;
    setTimeout(()=>showChapterEnd(4),480);
  });
}
/* ==================================================================
   11-E. 第五章：4:00 敲门 + 店长摊牌 + 三结局
   ================================================================== */
function startChapter5(fromJump,opt){
  state.chapter=5; state.ch5.enabled=true; state.ch5.door='knocking';
  state.scene='front'; state.hover=null; hotLabel.style.display='none';
  renderHud();
  Sfx.knock();
  play([
    {n:N.narration,t:'挂钟咔地一声，从 23:00 跳到 04:00。秒针还是不动。'},
    {n:'',t:'[[……原来它不是坏了，是在等你。]]'},
    {n:N.narration,t:'店最里头那扇从没开过的铁门，突然被敲响了。三下，很急。'},
    {n:'',t:'[[……她每一轮都撞这扇门，想拦住你。]]'},
    {n:N.narration,t:'猫眼里一片猩红，像有人把整张脸贴了上来。'},
    {n:N.clerk,t:'4 点后，别开猫眼。'},
    {n:'',t:'[[（可你已经看了。）]]'}
  ]);
}
function onBackDoor(){
  const c=state.ch5;
  if(c.door==='opened'||c.door==='refused'){
    play([{n:N.narration,t:'门不响了。猫眼里那片红，还在。[[……她没走。]]'}]);
    return;
  }
  play([
    {n:N.narration,t:'敲门声停了。门后很安静，像在等你自己决定。'},
    {n:'',t:'[[……别开。]]'},
    {n:'',t:'[[……开吧，不然她永远进不来。]]'}
  ],()=>{
    showChoices([
      {label:'开门',act:()=>openTheDoor()},
      {label:'不开门',act:()=>refuseDoor(false)}
    ],8,()=>refuseDoor(true));
  });
}
function refuseDoor(timeout){
  const c=state.ch5;
  if(c.door==='opened'||c.door==='refused') return;
  c.door='refused'; c.faces=true;
  changeSanity(-30); Sfx.rumble();
  play([
    {n:N.narration,t:timeout?'八秒过去，你没有动。':'你把手从门把上收回来。'},
    {n:'',t:'[[……门外的人，轻轻敲了最后一下。]]'},
    {n:N.narration,t:'身后的货架传来细碎的响。你回头——所有商品都长出了一张脸，正看着你。'},
    {n:'',t:'[[……它们在替她看着你。]]'},
    {n:N.inner,t:'别回头。别回头。别回头。'}
  ],()=>{ setTimeout(clerkReveal,520); });
}
function openTheDoor(){
  state.ch5.door='opened'; state.ch5.phase=0; state.ch5.resolve=0;
  Sfx.door(); Sfx.rumble();
  play([
    {n:N.narration,t:'门开了。没有风，没有雨。门外站着的黑影，比店还黑。'},
    {n:'',t:'[[……她撞了这么多轮门，只想让你别签。]]'},
    {n:N.narration,t:'没有打斗。它只是贴过来，一样一样地数你身上的东西。'},
    {n:'',t:'[[【多阶段判定 · 非战斗】]]'}
  ],()=>doorPhase1());
}
function doorPhase1(){
  const ok=state.badgeNames.length>=6;
  play([
    {n:N.narration,t:'【判定 1 / 3】工牌 '+state.badgeNames.length+'/6 —— '+
      (ok?'它们烫得像刚刻上去。':'少了一块。黑影比牌子多出一个。')},
    {n:'',t:ok?'[[……每一块，都是你自己。]]':'[[……第六块在你身上，你却没认出来。]]'}
  ],()=>{
    showChoices([
      {label:'把六块工牌举起来',act:()=>doorResolve(true,'你举起六块工牌。黑影停住了，像在数自己的名字。')},
      {label:'转身跑',act:()=>doorResolve(false,'你转身，撞上另一面墙。这家店没有出口。')}
    ],5,()=>doorResolve(false,'五秒。黑影替你数完了牌子。'));
  });
}
function doorResolve(win,desc){
  if(win) state.ch5.resolve++; else changeSanity(-10);
  state.ch5.phase++;
  play([
    {n:N.narration,t:desc},
    {n:'',t:win?'[[……它退了半步。]]':'[[……它又近了一点。]]'}
  ],()=>{
    if(state.ch5.phase===1) doorPhase2();
    else if(state.ch5.phase===2) doorPhase3();
    else doorVerdict();
  });
}
function doorPhase2(){
  const broken=state.ch2.mirror==='broken';
  play([
    {n:N.narration,t:'【判定 2 / 3】镜子 —— '+(broken?'已碎，门后少了一个人。':'还立着，镜子里多了一个人。')},
    {n:'',t:broken?'[[……姐不在镜子里了。是你亲手砸的。]]':'[[……她还在里面，慢半拍地看着你。]]'}
  ],()=>{
    showChoices([
      {label:'别回头看镜子',act:()=>doorResolve(true,'你没有回头。黑影从你肩上望过去，什么也没找到。')},
      {label:'回头',act:()=>doorResolve(false,'你回了头。镜子里的人，比你先转过来。')}
    ],5,()=>doorResolve(false,'五秒。你还是回了头。'));
  });
}
function doorPhase3(){
  const ok=state.sanity>=30;
  play([
    {n:N.narration,t:'【判定 3 / 3】理智 '+state.sanity+' —— '+
      (ok?'你还答得出自己的名字。':'你已经不太记得自己叫什么了。')},
    {n:'',t:'[[……它贴着你的脸，问：你叫什么。]]'}
  ],()=>{
    showChoices([
      {label:'说自己叫爱无别',act:()=>doorResolve(true,'「爱无别。」黑影抖了一下，像听见了自己的名字。')},
      {label:'说不记得了',act:()=>doorResolve(false,'你张了张嘴。什么都没说出来。')}
    ],5,()=>doorResolve(false,'五秒。它没有等到答案。'));
  });
}
function doorVerdict(){
  const c=state.ch5;
  const badgeOk=state.badgeNames.length>=6;
  const mirrorGentle=state.ch2.mirror!=='broken';
  const sanOk=state.sanity>=30;
  const bonus=(badgeOk?1:0)+(mirrorGentle?1:0)+(sanOk?1:0);
  const total=c.resolve+bonus, pass=total>=4;
  if(!pass) changeSanity(-15);
  play([
    {n:N.narration,t:'【条件结算】工牌 '+state.badgeNames.length+'/6　镜子 '+
      (mirrorGentle?'未碎（她还在）':'已碎（她不在了）')+'　理智 '+state.sanity+'。'},
    {n:N.narration,t:'判定 '+(pass?'通过':'没通过')+'（'+total+'/6）。'},
    {n:'',t:'[[……她不是来打你的。她是来塞纸条的。]]'},
    {n:N.narration,t:pass?'黑影退开门，猫眼里滑出一张纸条，落在你脚边。'
                         :'黑影压下来，却把一张纸条塞进你手里，然后散了。'},
    {n:'',t:'[[……每一轮，她都只来得及做这一件事。]]'}
  ],()=>showPeepNote());
}
function showPeepNote(){
  noteFront.style.display='block'; noteBack.style.display='none';
  noteFlip.style.display='inline-block'; noteTake.style.display='none';
  noteWhisper.textContent='……字迹有点抖。';
  peepNoteEl.classList.remove('hidden');
}
function flipNote(){
  noteFront.style.display='none'; noteBack.style.display='block';
  noteFlip.style.display='none'; noteTake.style.display='inline-block';
  noteWhisper.innerHTML='背面一行小字。<span class="whisper">是姐姐的字迹。爱无别看不懂，但手心发烫。</span>';
}
function takeNote(){
  peepNoteEl.classList.add('hidden');
  if(!state.ch5.gotNote){ state.ch5.gotNote=true; giveItem('note'); }
  play([
    {n:N.narration,t:'「你已经死了，这里是地狱便利店。」'},
    {n:'',t:'[[……背面：「无别，跑。」]]'},
    {n:'',t:'[[……她写了几轮了。你一次也没看懂。]]'},
    {n:N.inner,t:'……跑？往哪跑。'}
  ],()=>setTimeout(clerkReveal,560));
}
function clerkReveal(){
  if(state.ch5.final || state.ending) return;
  state.ch5.clerkOut=true; Sfx.door();
  play([
    {n:N.narration,t:'休息室的门开了。店长第一次从柜台后面走出来，站到你这一侧。'},
    {n:'',t:'[[……他走路的姿势，和你一模一样。]]'},
    {n:N.clerk,t:'签了这份永久劳动合同吧。'},
    {n:'',t:'[[……他递来的不是笔。是名册，翻到空白那页。]]'},
    {n:N.inner,t:'……我好像，听过这句话。从我自己的嘴里。'}
  ],()=>showFinalChoice());
}
function showFinalChoice(){
  if(state.ending) return;
  state.ch5.final=true;
  const trueOK = hairpinCount()>=3 && state.ch3.usedHairpin;
  fcBtns.innerHTML='';
  fcSub.textContent='「签了这份永久劳动合同吧。」';
  fcWhisper.textContent = trueOK
    ? '……三枚发卡在口袋里，轻轻碰在一起。你忽然想起偏室那句「别砸」。'
    : '……好像还少了点什么。三枚发卡，还有一句没听懂的话。';
  const list=[
    {label:'登记名册',act:()=>startEnding(1)},
    {label:'撕毁名册',act:()=>startEnding(2)}
  ];
  if(trueOK) list.push({label:'把自己的名字写在名册上',act:()=>startEnding(3)});
  list.forEach((it,i)=>{
    const b=document.createElement('button');
    b.className='fcBtn'+(i===2?' hidden3':'');
    const mad=state.sanity<30 && !!MAD_MAP[it.label];
    b.textContent=madLabel(it.label);
    if(mad) b.classList.add('mad');
    b.addEventListener('click',()=>{
      if(fcBtns.dataset.done) return;
      fcBtns.dataset.done='1';
      finalChoiceEl.classList.add('hidden');
      if(mad) play([{n:'',t:'[[你明明想点的是「'+it.label+'」。]]'}],()=>it.act());
      else it.act();
    });
    fcBtns.appendChild(b);
  });
  fcBtns.dataset.done='';
  finalChoiceEl.classList.remove('hidden');
}
/* ---------- 三结局 ---------- */
const ENDINGS={
  1:{tag:'结局一 · 登记名册', good:false, lines:[
    {n:'',t:'你在名册上写下名字。笔尖没有墨，字却自己浮了出来。'},
    {n:'',t:'你的工牌被钉上墙。第六块旁边，又多了一块。'},
    {n:'',t:'身体一点点透明。柜台后的人，始终没有抬头。'},
    {n:'',t:'门铃响了。新的身影推门进来，浑身湿透，胸前的工牌是空的。'},
    {n:'',t:'[[……她今天，也来过。]]'},
    {n:'',t:'旧的引路者落幕。新的迷途人入瓮。'}
  ]},
  2:{tag:'结局二 · 撕毁名册', good:false, lines:[
    {n:'',t:'你撕开名册。纸页没有声音，像撕开一层旧皮。'},
    {n:'',t:'画面频闪。幽灵一张张贴过来，黑袍从脚下漫上来，吞掉视线。'},
    {n:'',t:'再睁眼，你坐在收银台后面。'},
    {n:'',t:'白点似的两只眼睛，亮了。'},
    {n:'',t:'门铃响了。新的身影推门进来，站在门口，和当年的你一模一样。'},
    {n:N.newClerk,t:FIRST_LINE},
  ]},
  3:{tag:'真结局 · 换回她的名字', good:true, lines:[
    {n:'',t:'你没有登记，也没有撕。你翻回名册第一页。'},
    {n:'',t:'写下三个字：爱无离。把自己的名字，换给她。'},
    {n:'',t:'店长第一次抬起了头。白点似的两只眼睛，剧烈地颤了一下。'},
    {n:'',t:'名册第一页，「爱无离」三个字消失了。像被谁轻轻擦掉。'},
    {n:'',t:'雨停了。晨光从门缝斜进来，是这家店从没有过的颜色。'},
    {n:'',t:'一个女性的身影走出当铺，回头看了一眼，没有进来。'},
    {n:N.newKeeper,t:'姐，这次我记住了。你走吧。'},
    {n:'',t:'[[……门铃，又响了。]]'},
    {n:'',t:'无别——这一次，是他送她走。但下一个推门进来的人，还是他自己。'}
  ]}
};
function renderInstantTo(el,t){
  const toks=parseText(t); let mode=-1;
  el.innerHTML='';
  for(const tk of toks){
    if(tk.mode!==mode){
      const sp=document.createElement('span');
      sp.className=tk.mode===1?'whisper':(tk.mode===2?'blood':'');
      el.appendChild(sp); mode=tk.mode;
    }
    (el.lastChild||el).appendChild(document.createTextNode(tk.ch));
  }
}
function startEnding(n){
  state.ending=n;
  const cfg=ENDINGS[n];
  endingCardEl.classList.toggle('good',!!cfg.good);
  edTag.textContent=cfg.tag;
  edFill.style.width='0%'; edBtns.style.display='none';
  endingCardEl.classList.remove('hidden');
  state.scene='front'; state.hover=null;
  Sfx.rumble(); if(cfg.good) setTimeout(()=>Sfx.chime(),900);
  let i=0; const DUR=2500;
  function step(){
    if(i>=cfg.lines.length){
      clearTimeout(state.subTimer);
      edFill.style.width='100%';
      edBtns.style.display='block';
      edTag.textContent=cfg.tag+'　·　'+(n===2?'画面定格':'完');
      return;
    }
    const l=cfg.lines[i++];
    edSpeaker.textContent=l.n||'';
    renderInstantTo(edText,l.t);
    edText.classList.remove('in'); void edText.offsetWidth; edText.classList.add('in');
    edFill.style.width=(i/cfg.lines.length*100)+'%';
    Sfx.type();
    state.subTimer=setTimeout(step,l.ms||DUR);
  }
  step();
}
/* ==================================================================
   12. 输入：指针 / 触摸 / 悬停
   ================================================================== */
function toLogic(clientX,clientY){
  const r=wrap.getBoundingClientRect();
  return { x:(clientX-r.left-ox)/scale, y:(clientY-r.top-oy)/scale };
}
/* 点击涟漪：像素方框扩散，点没点中热点都给反馈 */
function rippleAt(clientX,clientY){
  const r=wrap.getBoundingClientRect();
  const d=document.createElement('div'); d.className='ripple';
  d.style.left=(clientX-r.left)+'px'; d.style.top=(clientY-r.top)+'px';
  rippleLayer.appendChild(d);
  setTimeout(()=>{ if(d.parentNode) d.parentNode.removeChild(d); },440);
}
wrap.addEventListener('pointermove',e=>{
  if(e.pointerType==='touch'||state.busy||state.choosing||!state.started){ state.hover=null; hotLabel.style.display='none'; return; }
  const p=toLogic(e.clientX,e.clientY);
  const h=hit(p.x,p.y); state.hover=h;
  if(h){
    const r=wrap.getBoundingClientRect();
    hotLabel.textContent='▸ '+hotName(h);
    hotLabel.style.display='block';
    hotLabel.style.left=Math.min(e.clientX-r.left+14,r.width-140)+'px';
    hotLabel.style.top=Math.max(4,e.clientY-r.top-26)+'px';
    wrap.style.cursor='pointer';
  } else { hotLabel.style.display='none'; wrap.style.cursor='default'; }
});
wrap.addEventListener('pointerleave',()=>{ state.hover=null; hotLabel.style.display='none'; cv.classList.remove('pressed'); });
/* 按下即反馈，不等 click —— 手机上更跟手 */
cv.addEventListener('pointerdown',e=>{
  if(!state.started||uiBlocked()) return;
  cv.classList.add('pressed');
  rippleAt(e.clientX,e.clientY);
  Sfx.tap();
});
window.addEventListener('pointerup',()=>cv.classList.remove('pressed'));
window.addEventListener('pointercancel',()=>cv.classList.remove('pressed'));
/* 只在画布区域点击生效（HUD / 覆盖层按钮不误触） */
cv.addEventListener('click',e=>{
  if(!state.started || uiBlocked()) return;
  const p=toLogic(e.clientX,e.clientY), h=hit(p.x,p.y);
  if(h){
    state.visited.add(h.id);
    state.tapFlash={h,at:state.t};
    onHotspot(h);
  }
});
/* ==================================================================
   13. 按钮
   ================================================================== */
$('startBtn').addEventListener('click',()=>{
  Sfx.init();
  state.started=true;
  titleEl.classList.add('hidden');
  $('console').classList.remove('dim');
  dialog.style.display='block';
  opening();
});
$('soundBtn').addEventListener('click',()=>{
  Sfx.init(); const on=Sfx.toggle();
  $('soundBtn').textContent=on?'♪ 音效':'♪ 静音';
});
$('resetBtn').addEventListener('click',()=>location.reload());
$('helpBtn').addEventListener('click',()=>helpEl.classList.remove('hidden'));
$('helpClose').addEventListener('click',()=>helpEl.classList.add('hidden'));
$('jumpCh2').addEventListener('click',()=>{
  helpEl.classList.add('hidden');
  titleEl.classList.add('hidden');
  $('console').classList.remove('dim');
  state.started=true;
  Sfx.init();
  startChapter2(true);
});
$('jumpCh3').addEventListener('click',()=>jumpTo(3,false));
$('jumpCh4').addEventListener('click',()=>jumpTo(4,false));
$('jumpCh5').addEventListener('click',()=>jumpTo(5,false));
$('jumpCh5T').addEventListener('click',()=>jumpTo(5,true));
backBtn.addEventListener('click',e=>{ e.stopPropagation(); goBack(); });
/* 第四～五章覆盖层按钮 */
regTake.addEventListener('click',takeRegisterHairpin);
regGo.addEventListener('click',onRegGo);
pfGo.addEventListener('click',()=>{ plaqueFlipEl.classList.add('hidden'); afterPlaques(); });
noteFlip.addEventListener('click',flipNote);
noteTake.addEventListener('click',takeNote);
$('edRestart').addEventListener('click',()=>location.reload());
$('edTitle').addEventListener('click',()=>location.reload());
/* 名字栏清空动画 → 黑白照片 → 翻面 → 收起 */
ncGo.addEventListener('click',()=>{ nameClearEl.classList.add('hidden'); showPhoto(); });
photoFlip.addEventListener('click',()=>{
  photoBack.innerHTML='「第六块工牌，在你身上。」';
  $('photoWhisper').textContent='……字迹有点眼熟。可你想不起是谁的。';
  photoFlip.style.display='none';
  photoTake.style.display='inline-block';
});
photoTake.addEventListener('click',()=>{
  photoCardEl.classList.add('hidden');
  state.ch2.gotPhoto=true;
  giveItem('photo');
  play([
    {n:N.narration,t:'照片背面那行字，你看不懂。[[……「无别」是哪个无别？]]'},
    {n:N.inner,t:'……先把照片收好。[[（第六块工牌，在你身上。）]]'}
  ],maybeEndCh2);
});
/* ==================================================================
   14. 启动
   ================================================================== */
resize();
renderSanity();
renderHud();
renderInv();
requestAnimationFrame(frame);
})();
