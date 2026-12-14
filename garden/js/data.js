/* =========================================================
   微习惯花园 · 静态数据
   ========================================================= */

/* ---------- 积分规则：按打卡时间与目标时间的差值（分钟） ----------
   负数 = 提前，正数 = 迟到
--------------------------------------------------------------- */
const TIERS = [
  { key:'super_early', max:-60, name:'早一小时以上', pts:20, chip:'early',  hint:'天还没亮就出发了' },
  { key:'early',       max:-15, name:'提前',        pts:15, chip:'early',  hint:'从容不迫' },
  { key:'ontime',      max:5,   name:'准时',        pts:12, chip:'ontime', hint:'刚刚好' },
  { key:'slight_late', max:20,  name:'稍迟',        pts:8,  chip:'late',   hint:'小跑两步' },
  { key:'late',        max:45,  name:'迟到',        pts:5,  chip:'late',   hint:'下次早一点' },
  { key:'very_late',   max:9999,name:'严重迟到',    pts:2,  chip:'late',   hint:'明天重新开始' }
];

/* ---------- 商店物品 ---------- */
const ITEMS = [
  /* 花园 */
  { id:'flowerbed', cat:'garden', name:'小雏菊花圃', emoji:'🌼', price:45,
    desc:'一畦会随微风摇晃的小花。点它浇浇水。' },
  { id:'lantern',   cat:'garden', name:'石灯笼',     emoji:'🏮', price:60,
    desc:'入夜后自己亮起来，给晚归的人照路。' },
  { id:'birdhouse', cat:'garden', name:'小鸟屋',     emoji:'🐦', price:70,
    desc:'挂在树边的木屋，偶尔会有客人来。' },
  { id:'bench',     cat:'garden', name:'原木长椅',   emoji:'🪑', price:90,
    desc:'坐下发呆专用。点一下试试。' },
  { id:'fireflies', cat:'garden', name:'萤火虫灯串', emoji:'✨', price:120,
    desc:'只在夜里出现的微光，像会呼吸的星星。' },
  { id:'pond',      cat:'garden', name:'锦鲤小池',   emoji:'🐟', price:180,
    desc:'一池清水，两条锦鲤，和一朵睡莲。' },
  { id:'fountain',  cat:'garden', name:'许愿喷泉',   emoji:'⛲', price:220,
    desc:'可以投一枚硬币许个愿（3 积分一次）。' },
  { id:'sakura',    cat:'garden', name:'樱花树',     emoji:'🌸', price:230,
    desc:'把院子那棵大树，换成四月的颜色。' },

  { id:'swing',     cat:'garden', name:'木秋千',   emoji:'🛝', price:130,
    desc:'两根绳子一块板，推一下能晃很久。' },
  { id:'windmill',  cat:'garden', name:'小风车',   emoji:'🌬️', price:85,
    desc:'风一来就转，风停了也还在慢慢转。' },
  { id:'mailbox',   cat:'garden', name:'红邮箱',   emoji:'📮', price:55,
    desc:'偶尔会有一封信躺在里面。' },
  { id:'birdbath',  cat:'garden', name:'鸟浴盆',   emoji:'🛁', price:75,
    desc:'石台上一小洼水，是给路过的小鸟准备的。' },
  { id:'trellis',   cat:'garden', name:'花架',     emoji:'🌿', price:95,
    desc:'藤蔓会自己往上爬。' },
  { id:'lounger',   cat:'garden', name:'木躺椅',   emoji:'🛋️', price:110,
    desc:'躺下来，太阳正好落在脸上。' },
  /* 宠物：室内 / 室外 */
  { id:'dog',      cat:'pet', zone:'room',   name:'柴犬',   emoji:'🐕', price:150,
    desc:'会坐在你脚边，尾巴一直摇。' },
  { id:'rabbit',   cat:'pet', zone:'room',   name:'灰兔',   emoji:'🐰', price:120,
    desc:'不太动，但耳朵会转来转去。' },
  { id:'duck',     cat:'pet', zone:'garden', name:'小白鸭', emoji:'🦆', price:110,
    desc:'喜欢待在池塘边，会划水。' },
  { id:'hedgehog', cat:'pet', zone:'garden', name:'小刺猬', emoji:'🦔', price:130,
    desc:'白天缩着，傍晚出来找吃的。' },
  /* 房间 */
  { id:'curtains', cat:'room', name:'亚麻窗帘', emoji:'🪟', price:50,
    desc:'挡住太刺眼的下午，也挡住清晨的懒。' },
  { id:'poster',   cat:'room', name:'「慢慢来」海报', emoji:'🖼️', price:60,
    desc:'墙上的小小提醒，点开有惊喜。' },
  { id:'plant',    cat:'room', name:'龟背竹',   emoji:'🪴', price:70,
    desc:'会一点点长大的绿植，记得浇水。' },
  { id:'rug',      cat:'room', name:'奶油色地毯', emoji:'🧶', price:80,
    desc:'光脚踩上去很软，适合盘腿坐。' },
  { id:'guitar',   cat:'room', name:'旧木吉他',  emoji:'🎸', price:110,
    desc:'弦有点松，但还能弹出声音。' },
  { id:'cat',      cat:'room', name:'一只橘白猫', emoji:'🐱', price:160,
    desc:'会摇尾巴、会眨眼，摸它会开心。' },
  { id:'wallclock', cat:'room', name:'墙上挂钟', emoji:'🕰️', price:65,
    desc:'走的是你电脑的真实时间，秒针也会动。' },
  { id:'floorlamp', cat:'room', name:'落地灯',   emoji:'💡', price:105,
    desc:'角落里的第二盏灯，点一下开关。' },
  { id:'candle',    cat:'room', name:'香薰蜡烛', emoji:'🕯️', price:40,
    desc:'点着的时候，火苗会轻轻晃。' },
  { id:'globe',     cat:'room', name:'地球仪',   emoji:'🌍', price:85,
    desc:'转一圈，看看别的地方现在几点。' },
  { id:'cushion',   cat:'room', name:'蒲团坐垫', emoji:'🟤', price:55,
    desc:'放在地毯上，盘腿坐刚好。' },
  { id:'cattree',   cat:'room', name:'猫爬架',   emoji:'🐾', price:120,
    desc:'三层高的木头架，猫会自己找上去。' },
  { id:'record',   cat:'room', name:'黑胶唱片机', emoji:'🎵', price:190,
    desc:'放一张旧唱片，房间就有了气味。' }
];

/* 开局就拥有的东西（免费家具） */
const DEFAULT_OWNED = ['tree','desk','bookshelf','lamp','window'];

/* ---------- 小说网站 ---------- */
const NOVEL_SITES = [
  { id:'qidian', name:'起点中文网', url:'https://www.qidian.com',
    desc:'男频大本营，玄幻仙侠科幻应有尽有', color:'#c8452f', short:'起' },
  { id:'jjwxc', name:'晋江文学城', url:'https://www.jjwxc.net',
    desc:'女频主场，言情、纯爱、古言大本营', color:'#3f8f5f', short:'晋' },
  { id:'fanqie', name:'番茄小说', url:'https://fanqienovel.com',
    desc:'免费阅读，都市爽文与短篇随便翻', color:'#e0662f', short:'番' }
];

/* ---------- 各种碎碎念 ---------- */
const QUOTES = [
  '慢一点也没关系，只要还在走。',
  '你今天做到的，比你以为的多。',
  '习惯不是靠意志力，是靠次数。',
  '不必完美，只要重复。',
  '小小的坚持，会在某天突然开花。',
  '把今天过好，就已经很了不起。'
];

const POSTER_NOTES = [
  '「慢慢来」—— 这句话是写给此刻的你的。',
  '海报背面写着一行小字：今天也不用太用力。',
  '你盯着海报看了会儿，忽然觉得没那么急了。'
];

const CAT_LINES = [
  '喵～（它把头蹭到你手心里）',
  '（它翻了个身，露出肚皮）',
  '喵呜。（尾巴绕住你的手腕）',
  '（它眯起眼睛，好像在笑）',
  '（它打了个哈欠，然后继续睡）',
  '喵。（它用爪子按住你的手指）'
];

const BENCH_LINES = [
  '你坐下来，听见风穿过树叶的声音。',
  '长椅上有一小块阳光，正好够一个人。',
  '坐着发了一会儿呆，好像也没什么不好。',
  '远处有鸟叫，你数了三声。'
];

const MUSIC_LINES = [
  '♪ 一张旧爵士，唱针沙沙响。',
  '♪ 放了一张钢琴曲，房间忽然安静下来。',
  '♪ 唱针落下去，像下了一场小雨。'
];

const HABIT_EMOJIS = ['🌱','⏰','📖','🏃','💧','🧘','✍️','🎧','🪥','☀️','🌙','🍎','💪','🎨','🐈'];

/* 成就/里程碑文案：按累计打卡天数给一句鼓励 */
const MILESTONES = {
  1:'第一天，种子埋下去了。',
  3:'连续三天，土里冒了芽。',
  7:'一周啦，根已经扎稳了。',
  14:'两周，习惯开始有形状了。',
  30:'一个月，它已经长成你的日常。',
  60:'两个月，这片花园认得出你了。',
  100:'一百天，这里成了你的地方。'
};

/* ---------- 花园摆放：默认位置与尺寸 ----------
   x,y 是物件"落地点"在 960×560 画布中的坐标；
   bottom 是图形向下超出落地点的距离（用于贴地判断）；
   air = 悬空物件（萤火虫），不参与贴地排序。
------------------------------------------------ */
const GARDEN_ITEMS = {
  tree:      { x: 140, y: 400, bottom: 4,  air: false },
  sakura:    { x: 140, y: 400, bottom: 4,  air: false },
  fountain:  { x: 460, y: 392, bottom: 20, air: false },
  bench:     { x: 660, y: 466, bottom: 4,  air: false },
  birdhouse: { x: 848, y: 418, bottom: 4,  air: false },
  lantern:   { x: 322, y: 452, bottom: 4,  air: false },
  flowerbed: { x: 160, y: 520, bottom: 20, air: false },
  pond:      { x: 812, y: 516, bottom: 34, air: false },
  fireflies: { x: 430, y: 320, bottom: 0,  air: true  },
  duck:      { x: 792, y: 522, bottom: 20, air: false },
  hedgehog:  { x: 250, y: 482, bottom: 4,  air: false },
  swing:     { x: 300, y: 428, bottom: 4,  air: false },
  windmill:  { x: 66,  y: 502, bottom: 4,  air: false },
  trellis:   { x: 350, y: 552, bottom: 4,  air: false },
  mailbox:   { x: 486, y: 478, bottom: 4,  air: false },
  birdbath:  { x: 614, y: 556, bottom: 4,  air: false },
  lounger:   { x: 452, y: 552, bottom: 4,  air: false }
};

/* 可摆放区域（画布坐标） */
const GARDEN_BOUNDS = { minX: 36, maxX: 924, topY: 352, groundY: 552 };

/* 花园储物区里的物件 id 顺序（仅用于默认渲染顺序） */
const GARDEN_ORDER = ['fireflies','tree','sakura','fountain','birdhouse','lantern','bench','flowerbed','pond','swing','windmill','trellis','mailbox','birdbath','lounger'];

/* ---------- 现实时间 → 场景时段 ---------- */
const PHASES = [
  { key: 'dawn',  name: '清晨', icon: '🌅', from: 5 * 60,     to: 7 * 60 + 30 },
  { key: 'day',   name: '白天', icon: '☀️', from: 7 * 60 + 30, to: 16 * 60 + 30 },
  { key: 'dusk',  name: '黄昏', icon: '🌇', from: 16 * 60 + 30, to: 19 * 60 },
  { key: 'night', name: '夜晚', icon: '🌙', from: 19 * 60,    to: 29 * 60 }
];

function phaseOf(date) {
  const m = date.getHours() * 60 + date.getMinutes();
  if (m >= 19 * 60 || m < 5 * 60) return 'night';
  const hit = PHASES.find(p => m >= p.from && m < p.to);
  return hit ? hit.key : 'day';
}

function phaseMeta(key) {
  return PHASES.find(p => p.key === key) || PHASES[1];
}

function nextPhase(key) {
  const i = PHASES.findIndex(p => p.key === key);
  return PHASES[(i + 1) % PHASES.length].key;
}

/* ---------- 房间可摆放物件 ----------
   zone: wall 只能贴墙移动 / floor 只能在地面 / mid 桌面物件（墙上到地面都行）
   window 属于建筑结构，不参与拖动。
------------------------------------------ */
const ROOM_ITEMS = {
  poster:    { zone: 'wall' },
  bookshelf: { zone: 'wall' },
  desk:      { zone: 'floor' },
  rug:       { zone: 'floor' },
  cat:       { zone: 'floor' },
  plant:     { zone: 'floor' },
  record:    { zone: 'floor' },
  guitar:    { zone: 'floor' },
  lamp:      { zone: 'mid' },
  wallclock: { zone: 'wall' },
  floorlamp: { zone: 'floor' },
  cattree:   { zone: 'floor' },
  globe:     { zone: 'floor' },
  cushion:   { zone: 'floor' },
  candle:    { zone: 'mid' },
  dog:       { zone: 'floor' },
  rabbit:    { zone: 'floor' }
};

const ROOM_ZONE_Y = {
  wall:  { minY: 108, maxY: 306 },
  floor: { minY: 412, maxY: 544 },
  mid:   { minY: 318, maxY: 544 }
};

/* ---------- 宠物的自主活动 ----------
   每只宠物以「你摆放的位置」为窝，在附近自己走动。
   roam   活动半径（画布单位）
   step   单次移动的距离
   pace   走完一个 step 需要的秒数（越大越慢）
   pause  每次停顿时长区间
   walk   决定移动的概率，其余时候停下来发呆
   face   图形本身朝哪边：left / right / front（正面不用翻面）
   flat   纵向移动的压缩比，模拟俯视透视
-------------------------------------------- */
const PET_ROAM = {
  dog:      { roam: 118, step: 70, pace: 1.45, pause: [1.6, 4.2], walk: 0.72, face: 'front', flat: 0.6  },
  rabbit:   { roam: 76,  step: 36, pace: 0.5,  pause: [0.9, 2.6], walk: 0.74, face: 'front', flat: 0.55 },
  duck:     { roam: 62,  step: 52, pace: 2.3,  pause: [0.4, 1.3], walk: 0.9,  face: 'left',  flat: 0.45,
              box: { minX: 736, maxX: 892, minY: 498, maxY: 534 },      // 只在池塘水面活动
              lift: 42 },                                              // 画在水面之上，否则被池塘盖住
  hedgehog: { roam: 54,  step: 28, pace: 1.9,  pause: [1.2, 3.2], walk: 0.6,  face: 'right', flat: 0.55 }
};
