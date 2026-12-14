/* 历史事件时间线 —— 前端逻辑
 * 1) 从章节文本提取日期（公元前 / 公元 / 世纪 / 年月日 / 月日 / 裸X日），跨句继承年份月份
 * 2) 按日期切分事件、排序
 * 3) 分批调用后端 /api/summarize 生成标题与总结（带进度、可取消）
 * 4) 横向时间轴：自适应刻度（日/月/年/十年/世纪）+ 滚轮缩放 + 拖拽平移
 * 5) 纵向列表模式：按日期排列，悬停显示总结；事件过多自动切换
 */

// ---------- 日期解析 ----------

// 中文数字转换
const CN_DIGITS = { 〇: 0, 零: 0, 一: 1, 二: 2, 两: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9 };
const CN_UNITS = { 十: 10, 百: 100, 千: 1000 };

function cnUnitToInt(s) {
  if (/^\d+$/.test(s)) return parseInt(s, 10);
  s = s.replace(/廿/g, '二十').replace(/卅/g, '三十').replace(/卌/g, '四十');
  let total = 0, num = 0;
  for (const ch of s) {
    if (CN_DIGITS[ch] != null) num = CN_DIGITS[ch];
    else if (CN_UNITS[ch] != null) {
      total += (num === 0 ? 1 : num) * CN_UNITS[ch];
      num = 0;
    }
  }
  return total + num;
}
function cnYearToInt(s) {
  if (/^\d+$/.test(s)) return parseInt(s, 10);
  if (s === '元') return 1;
  if (/^[〇零一二三四五六七八九两]+$/.test(s)) {
    return parseInt([...s].map((c) => CN_DIGITS[c]).join(''), 10);
  }
  return cnUnitToInt(s);
}

// 两个相邻的中文数字（六七、二三、六七十、二三十…）通常表示"约数/相邻"，不是确切年/月/日
function isApproxNum(s) {
  return /[一二三四五六七八九两]{2}/.test(s);
}

// 设置当前年份（同时维护"主线年份"作为兜底）
function setYear(ctx, y, end) {
  ctx.year = y;
  if (end != null) ctx.yearEnd = end;
  if (y != null && (ctx.mainYear == null || y > ctx.mainYear)) ctx.mainYear = y;
}
// 月/日继承用的年份：优先跟随"上一个明确年份"（历史书多按主题组织、会反复跳年份，
// 不能用"全文最大年份"——否则一条"以1941年完成为目标"的远期规划会把后面所有月/日都拉到1941）
function inheritYear(ctx, start, text) {
  // 人物小传（"李经羲，字仲仙…1915年…"）里的年份不跨句污染：若传记年后隔了句号，回主线年份
  if (ctx.bio && ctx.yearEnd != null && text != null && text.slice(ctx.yearEnd, start).includes('。')) {
    return ctx.mainYear != null ? ctx.mainYear : ctx.year;
  }
  return ctx.year != null ? ctx.year : ctx.mainYear;
}
// 判断一个年份是否属于"远期规划/目标"（如"以1941年完成为目标""计划于1936年建成"），
// 这类年份不是叙事时间，不应作为后续月/日继承的基准
function isPlanTarget(text, start, end) {
  const before = text.slice(Math.max(0, start - 6), start);
  const after = text.slice(end, end + 15);
  if (/(以|拟|计划|预定|预计|争取|力争)$/.test(before)) return true;
  if (/(为目标|为限|建成|实现|完成)$/.test(after) && !/，|。/.test(after)) return true;
  return false;
}
// 判断一个年份是否出现在"人物小传"里（前面不远有"，字/，原名"这类表字标记）
function isBioYear(text, start) {
  return /(，字|，原名)/.test(text.slice(Math.max(0, start - 100), start));
}

// 事件正文若以这些词开头，多半省略了主语（中文的"主题省略"）
const WEAK_OPENERS = [
  '于是', '嗣后', '次年', '翌年', '是年', '重新', '联合', '宣布', '通电', '表示',
  '提出', '决定', '认为', '要求', '任命', '授予', '册封', '建立', '设置', '成立',
  '发行', '颁布', '推行', '实施', '采纳', '实行', '为', '改', '任', '被', '把',
  '将', '遂', '乃', '又', '亦', '即', '始', '复', '再', '因', '经', '得', '获',
  '授', '拜', '封', '迁', '罢', '废', '立', '召', '命', '令', '赐', '亲', '率',
  '遣', '使', '征', '讨', '伐', '攻', '入', '下', '破', '灭', '平', '定', '擒',
  '诛', '杀', '会', '举', '行', '共', '向', '对', '从', '自', '由', '并', '而',
];
function lacksSubject(body) {
  for (const w of WEAK_OPENERS) {
    if (body.startsWith(w)) return true;
  }
  return false;
}
// 取 pos 之前最近一个句末标点之后的位置
function sentenceStart(text, pos) {
  const before = text.slice(0, pos);
  let idx = -1;
  for (const ch of '。！？；\n') {
    const i = before.lastIndexOf(ch);
    if (i > idx) idx = i;
  }
  return idx + 1;
}
// 日期前一句的第一个短语（通常是主语）；前一句太短则再往前多取一句
function subjectPrefix(text, pos) {
  let start = sentenceStart(text, pos);
  if (pos - start < 12 && start > 0) start = sentenceStart(text, start - 1);
  let p = text.slice(start, pos).replace(/\s+/g, ' ').trim();
  const m = p.match(/^([^，、,]{2,20})/);
  return m ? m[1] : (p.length > 20 ? p.slice(0, 20) : p);
}

// 年号纪年 → 公元元年（宋元明清主要年号）
const ERA_YEARS = {
  // 清（后金→清）
  '天命': 1616, '天聪': 1627, '崇德': 1636, '顺治': 1644, '康熙': 1662, '雍正': 1723,
  '乾隆': 1736, '嘉庆': 1796, '道光': 1821, '咸丰': 1851, '同治': 1862, '光绪': 1875, '宣统': 1909,
  // 明
  '洪武': 1368, '建文': 1399, '永乐': 1403, '洪熙': 1425, '宣德': 1426, '正统': 1436,
  '景泰': 1450, '天顺': 1457, '成化': 1465, '弘治': 1488, '正德': 1506, '嘉靖': 1522,
  '隆庆': 1567, '万历': 1573, '泰昌': 1620, '天启': 1621, '崇祯': 1628,
  // 元
  '中统': 1260, '至元': 1264, '元贞': 1295, '大德': 1297, '至大': 1308, '皇庆': 1312,
  '延祐': 1314, '至治': 1321, '泰定': 1324, '至顺': 1330, '元统': 1333, '至正': 1341,
  // 宋
  '建隆': 960, '乾德': 963, '开宝': 968, '太平兴国': 976, '雍熙': 984, '端拱': 988,
  '淳化': 990, '至道': 995, '咸平': 998, '景德': 1004, '大中祥符': 1008, '天禧': 1017,
  '天圣': 1023, '明道': 1032, '景祐': 1034, '宝元': 1038, '康定': 1040, '庆历': 1041,
  '皇祐': 1049, '至和': 1054, '嘉祐': 1056, '治平': 1064, '熙宁': 1068, '元丰': 1078,
  '元祐': 1086, '绍圣': 1094, '元符': 1098, '建中靖国': 1101, '崇宁': 1102, '大观': 1107,
  '政和': 1111, '重和': 1118, '宣和': 1119, '靖康': 1126, '建炎': 1127, '绍兴': 1131,
  '隆兴': 1163, '乾道': 1165, '淳熙': 1174, '绍熙': 1190, '庆元': 1195, '嘉泰': 1201,
  '开禧': 1205, '嘉定': 1208, '宝庆': 1225, '绍定': 1228, '端平': 1234, '嘉熙': 1237,
  '淳祐': 1241, '宝祐': 1253, '开庆': 1259, '景定': 1260, '咸淳': 1265, '德祐': 1275,
  '景炎': 1276, '祥兴': 1278,
};
const ERA_NAMES = Object.keys(ERA_YEARS).sort((a, b) => b.length - a.length).join('|');

// 著名事件 → 公元日期：历史书常只提事件名不写年份（"卢沟桥事变爆发后"），需据此补年份。
// 只在"爆发后/发生后"这类叙事锚点才生效；"辛亥革命以后/…时"这类背景引用不补，以免污染当前叙事年份
const KNOWN_EVENTS = [
  ['卢沟桥事变', 1937, 7, 7], ['七七事变', 1937, 7, 7], ['七七抗战', 1937, 7, 7],
  ['八一三事变', 1937, 8, 13], ['淞沪会战', 1937, 8, 13], ['淞沪抗战', 1937, 8, 13],
  ['九一八事变', 1931, 9, 18],
  ['西安事变', 1936, 12, 12],
  ['珍珠港事件', 1941, 12, 7], ['太平洋战争爆发', 1941, 12, 8],
  ['辛亥革命', 1911, 10, 10],
  ['五四运动', 1919, 5, 4],
];
const KNOWN_EVENT_NAMES = KNOWN_EVENTS.map((k) => k[0]).sort((a, b) => b.length - a.length).join('|');

const PATTERNS = [
  // 著名事件（卢沟桥事变 → 1937年7月7日）
  { kind: 'knownEvent', re: new RegExp('(' + KNOWN_EVENT_NAMES + ')', 'g') },
  // 年号纪年（光绪二十七年 → 1901年）
  { kind: 'eraYear', re: new RegExp('(' + ERA_NAMES + ')([〇零一二三四五六七八九十百千两廿卅卌元\\d]{1,4})年(?:([〇零一二三四五六七八九十两廿卅卌\\d]{1,3})月(?:([〇零一二三四五六七八九十两廿卅卌\\d]{1,3})日)?)?', 'g') },
  // 阿拉伯数字
  { kind: 'bcYear', re: /公元前(\d+)年(?:(\d+)月(?:(\d+)日)?)?/g },
  { kind: 'bcCentury', re: /公元前(\d+)世纪(初|中叶|末|前半|后半)?(?:(\d{1,2})年代)?/g },
  { kind: 'adYear', re: /公元(\d+)年(?:(\d+)月(?:(\d+)日)?)?/g },
  { kind: 'century', re: /(\d+)世纪(初|中叶|末|前半|后半)?(?:(\d{1,2})年代)?/g },
  { kind: 'bcShort', re: /(?<![此以当之目迄至自])前(\d+)年(?:(\d+)月(?:(\d+)日)?)?/g },
  { kind: 'year', re: /(\d{3,4})年(?!代)(?:(\d+)月(?:(\d+)日)?)?/g },
  // 数字日期（2020.6.1 / 2020/6/1 / 2020-06-01 及 2020.6）
  { kind: 'numDate', re: /((?:19|20)\d{2})[./-](\d{1,2})[./-](\d{1,2})(?![.\d])/g },
  { kind: 'numYM', re: /((?:19|20)\d{2})[./-](\d{1,2})(?![.\d])/g },
  { kind: 'decade', re: /(\d{3,4})年代/g },
  { kind: 'decadeShort', re: /(\d{1,2})年代/g },
  { kind: 'monthDay', re: /(\d{1,2})月(\d{1,2})日/g },
  { kind: 'month', re: /(\d{1,2})月(?!\d)/g },
  { kind: 'day', re: /(\d{1,2})日(?![\d后内之])/g },
  // 相对年份（同年/是年=当年，次年/翌年/来年=下一年）
  { kind: 'relYear', re: /(?:次年|翌年|来年|(?<!合)同年|是年)/g },
  // 民国纪年与中文数字
  { kind: 'rocYear', re: /民国([〇零一二三四五六七八九十百千两元廿卅卌\d]{1,6})年(?:([〇零一二三四五六七八九十两廿卅卌\d]{1,3})月(?:([〇零一二三四五六七八九十两廿卅卌\d]{1,3})日)?)?/g },
  { kind: 'cnCentury', re: /([〇零一二三四五六七八九十百千两]{1,4})世纪(初|中叶|末|前半|后半)?(?:([〇零一二三四五六七八九十两]{1,3})年代)?/g },
  { kind: 'cnYear', re: /([〇零一二三四五六七八九十百千两廿卅卌]{2,6})年(?!代)(?:([〇零一二三四五六七八九十两]{1,3})月(?:([〇零一二三四五六七八九十两]{1,3})日)?)?/g },
  { kind: 'cnDecade', re: /([〇零一二三四五六七八九十两]{1,3})年代/g },
  { kind: 'cnMonthDay', re: /([〇零一二三四五六七八九十两]{1,3})月([〇零一二三四五六七八九十两]{1,3})日/g },
  { kind: 'cnMonth', re: /([〇零一二三四五六七八九十两]{1,3})月/g },
  { kind: 'cnDay', re: /([〇零一二三四五六七八九十两]{1,3})日(?![\d后内之])/g },
];

const CENTURY_OFFSET = { 初: -40, 前半: -25, 中叶: 0, 后半: 25, 末: 40 };

// 天文纪年：公元1年=1，公元前1年=0，公元前2年=-1…… 便于直接排序
function formatYear(astro) {
  return astro > 0 ? `${astro}年` : `公元前${1 - astro}年`;
}
function monthFrac(mo) {
  return (mo - 1) / 12;
}
function dayFrac(d) {
  return (d - 1) / (12 * 31);
}

// 扫描一段文本内所有候选日期（按位置排序，重叠时保留最长/最具体者）
function scanHits(text) {
  const hits = [];
  for (const p of PATTERNS) {
    p.re.lastIndex = 0;
    let m;
    while ((m = p.re.exec(text)) !== null) {
      const start = m.index;
      if ((p.kind === 'day' || p.kind === 'cnDay') && start > 0 && !/[。！？；\n，、:：\s]/.test(text[start - 1])) continue;
      hits.push({ kind: p.kind, start, end: start + m[0].length, m });
    }
  }
  hits.sort((a, b) => a.start - b.start || b.end - a.end);
  const kept = [];
  let lastEnd = -1;
  for (const h of hits) {
    if (h.start >= lastEnd) {
      kept.push(h);
      lastEnd = h.end;
    }
  }
  return kept;
}

// 将单个命中解析为日期；依赖并更新上下文 ctx（跨句继承年份/月份）
function resolveHit(h, ctx, text) {
  const num = (i) => (h.m[i] != null ? parseInt(h.m[i], 10) : null);
  const cn = (i) => (h.m[i] != null ? cnUnitToInt(h.m[i]) : null);
  let year, month, day, display, sortVal;

  if (text != null && ['bcYear', 'bcShort', 'adYear', 'year', 'numDate', 'numYM', 'rocYear', 'eraYear', 'cnYear'].includes(h.kind)) {
    if (isPlanTarget(text, h.start, h.end)) return null; // 远期规划年份不作为叙事时间
    ctx.bio = isBioYear(text, h.start);
  }

  switch (h.kind) {
    case 'knownEvent': {
      const ev = KNOWN_EVENTS.find((k) => k[0] === h.m[1]);
      if (!ev) return null;
      // 仅在"爆发后/发生后/后，"这类叙事锚点补年份；背景引用（…以后/…时/…是/…的）跳过
      const after = text != null ? text.slice(h.end, h.end + 4) : '';
      if (!/^(爆发后|发生后|爆发，|发生，|后，|后。|之后，)/.test(after)) return null;
      const y = ev[1], mo = ev[2], d = ev[3];
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年${mo}月${d}日`;
      sortVal = y + monthFrac(mo) + dayFrac(d);
      break;
    }
    case 'bcYear': {
      const y = num(1), mo = num(2), d = num(3);
      const astro = 1 - y;
      setYear(ctx, astro, h.end);
      ctx.month = mo;
      display = `公元前${y}年` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = astro + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'bcShort': {
      const y = num(1), mo = num(2), d = num(3);
      const astro = 1 - y;
      setYear(ctx, astro, h.end);
      ctx.month = mo;
      display = `公元前${y}年` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = astro + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'adYear': {
      const y = num(1), mo = num(2), d = num(3);
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `公元${y}年` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = y + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'year': {
      const y = num(1), mo = num(2), d = num(3);
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = y + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'numDate': {
      const y = num(1), mo = num(2), d = num(3);
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年${mo}月${d}日`;
      sortVal = y + monthFrac(mo) + dayFrac(d);
      break;
    }
    case 'numYM': {
      const y = num(1), mo = num(2);
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年${mo}月`;
      sortVal = y + monthFrac(mo);
      break;
    }
    case 'century': {
      const n = num(1), q = h.m[2] || '';
      ctx.century = n;
      ctx.year = null;
      ctx.month = null;
      if (h.m[3] != null) {
        const dec = parseInt(h.m[3], 10);
        const base = (n - 1) * 100;
        display = `${n}世纪${dec}年代`;
        sortVal = base + dec + 5;
      } else {
        sortVal = (n - 1) * 100 + 50 + (CENTURY_OFFSET[q] || 0);
        display = `${n}世纪${q}`;
      }
      break;
    }
    case 'bcCentury': {
      const n = num(1), q = h.m[2] || '';
      ctx.century = -n;
      ctx.year = null;
      ctx.month = null;
      const v = -(n - 1) * 100 - 50 + (CENTURY_OFFSET[q] || 0);
      display = `公元前${n}世纪${q}`;
      sortVal = v;
      break;
    }
    case 'monthDay': {
      const mo = num(1), d = num(2);
      const iy = inheritYear(ctx, h.start, text);
      if (iy == null) return null;
      ctx.month = mo;
      display = formatYear(iy) + `${mo}月${d}日`;
      sortVal = iy + monthFrac(mo) + dayFrac(d);
      break;
    }
    case 'month': {
      const mo = num(1);
      const iy = inheritYear(ctx, h.start, text);
      if (iy == null) return null;
      ctx.month = mo;
      display = formatYear(iy) + `${mo}月`;
      sortVal = iy + monthFrac(mo);
      break;
    }
    case 'day': {
      const d = num(1);
      const iy = inheritYear(ctx, h.start, text);
      if (iy == null || ctx.month == null) return null;
      display = formatYear(iy) + `${ctx.month}月${d}日`;
      sortVal = iy + monthFrac(ctx.month) + dayFrac(d);
      break;
    }
    case 'rocYear': {
      const rn = cnYearToInt(h.m[1]);
      const y = 1911 + rn;
      const mo = cn(2), d = cn(3);
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年（民国${rn}年）` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = y + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'eraYear': {
      const era = h.m[1];
      const n = cnYearToInt(h.m[2]);
      const start = ERA_YEARS[era];
      const y = start + n - 1;
      const mo = h.m[3] != null ? cnUnitToInt(h.m[3]) : null;
      const d = h.m[4] != null ? cnUnitToInt(h.m[4]) : null;
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年（${era}${h.m[2]}年）` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = y + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'cnCentury': {
      const n = cnUnitToInt(h.m[1]);
      const q = h.m[2] || '';
      const v = (n - 1) * 100 + 50 + (CENTURY_OFFSET[q] || 0);
      display = `${n}世纪${q}`;
      sortVal = v;
      break;
    }
    case 'cnYear': {
      if (isApproxNum(h.m[1])) return null;
      const y = cnYearToInt(h.m[1]);
      const mo = cn(2), d = cn(3);
      setYear(ctx, y, h.end);
      ctx.month = mo;
      display = `${y}年` + (mo ? `${mo}月` : '') + (d ? `${d}日` : '');
      sortVal = y + (mo ? monthFrac(mo) : 0) + (d ? dayFrac(d) : 0);
      break;
    }
    case 'cnMonthDay': {
      if (isApproxNum(h.m[1])) return null;
      const mo = cn(1), d = cn(2);
      const iy = inheritYear(ctx, h.start, text);
      if (iy == null) return null;
      ctx.month = mo;
      display = formatYear(iy) + `${mo}月${d}日`;
      sortVal = iy + monthFrac(mo) + dayFrac(d);
      break;
    }
    case 'cnMonth': {
      if (isApproxNum(h.m[1])) return null;
      const mo = cn(1);
      const iy = inheritYear(ctx, h.start, text);
      if (iy == null) return null;
      ctx.month = mo;
      display = formatYear(iy) + `${mo}月`;
      sortVal = iy + monthFrac(mo);
      break;
    }
    case 'cnDay': {
      if (isApproxNum(h.m[1])) return null;
      const d = cn(1);
      const iy = inheritYear(ctx, h.start, text);
      if (iy == null || ctx.month == null) return null;
      display = formatYear(iy) + `${ctx.month}月${d}日`;
      sortVal = iy + monthFrac(ctx.month) + dayFrac(d);
      break;
    }
    case 'decade': {
      const n = num(1);
      const century = Math.floor((n - 1) / 100) + 1;
      const base = (century - 1) * 100;
      ctx.century = century;
      ctx.month = null;
      display = `${n}年代`;
      sortVal = n + 5;
      break;
    }
    case 'decadeShort': {
      const dec = num(1);
      if (dec < 0 || dec > 90) return null;
      let century = ctx.century;
      if (century == null && ctx.year != null) century = Math.floor((ctx.year - 1) / 100) + 1;
      if (century == null || century <= 0) return null;
      const base = (century - 1) * 100;
      ctx.century = century;
      ctx.month = null;
      display = `${century}世纪${dec}年代`;
      sortVal = base + dec + 5;
      break;
    }
    case 'cnDecade': {
      const dec = cnUnitToInt(h.m[1]);
      if (dec < 0 || dec > 90) return null;
      let century = ctx.century;
      if (century == null && ctx.year != null) century = Math.floor((ctx.year - 1) / 100) + 1;
      if (century == null || century <= 0) return null;
      const base = (century - 1) * 100;
      ctx.century = century;
      ctx.month = null;
      display = `${century}世纪${dec}年代`;
      sortVal = base + dec + 5;
      break;
    }
    case 'relYear': {
      if (ctx.year == null) return null;
      const w = h.m[0];
      if (w === '次年' || w === '翌年' || w === '来年') {
        setYear(ctx, ctx.year + 1, h.end);
        ctx.month = null;
        sortVal = ctx.year;
      } else {
        sortVal = ctx.year + 0.99;
      }
      display = formatYear(ctx.year);
      break;
    }
    default:
      return null;
  }
  return { start: h.start, end: h.end, year, month, day, display, sortVal };
}

// OCR 文本预处理：去掉字间空格（书扫描件常每字间有空格），收拢其余空白
function normalizeText(text) {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/([\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])/g, '$1')
    .replace(/([\u4e00-\u9fff])\s+(?=[\d年月日])/g, '$1')
    .replace(/([\d年月日])\s+(?=[\u4e00-\u9fff])/g, '$1')
    .replace(/(\d)\s+(?=[年月日])/g, '$1')
    .replace(/([年月日])\s+(?=\d)/g, '$1')
    .replace(/(\d)\s+(?=\d)/g, '$1')
    .replace(/[ \t]+/g, ' ');
}

// 去掉页眉、页码等噪声行
function stripBoilerplate(text) {
  return text
    .split('\n')
    .filter((line) => {
      const compact = line.replace(/\s+/g, '');
      if (/^\d+$/.test(compact)) return false; // 纯页码
      const noLead = compact.replace(/^\d+/, '');
      if (noLead.startsWith('中华民国史') && noLead.length <= 20) return false; // 页眉
      return true;
    })
    .join('\n');
}

function extractEvents(chapter, defaults = {}) {
  const text = stripBoilerplate(normalizeText(chapter));
  const ctx = { year: defaults.year || null, month: defaults.month || null, century: null, mainYear: defaults.year || null, yearEnd: null, bio: false };
  const dates = [];
  for (const h of scanHits(text)) {
    const d = resolveHit(h, ctx, text);
    if (d) dates.push(d);
  }
  const events = [];
  let id = 0;
  for (let i = 0; i < dates.length; i++) {
    const d = dates[i];
    const end = i + 1 < dates.length ? dates[i + 1].start : text.length;
    const body = text
      .substring(d.end, end)
      .replace(/\s+/g, ' ')
      .replace(/^[\s,，、:：;；\-·.。]+/, '')
      .trim()
      .slice(0, 500);
    if (body.replace(/[\s\d,，、。:：;；\-·]/g, '').length < 4) continue;
    let fullText = body;
    if (lacksSubject(body)) {
      const prefix = subjectPrefix(text, d.start);
      if (prefix && prefix !== body) fullText = prefix + '，' + body;
    }
    events.push({ id: id++, date: d.display, sortVal: d.sortVal, text: fullText });
  }
  events.sort((a, b) => a.sortVal - b.sortVal);
  return events;
}

// ---------- AI 总结（分批） ----------

const BATCH_SIZE = 30;

async function summarizeAll(events, onProgress, signal) {
  const batches = [];
  for (let i = 0; i < events.length; i += BATCH_SIZE) batches.push(events.slice(i, i + BATCH_SIZE));
  const results = new Map();
  let mode = 'ai';
  for (let b = 0; b < batches.length; b++) {
    if (signal.aborted) throw new DOMException('已取消', 'AbortError');
    onProgress(b + 1, batches.length);
    const batch = batches[b];
    const resp = await offlineRequest('/api/summarize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ events: batch.map((e) => ({ id: e.id, date: e.date, text: e.text })) }),
      signal,
    });
    let data = {};
    try {
      data = await resp.json();
    } catch {
      /* ignore */
    }
    if (!resp.ok) throw new Error(`${data.error || '总结失败'}（第 ${b + 1}/${batches.length} 批）`);
    mode = data.mode || mode;
    for (const r of data.results || []) results.set(r.id, r);
  }
  return {
    mode,
    events: events.map((e) => {
      const r = results.get(e.id) || {};
      return { ...e, title: (r.title || '').trim() || e.text.slice(0, 12), summary: (r.summary || '').trim() || e.text };
    }),
  };
}

// ---------- 刻度 ----------

function sortValToParts(s) {
  const y = Math.floor(s);
  const frac = s - y;
  const m0 = Math.floor(frac * 12);
  const d = Math.floor((frac * 12 - m0) * 30.5) + 1;
  return { y, m: m0 + 1, d };
}
function partsToSortVal(y, m, d) {
  return y + (m - 1) / 12 + (d - 1) / (12 * 31);
}
function makeDate(y, m, d) {
  const dt = new Date(0);
  dt.setFullYear(y, m, d);
  dt.setHours(0, 0, 0, 0);
  return dt;
}
function niceStep(span) {
  const target = span / 6;
  for (const s of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) if (s >= target) return s;
  return 2000;
}
function yearTicks(min, max, step) {
  const ticks = [];
  const start = Math.ceil(min / step) * step;
  for (let v = start; v <= max + 1e-9; v += step) ticks.push({ v, label: formatYear(v) });
  return ticks;
}
function monthTicks(min, max) {
  const p = sortValToParts(min);
  const ticks = [];
  let y = p.y, m = p.m;
  for (let k = 0; k < 40; k++) {
    const v = partsToSortVal(y, m, 1);
    if (v > max) break;
    if (v >= min) ticks.push({ v, label: `${m}月` });
    m++;
    if (m > 12) { m = 1; y++; }
  }
  return ticks;
}
function dayTicks(min, max) {
  const p = sortValToParts(min);
  const anchor = makeDate(p.y, p.m - 1, p.d);
  const ticks = [];
  for (let k = 0; k < 120; k++) {
    const dt = new Date(anchor.getTime());
    dt.setDate(dt.getDate() + k);
    const v = partsToSortVal(dt.getFullYear(), dt.getMonth() + 1, dt.getDate());
    if (v > max) break;
    if (v < min) continue;
    ticks.push({ v, label: `${dt.getMonth() + 1}月${dt.getDate()}日` });
  }
  return ticks;
}
// 刻度粒度随可视范围自适应
// ---------- 渲染 ----------

const state = {
  events: [],
  mode: 'horizontal',
  viewMin: 0,
  viewMax: 1,
};

const MODE_KEY = 'timelineAppMode';
let appMode = 'history'; // 'history' | 'personal'

function el(tag, cls) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  return node;
}

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// ---------- 事件分类（政治/军事/经济/文化/外交） ----------

const HISTORY_CATS = {
  military: { label: '军事', color: '#b23a2e' },
  politics: { label: '政治', color: '#6b5b8e' },
  economy: { label: '经济', color: '#b08a3e' },
  culture: { label: '文化', color: '#3d6a8a' },
  diplomacy: { label: '外交', color: '#4f8a6b' },
};

const HISTORY_CAT_ORDER = ['diplomacy', 'economy', 'culture', 'military'];

const HISTORY_CAT_KEYWORDS = {
  diplomacy: ['和亲', '出使', '条约', '会盟', '议和', '和议', '之盟', '签订', '和好', '和约', '来朝', '归附', '朝贡', '封贡', '互市', '岁币', '纳贡', '遣使', '通好', '修好', '通使', '质子', '盟约', '入贡', '册封', '使节', '邦交', '下西洋', '和戎'],
  economy: ['盐铁', '均输', '平准', '交子', '一条鞭', '摊丁', '货币', '市舶', '通商', '开矿', '漕运', '屯田', '税', '农', '粮', '铸', '榷', '赋', '役', '桑', '织', '垦', '银', '铜', '钞', '水利', '河工', '仓', '赈', '稻', '货', '农桑', '钱币', '洋务'],
  culture: ['诗', '词', '经', '史', '著', '撰', '成书', '寺', '佛', '刻', '历', '碑', '画', '印刷', '造纸', '儒', '艺', '医', '书院', '太学', '石经', '译', '通鉴', '天文', '发明', '取经', '求法', '著书', '藏经', '经文', '编修'],
  military: ['战', '征', '伐', '攻', '讨', '灭', '剿', '大捷', '起义', '之乱', '之变', '叛乱', '兵变', '起兵', '北伐', '南征', '东征', '西征', '用兵', '守卫', '保卫', '鏖战', '兵败', '陷', '围', '破', '侵', '南下', '入侵', '攻城'],
};

// ---------- 个人大事记分类（学业/工作/家庭/健康/旅行/纪念） ----------

const PERSONAL_CATS = {
  education: { label: '学业', color: '#3d6a8a' },
  career: { label: '工作', color: '#b08a3e' },
  family: { label: '家庭', color: '#a04a5e' },
  health: { label: '健康', color: '#4f8a6b' },
  travel: { label: '旅行', color: '#6b5b8e' },
  memory: { label: '纪念', color: '#b23a2e' },
};

const PERSONAL_CAT_ORDER = ['education', 'career', 'family', 'health', 'travel', 'memory'];

const PERSONAL_CAT_KEYWORDS = {
  education: ['上学', '入学', '小学', '初中', '高中', '大学', '大专', '毕业', '高考', '中考', '考研', '录取', '学位', '论文', '答辩', '留学', '博士', '硕士', '本科', '保研', '考取', '考入', '就读', '开学', '择校'],
  career: ['工作', '入职', '离职', '升职', '晋升', '创业', '公司', '面试', '转行', '跳槽', '退休', '实习', '转正', '加班', '项目', '开会', '签约', '辞职', '就业', '应聘', 'offer'],
  family: ['结婚', '离婚', '出生', '生子', '生女', '孩子', '父母', '家人', '搬家', '买房', '购房', '订婚', '家庭', '娶', '嫁', '产子'],
  health: ['病', '手术', '住院', '体检', '康复', '受伤', '疫苗', '发烧', '感冒', '就医'],
  travel: ['旅行', '旅游', '出差', '游玩', '景点', '航班', '高铁', '出发', '抵达', '出游', '度假', '观光'],
  memory: ['生日', '纪念', '周年', '纪念日', '第一次', '首次', '难忘', '回忆'],
};

function activeCats() { return appMode === 'personal' ? PERSONAL_CATS : HISTORY_CATS; }
function activeCatOrder() { return appMode === 'personal' ? PERSONAL_CAT_ORDER : HISTORY_CAT_ORDER; }
function activeCatKeywords() { return appMode === 'personal' ? PERSONAL_CAT_KEYWORDS : HISTORY_CAT_KEYWORDS; }

function classifyEvent(e) {
  if (e.kind === 'war') return 'military';
  if (e.kind === 'founding') return 'politics';
  const text = (e.title || '') + ' ' + (e.summary || '');
  const keywords = activeCatKeywords();
  for (const key of activeCatOrder()) {
    if (keywords[key].some((k) => text.includes(k))) return key;
  }
  return appMode === 'personal' ? 'memory' : 'politics';
}

// ---------- 关系时间线：情绪判定（本地关键词） ----------

const EMO_META = {
  positive: { label: '甜蜜', color: '#d9708a', emoji: '❤' },
  negative: { label: '低潮', color: '#6b7d9c', emoji: '⚡' },
  neutral: { label: '平淡', color: '#b9ae9a', emoji: '·' },
};

const EMO_POS_WORDS = ['想你', '爱你', '喜欢你', '么么哒', '亲亲', '抱抱', '晚安', '早安', '宝贝', '亲爱的', '在一起', '好想你', '心动', '幸福', '开心', '笑死', '哈哈', '想见你', '陪我', '约会', '见面', '关心', '担心你', '注意身体', '早点睡', '吃了吗', '么么', '抱', '甜', '暖暖', '惊喜', '礼物', '求婚', '告白', '表白'];
const EMO_NEG_WORDS = ['吵架', '争吵', '分手', '冷战', '别烦', '烦', '滚', '讨厌', '恨', '气死', '气人', '无语', '算了', '随便', '失望', '难过', '哭', '崩溃', '受不了', '拉黑', '删除好友', '别联系', '别理我', '混蛋', '恶心', '对不起', '道歉', '认错', '委屈', '生气', '发火', '闹', '不理', '心累', '累了', '散了吧', '离婚', '分开', '沉默', '不理我'];
const EMO_POS_EMOJI = ['😊', '😍', '🥰', '😘', '❤', '💕', '💖', '💗', '💘', '💞', '🌹', '💐', '😁', '😂', '🤣', '😆', '🥳', '😄', '😃', '😀'];
const EMO_NEG_EMOJI = ['😭', '😢', '😡', '🤬', '💔', '😠', '🙄', '😤', '🥲', '😞', '😔', '😣', '😖', '😫', '😩'];

function emotionOf(text) {
  let pos = 0, neg = 0;
  for (const w of EMO_POS_WORDS) if (text.includes(w)) pos++;
  for (const w of EMO_NEG_WORDS) if (text.includes(w)) neg++;
  for (const e of EMO_POS_EMOJI) if (text.includes(e)) pos++;
  for (const e of EMO_NEG_EMOJI) if (text.includes(e)) neg++;
  return { pos, neg };
}

function renderVertical() {
  timeline.innerHTML = '';
  const list = el('div', 'vlist');
  state.events.forEach((e, i) => {
    const item = el('div', 'vitem');
    item.dataset.idx = i;
    const cat = classifyEvent(e);
    const catMeta = activeCats()[cat];
    item.style.setProperty('--cat-color', catMeta.color);
    const d = el('span', 'vdate');
    d.textContent = e.date;
    const badge = el('span', 'vcat');
    badge.textContent = catMeta.label;
    badge.style.color = catMeta.color;
    badge.style.borderColor = catMeta.color;
    const editBtn = el('button', 'edit-btn');
    editBtn.type = 'button';
    editBtn.textContent = '编辑';
    const t = el('div', 'vtitle');
    t.textContent = e.title;
    const s = el('div', 'vsum');
    s.textContent = e.summary;
    item.append(d, badge, editBtn, t, s);
    list.appendChild(item);
  });
  timeline.appendChild(list);
}

function dataRange() {
  if (!state.events.length) return { min: 0, max: 1 };
  let min = Infinity, max = -Infinity;
  for (const e of state.events) {
    if (e.sortVal < min) min = e.sortVal;
    if (e.sortVal > max) max = e.sortVal;
  }
  return { min, max };
}
function resetView() {
  const { min, max } = dataRange();
  const pad = (max - min) * 0.02 || 1;
  state.viewMin = min - pad;
  state.viewMax = max + pad;
}

function render() {
  timeline.classList.add('vertical');
  if (appMode === 'relationship') renderRelationship();
  else renderVertical();
}

function renderRelationship() {
  timeline.innerHTML = '';
  const list = el('div', 'vlist');
  state.events.forEach((e, i) => {
    const item = el('div', 'vitem');
    item.dataset.idx = i;
    const emo = EMO_META[e.emotion] || EMO_META.neutral;
    item.style.setProperty('--cat-color', emo.color);
    const d = el('span', 'vdate');
    d.textContent = e.date;
    const badge = el('span', 'vcat');
    badge.textContent = emo.emoji + ' ' + emo.label;
    badge.style.color = emo.color;
    badge.style.borderColor = emo.color;
    const editBtn = el('button', 'edit-btn');
    editBtn.type = 'button';
    editBtn.textContent = '编辑';
    const t = el('div', 'vtitle');
    t.textContent = e.title;
    const s = el('div', 'vsum');
    s.textContent = e.summary;
    const bar = el('div', 'rel-bar');
    bar.style.color = emo.color;
    const lvl = Math.max(1, Math.min(5, Math.ceil((e.intensity || 1) / 2)));
    for (let k = 0; k < 5; k++) {
      const seg = el('span', 'rel-seg' + (k < lvl ? ' on' : ''));
      bar.appendChild(seg);
    }
    item.append(d, badge, editBtn, t, s, bar);
    list.appendChild(item);
  });
  timeline.appendChild(list);
}

function renderCatLegend() {
  catLegend.innerHTML = '';
  if (appMode === 'relationship') {
    for (const key of ['positive', 'negative', 'neutral']) {
      const meta = EMO_META[key];
      const item = el('span', 'cat-legend-item');
      const dot = el('i', 'cat-dot');
      dot.style.background = meta.color;
      item.append(dot, document.createTextNode(meta.label));
      catLegend.appendChild(item);
    }
    const hint = el('span', 'cat-legend-item');
    hint.textContent = '· 色块越多＝情绪越强烈';
    catLegend.appendChild(hint);
    return;
  }
  const cats = activeCats();
  for (const key of Object.keys(cats)) {
    const item = el('span', 'cat-legend-item');
    const dot = el('i', 'cat-dot');
    dot.style.background = cats[key].color;
    item.append(dot, document.createTextNode(cats[key].label));
    catLegend.appendChild(item);
  }
}

// ---------- 事件绑定 ----------

const chapter = document.getElementById('chapter');
const generate = document.getElementById('generate');
const cancelBtn = document.getElementById('cancel');
const status = document.getElementById('status');
const uploadBtn = document.getElementById('upload-btn');
const fileInput = document.getElementById('file-input');
const rangeOverlay = document.getElementById('range-overlay');
const rangeFile = document.getElementById('range-file');
const rangeStart = document.getElementById('range-start');
const rangeEnd = document.getElementById('range-end');
const rangeConfirm = document.getElementById('range-confirm');
const rangeCancel = document.getElementById('range-cancel');
const rangeError = document.getElementById('range-error');
const defaultYear = document.getElementById('default-year');
const defaultMonth = document.getElementById('default-month');
const pageRange = document.getElementById('page-range');
const appendOpt = document.getElementById('append-opt');
const exportTextBtn = document.getElementById('export-text');
const exportTimelineBtn = document.getElementById('export-timeline');
const geoBtn = document.getElementById('geo-btn');
const graphBtn = document.getElementById('graph-btn');
const graphOverlay = document.getElementById('graph-overlay');
const graphEl = document.getElementById('graph');
const graphDetail = document.getElementById('graph-detail');
const graphStatus = document.getElementById('graph-status');
const graphClose = document.getElementById('graph-close');
const parallelOverlay = document.getElementById('parallel-overlay');
const parallelEvent = document.getElementById('parallel-event');
const parallelChange = document.getElementById('parallel-change');
const parallelGenerate = document.getElementById('parallel-generate');
const parallelStatus = document.getElementById('parallel-status');
const parallelResult = document.getElementById('parallel-result');
const parallelClose = document.getElementById('parallel-close');
const confirmOverlay = document.getElementById('confirm-overlay');
const confirmTitle = document.getElementById('confirm-title');
const confirmMessage = document.getElementById('confirm-message');
const confirmOk = document.getElementById('confirm-ok');
const confirmCancel = document.getElementById('confirm-cancel');

// 自定义确认弹窗（window.confirm 在 Electron 中不受支持，改用页面内弹窗，返回 Promise<boolean>）
let confirmResolve = null;
function confirmDialog(message, title) {
  confirmTitle.textContent = title || '确认';
  confirmMessage.textContent = message;
  confirmOverlay.classList.remove('hidden');
  return new Promise((resolve) => { confirmResolve = resolve; });
}
function closeConfirm(result) {
  confirmOverlay.classList.add('hidden');
  if (confirmResolve) { confirmResolve(result); confirmResolve = null; }
}
confirmOk.addEventListener('click', () => closeConfirm(true));
confirmCancel.addEventListener('click', () => closeConfirm(false));
confirmOverlay.addEventListener('click', (e) => { if (e.target === confirmOverlay) closeConfirm(false); });
const appendMode = document.getElementById('append-mode');
const clearTimelineBtn = document.getElementById('clear-timeline');
const editorOverlay = document.getElementById('editor-overlay');
const editDate = document.getElementById('edit-date');
const editTitle = document.getElementById('edit-title');
const editSummary = document.getElementById('edit-summary');
const editError = document.getElementById('edit-error');
const editSaveBtn = document.getElementById('edit-save');
const editCancelBtn = document.getElementById('edit-cancel');
const editDeleteBtn = document.getElementById('edit-delete');
const archiveName = document.getElementById('archive-name');
const archiveSaveBtn = document.getElementById('archive-save');
const archiveList = document.getElementById('archive-list');
const presetTangBtn = document.getElementById('preset-tang');
const presetHanBtn = document.getElementById('preset-han');
const presetSongBtn = document.getElementById('preset-song');
const presetMingBtn = document.getElementById('preset-ming');
const presetQingBtn = document.getElementById('preset-qing');
const wrap = document.getElementById('timeline-wrap');
const timeline = document.getElementById('timeline');
const headerSeal = document.getElementById('header-seal');
const headerTitle = document.getElementById('header-title');
const headerSub = document.getElementById('header-sub');
const modeHistoryBtn = document.getElementById('mode-history');
const modePersonalBtn = document.getElementById('mode-personal');
const modeRelationshipBtn = document.getElementById('mode-relationship');
const presetSection = document.getElementById('preset-section');
const catLegend = document.getElementById('cat-legend');

let abortController = null;
let lastText = '';

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`;
}

function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportText() {
  if (!lastText) return;
  downloadFile(`识别文字_${stamp()}.txt`, lastText, 'text/plain;charset=utf-8');
}

function exportTimeline() {
  if (state.events.length === 0) return;
  const names = { personal: '个人大事记', relationship: '关系时间线', history: '历史事件时间线' };
  const heading = '# ' + (names[appMode] || names.history);
  const fname = (names[appMode] || names.history) + `_${stamp()}.md`;
  const lines = [heading, ''];
  for (const e of state.events) {
    lines.push(`## ${e.date}`);
    lines.push(`**${e.title}**`);
    lines.push('');
    lines.push(e.summary);
    lines.push('');
  }
  downloadFile(fname, lines.join('\n'), 'text/markdown;charset=utf-8');
}

function refreshExportButtons() {
  exportTextBtn.hidden = !lastText;
  exportTimelineBtn.hidden = state.events.length === 0;
  geoBtn.hidden = state.events.length === 0 || appMode === 'relationship';
  graphBtn.hidden = state.events.length < 2 || appMode === 'relationship';
  clearTimelineBtn.hidden = state.events.length === 0;
}

// ---------- 本地保存（保存 & 继续上次） ----------

function storageKey() {
  return appMode === 'personal' ? 'personalTimelineState'
    : appMode === 'relationship' ? 'relationshipTimelineState'
    : 'historyTimelineState';
}

function saveState() {
  try {
    exhibitionStore.setItem(storageKey(), JSON.stringify({ events: state.events, mode: state.mode }));
  } catch (e) { /* 存储满或不可用则忽略 */ }
}

function loadState() {
  try {
    const raw = exhibitionStore.getItem(storageKey());
    if (!raw) return false;
    const data = JSON.parse(raw);
    if (Array.isArray(data.events) && data.events.length) {
      state.events = data.events;
      state.mode = state.events.length > 1500 ? 'vertical' : data.mode === 'vertical' ? 'vertical' : 'horizontal';
      return true;
    }
  } catch (e) { /* 数据损坏则忽略 */ }
  return false;
}

function clearState() {
  try { exhibitionStore.removeItem(storageKey()); } catch (e) { /* ignore */ }
  state.events = [];
  lastText = '';
  wrap.classList.add('hidden');
  hideMap();
  render();
  refreshExportButtons();
  status.textContent = '已清空时间线';
}

function mergeEvents(existing, incoming) {
  const seen = new Set(existing.map((e) => e.date + '|' + e.text));
  const merged = existing.concat(incoming.filter((e) => !seen.has(e.date + '|' + e.text)));
  merged.sort((a, b) => a.sortVal - b.sortVal);
  return merged;
}

// ---------- 编辑事件 ----------

let editingIndex = -1;

function parseDateInput(str) {
  const s = str.trim();
  const ctx = { year: null, month: null };
  const hits = scanHits(s);
  if (!hits.length) return null;
  const d = resolveHit(hits[0], ctx, s);
  return d && d.display ? d : null;
}

function openEditor(index) {
  const e = state.events[index];
  if (!e) return;
  editingIndex = index;
  editDate.value = e.date;
  editTitle.value = e.title || '';
  editSummary.value = e.summary || '';
  editError.textContent = '';
  editorOverlay.classList.remove('hidden');
  editDate.focus();
}

function closeEditor() {
  editingIndex = -1;
  editorOverlay.classList.add('hidden');
}

function saveEdit() {
  if (editingIndex < 0) return;
  const e = state.events[editingIndex];
  const d = parseDateInput(editDate.value);
  if (!d) {
    editError.textContent = '日期无法识别，请用「1932年1月28日」或「19世纪中叶」这样的格式';
    return;
  }
  e.date = d.display;
  e.sortVal = d.sortVal;
  e.title = editTitle.value.trim() || e.title;
  e.summary = editSummary.value.trim() || e.summary;
  state.events.sort((a, b) => a.sortVal - b.sortVal);
  closeEditor();
  resetView();
  render();
  saveState();
  status.textContent = '已更新事件';
}

function deleteEdit() {
  if (editingIndex < 0) return;
  state.events.splice(editingIndex, 1);
  closeEditor();
  resetView();
  render();
  saveState();
  status.textContent = '已删除事件';
}

// ---------- 时间线归档 ----------

function archiveStorageKey() {
  return appMode === 'personal' ? 'personalTimelineArchive'
    : appMode === 'relationship' ? 'relationshipTimelineArchive'
    : 'historyTimelineArchive';
}

function getArchive() {
  try {
    const raw = exhibitionStore.getItem(archiveStorageKey());
    return raw ? JSON.parse(raw) : [];
  } catch (e) { return []; }
}

function setArchive(list) {
  try { exhibitionStore.setItem(archiveStorageKey(), JSON.stringify(list)); } catch (e) { /* ignore */ }
}

function renderArchiveList() {
  archiveList.innerHTML = '';
  const list = getArchive();
  if (!list.length) {
    archiveList.textContent = '（暂无归档）';
    return;
  }
  list.forEach((a) => {
    const item = el('div', 'archive-item');
    const nameBtn = el('button', 'name');
    nameBtn.type = 'button';
    nameBtn.textContent = `${a.name}（${a.events.length} 个事件）`;
    nameBtn.title = '点击载入';
    nameBtn.addEventListener('click', () => loadArchive(a.name));
    const delBtn = el('button', 'del');
    delBtn.type = 'button';
    delBtn.textContent = '删除';
    delBtn.addEventListener('click', () => deleteArchive(a.name));
    item.append(nameBtn, delBtn);
    archiveList.appendChild(item);
  });
}

function archiveCurrent() {
  const name = archiveName.value.trim();
  if (!name) {
    archiveName.focus();
    return;
  }
  if (!state.events.length) {
    status.textContent = '当前没有时间线可归档';
    return;
  }
  const list = getArchive();
  const entry = { name, events: state.events.slice(), savedAt: Date.now() };
  const idx = list.findIndex((a) => a.name === name);
  if (idx >= 0) list[idx] = entry; else list.push(entry);
  setArchive(list);
  archiveName.value = '';
  renderArchiveList();
  status.textContent = `已归档「${name}」（${entry.events.length} 个事件）`;
}

async function loadArchive(name) {
  const entry = getArchive().find((a) => a.name === name);
  if (!entry) return;
  if (state.events.length && !(await confirmDialog(`载入「${name}」将替换当前时间线（当前 ${state.events.length} 个事件）。确定？`))) return;
  state.events = entry.events.slice();
  state.mode = state.events.length > 1500 ? 'vertical' : 'horizontal';
  resetView();
  render();
  wrap.classList.remove('hidden');
  refreshExportButtons();
  saveState();
  syncMap();
  status.textContent = `已载入归档「${name}」（${entry.events.length} 个事件）`;
}

async function deleteArchive(name) {
  if (!(await confirmDialog(`删除归档「${name}」？`))) return;
  setArchive(getArchive().filter((a) => a.name !== name));
  renderArchiveList();
}

// ---------- 朝代时间线（预置） ----------

async function loadPreset(key) {
  if (state.events.length && !(await confirmDialog(`载入朝代时间线将替换当前时间线（当前 ${state.events.length} 个事件）。确定？`))) return;
  try {
    status.textContent = '正在载入朝代时间线…';
    const resp = await offlineRequest(`/data/${key}.json`);
    if (!resp.ok) throw new Error('加载失败');
    const data = await resp.json();
    state.events = (data.events || [])
      .map((e, i) => {
        const d = parseDateInput(e.date);
        return {
          id: i,
          date: e.date,
          sortVal: d ? d.sortVal : 0,
          title: e.title,
          summary: e.summary,
          text: e.title,
          place: e.place || null,
          lat: e.lat,
          lng: e.lng,
          kind: e.kind || null,
          year: calendarYearStr(e.date),
        };
      })
      .sort((a, b) => a.sortVal - b.sortVal);
    state.mode = state.events.length > 1500 ? 'vertical' : 'horizontal';
    resetView();
    render();
    wrap.classList.remove('hidden');
    refreshExportButtons();
    saveState();
    syncMap();
    mapEraTag.textContent = data.name;
    status.textContent = `已载入「${data.name}」时间线（${state.events.length} 个事件）`;
  } catch (err) {
    status.textContent = '出错了：' + err.message;
  }
}

function beginOperation() {
  abortController = new AbortController();
  generate.disabled = true;
  cancelBtn.hidden = false;
  exportTextBtn.hidden = true;
  exportTimelineBtn.hidden = true;
}
function endOperation() {
  generate.disabled = false;
  cancelBtn.hidden = true;
  abortController = null;
}

function demoResults(events) {
  return events.map((e) => ({
    ...e,
    title: e.text.length > 12 ? e.text.slice(0, 12) + '…' : e.text,
    summary: e.text,
  }));
}

async function start(text, sourceNote, defaults = {}) {
  try {
    lastText = text;
    const events = extractEvents(text, defaults);
    if (events.length === 0) {
      status.textContent = '未识别到日期（支持 1932年1月28日 / 民国二十一年 / 一九三二年 / 一月二十八日 等）';
      wrap.classList.add('hidden');
      refreshExportButtons();
      return;
    }
    const progress = (done, total) => {
      status.textContent = `已识别 ${events.length} 个事件，正在生成总结 ${done}/${total} 批…`;
    };
    let result;
    if (events.length > 5000) {
      const batches = Math.ceil(events.length / BATCH_SIZE);
      const ok = await confirmDialog(
        `检测到 ${events.length} 个事件，AI 总结需要 ${batches} 次调用，耗时较长且会产生费用。\n\n点「确定」继续 AI 总结；点「取消」则直接生成时间线（不调用 AI）。\n\n建议：缩小 OCR 页码范围（一次一章，几十页为宜）。`
      );
      result = ok ? await summarizeAll(events, progress, abortController.signal) : { mode: 'demo', events: demoResults(events) };
    } else {
      result = await summarizeAll(events, progress, abortController.signal);
    }
    const wasAppend = appendMode.checked && state.events.length > 0;
    state.events = wasAppend ? mergeEvents(state.events, result.events) : result.events;
    const MAX_RENDER = 5000;
    const totalCount = state.events.length;
    if (totalCount > MAX_RENDER) state.events = state.events.slice(0, MAX_RENDER);
    const modeNote = result.mode === 'ai' ? 'AI 总结' : '演示模式（未配置 API Key）';
    const suffix = sourceNote ? ' · ' + sourceNote : '';
    if (totalCount > MAX_RENDER) {
      state.mode = 'vertical';
      status.textContent = `事件过多（共 ${totalCount} 个），为避免卡死仅显示前 ${MAX_RENDER} 个，请缩小 OCR 页码范围${suffix}`;
    } else if (state.events.length > 1500) {
      state.mode = 'vertical';
      status.textContent = `完成，共 ${state.events.length} 个事件（${modeNote}）。事件过多已切换纵向${suffix}`;
    } else {
      state.mode = 'horizontal';
      status.textContent = `完成，共 ${state.events.length} 个事件（${modeNote}）${suffix}`;
    }
    if (wasAppend) status.textContent += ' · 已追加到现有时间线';
    resetView();
    render();
    wrap.classList.remove('hidden');
    refreshExportButtons();
    saveState();
    syncMap();
  } catch (err) {
    status.textContent = err.name === 'AbortError' ? '已取消' : '出错了：' + err.message;
  }
}

function readDefaults() {
  return {
    year: parseInt(defaultYear.value, 10) || null,
    month: parseInt(defaultMonth.value, 10) || null,
  };
}

function yearFromFilename(name) {
  const m = name.match(/(?:19|20)\d{2}/);
  return m ? parseInt(m[0], 10) : null;
}

// ---------- 关系时间线：聊天记录解析 ----------

function clipStr(s, n) {
  return s.length > n ? s.slice(0, n) + '…' : s;
}

function parseChatLine(line) {
  const s = line.trim();
  if (!s) return null;
  const m = s.match(/^\[?\s*(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?\s*\]?\s*/);
  if (!m) return { type: 'text', content: s };
  const date = { y: +m[1], mo: +m[2], d: +m[3] };
  let rest = s.slice(m[0].length);
  let time = null;
  const t = rest.match(/^(\d{1,2}):(\d{2})(?::(\d{2}))?\s*\]?\s*/);
  if (t) { time = `${t[1]}:${t[2].padStart(2, '0')}`; rest = rest.slice(t[0].length); }
  const inline = rest.match(/^([^\s:：]{1,20})\s*[：:]\s*([\s\S]*)$/);
  if (inline) {
    return { type: 'message', date, time, speaker: inline[1], content: inline[2].trim() };
  }
  const header = rest.match(/^([^\s:：]{1,20})\s*$/);
  if (header) {
    return { type: 'header', date, time, speaker: header[1] };
  }
  return { type: 'text', content: s };
}

function parseChat(text) {
  const lines = text.split(/\r?\n/);
  const messages = [];
  let curSpeaker = null, curDate = null, curTime = null;
  for (const raw of lines) {
    const p = parseChatLine(raw);
    if (!p) continue;
    if (p.type === 'header') {
      curSpeaker = p.speaker; curDate = p.date; curTime = p.time;
    } else if (p.type === 'message') {
      curSpeaker = p.speaker; curDate = p.date; curTime = p.time;
      if (p.content) messages.push({ speaker: p.speaker, date: p.date, time: p.time, content: p.content });
    } else {
      if (curSpeaker && curDate && p.content) messages.push({ speaker: curSpeaker, date: curDate, time: curTime, content: p.content });
    }
  }
  return messages;
}

function chatSortVal(date) {
  return date.y + (date.mo - 1) / 12 + (date.d - 1) / (12 * 31);
}

function startRelationship(text) {
  const messages = parseChat(text);
  if (!messages.length) {
    status.textContent = '没有识别到聊天记录（请确认含「日期 + 昵称 + 内容」，例如 2023/5/1 张三: 你好）';
    wrap.classList.add('hidden');
    refreshExportButtons();
    return;
  }
  lastText = text;
  const dayMap = new Map();
  for (const m of messages) {
    const key = `${m.date.y}-${String(m.date.mo).padStart(2, '0')}-${String(m.date.d).padStart(2, '0')}`;
    let day = dayMap.get(key);
    if (!day) { day = { date: m.date, list: [], pos: 0, neg: 0 }; dayMap.set(key, day); }
    const emo = emotionOf(m.content);
    day.pos += emo.pos;
    day.neg += emo.neg;
    day.list.push(m);
  }
  const days = [...dayMap.values()].sort((a, b) => chatSortVal(a.date) - chatSortVal(b.date));
  const events = [];
  let id = 0;
  const push = (dateObj, title, summary, emotion, intensity, text) => {
    events.push({
      id: id++,
      date: `${dateObj.y}年${dateObj.mo}月${dateObj.d}日`,
      sortVal: chatSortVal(dateObj),
      title, summary, text, emotion, intensity,
    });
  };
  const first = days[0];
  if (first) {
    const fmsg = first.list[0];
    push(first.date, '初识', `${fmsg.speaker}：${clipStr(fmsg.content, 40)}`, 'positive', 1, fmsg.content);
  }
  const rest = days.slice(1);
  const negDays = rest.filter((d) => d.neg > d.pos).sort((a, b) => b.neg - a.neg).slice(0, 4);
  const posDays = rest.filter((d) => d.pos > d.neg).sort((a, b) => b.pos - a.pos).slice(0, 4);
  const highlights = [
    ...negDays.map((d) => ({ d, kind: 'negative' })),
    ...posDays.map((d) => ({ d, kind: 'positive' })),
  ].sort((a, b) => chatSortVal(a.d.date) - chatSortVal(b.d.date));
  for (const h of highlights) {
    const d = h.d;
    let best = d.list[0], bestScore = 0;
    for (const m of d.list) {
      const e = emotionOf(m.content);
      const sc = h.kind === 'negative' ? e.neg : e.pos;
      if (sc > bestScore) { bestScore = sc; best = m; }
    }
    const intensity = h.kind === 'negative' ? d.neg : d.pos;
    const title = h.kind === 'negative'
      ? (/(分手|离婚)/.test(best.content) ? '分手危机' : /冷战|不理/.test(best.content) ? '冷战' : '争吵')
      : '甜蜜时刻';
    push(d.date, title, `${best.speaker}：${clipStr(best.content, 40)}`, h.kind, intensity, best.content);
  }
  state.events = events.sort((a, b) => a.sortVal - b.sortVal);
  resetView();
  render();
  wrap.classList.remove('hidden');
  refreshExportButtons();
  saveState();
  status.textContent = `已还原关系时间线：${messages.length} 条消息 · ${days.length} 天 · ${events.length} 个关键节点`;
}

// 按当前模式路由文本处理：关系时间线走聊天解析，其余走通用时间线
async function processText(text, sourceNote, defaults) {
  if (appMode === 'relationship') {
    startRelationship(text);
    return;
  }
  await start(text, sourceNote, defaults);
}

function run() {
  const text = chapter.value.trim();
  if (!text) {
    status.textContent = appMode === 'relationship'
      ? '请粘贴聊天记录'
      : '请粘贴章节内容，或点击“上传 PDF / TXT”';
    return;
  }
  if (text === '根本就没有这样的历史') {
    openParallelMode();
    return;
  }
  beginOperation();
  processText(text, undefined, readDefaults()).finally(endOperation);
}

let pendingPdf = null;

async function handlePdfFile(file) {
  const defaults = {
    year: parseInt(defaultYear.value, 10) || yearFromFilename(file.name) || null,
    month: parseInt(defaultMonth.value, 10) || null,
  };
  beginOperation();
  try {
    status.textContent = '正在上传并解析 PDF…';
    const upResp = await offlineRequest('/api/pdf', { method: 'POST', body: await file.arrayBuffer(), signal: abortController.signal });
    const info = await upResp.json().catch(() => ({}));
    if (!upResp.ok) throw new Error(info.error || '上传失败');
    pendingPdf = {
      id: info.id,
      pageCount: info.pageCount,
      hasTextLayer: info.hasTextLayer,
      fileName: file.name,
      defaults,
    };
    openRangeDialog();
  } catch (err) {
    status.textContent = err.name === 'AbortError' ? '已取消' : '出错了：' + err.message;
  } finally {
    endOperation();
  }
}

function openRangeDialog() {
  const p = pendingPdf;
  rangeFile.textContent = `已上传：${p.fileName}（共 ${p.pageCount} 页）`;
  rangeStart.max = p.pageCount;
  rangeEnd.max = p.pageCount;
  rangeStart.value = 1;
  rangeEnd.value = p.pageCount;
  rangeError.textContent = '';
  rangeOverlay.classList.remove('hidden');
  rangeStart.focus();
  status.textContent = '请选择页码范围，然后点“生成时间线”';
}

async function closePendingPdf() {
  const p = pendingPdf;
  pendingPdf = null;
  if (p) {
    try { await offlineRequest(`/api/pdf/${p.id}/close`, { method: 'POST' }); } catch { /* ignore */ }
  }
}

async function cancelRangeDialog() {
  rangeOverlay.classList.add('hidden');
  await closePendingPdf();
  status.textContent = '已取消';
}

async function confirmRangeDialog() {
  const p = pendingPdf;
  if (!p) return;
  const from = Math.max(1, parseInt(rangeStart.value, 10) || 1);
  const to = Math.min(p.pageCount, parseInt(rangeEnd.value, 10) || p.pageCount);
  if (to < from) {
    rangeError.textContent = '结束页不能小于起始页';
    return;
  }
  const pages = to - from + 1;
  if (pages > 300) {
    const ok = await confirmDialog(
      `该 PDF 共 ${p.pageCount} 页，本次将处理 ${pages} 页，内容可能过多。\n\n建议一次只处理一章（几十页），可缩小结束页。\n\n点「确定」继续；点「取消」返回调整范围。`
    );
    if (!ok) return;
  }
  rangeOverlay.classList.add('hidden');
  pendingPdf = null;
  beginOperation();
  try {
    status.textContent = '正在提取文字…';
    let text = '';
    try {
      if (p.hasTextLayer) {
        const tr = await offlineRequest(`/api/pdf/${p.id}/text?from=${from}&to=${to}`, { signal: abortController.signal });
        const td = await tr.json().catch(() => ({}));
        if (!tr.ok) throw new Error(td.error || '提取文字层失败');
        text = td.text || '';
      } else {
        let failed = 0;
        for (let pn = from; pn <= to; pn++) {
          if (abortController.signal.aborted) throw new DOMException('已取消', 'AbortError');
          status.textContent = `正在 OCR 识别第 ${pn}/${to} 页…`;
          try {
            const or = await offlineRequest(`/api/pdf/${p.id}/ocr?page=${pn}`, { method: 'POST', signal: abortController.signal });
            const od = await or.json().catch(() => ({}));
            if (!or.ok) throw new Error(od.error || 'OCR 失败');
            text += (od.text || '') + '\n';
          } catch (e) {
            if (e.name === 'AbortError') throw e;
            failed++;
          }
        }
        if (failed > 0) status.textContent = `识别完成，其中 ${failed} 页失败已跳过`;
      }
    } finally {
      try { await offlineRequest(`/api/pdf/${p.id}/close`, { method: 'POST' }); } catch { /* ignore */ }
    }
    if (!text.trim()) {
      status.textContent = '未识别到任何文字（可能是空白页或页码范围无内容）';
      return;
    }
    await processText(text, `${p.fileName} · 第 ${from}-${to} 页`, p.defaults);
  } catch (err) {
    status.textContent = err.name === 'AbortError' ? '已取消' : '出错了：' + err.message;
  } finally {
    endOperation();
  }
}

async function handleFile(file) {
  if (!file) return;
  if (/\.(txt|md)$/i.test(file.name)) {
    const text = await file.text().catch(() => '');
    if (!text) {
      status.textContent = '文件为空或无法读取';
      return;
    }
    beginOperation();
    await processText(text, file.name, readDefaults()).finally(endOperation);
  } else if (/\.pdf$/i.test(file.name)) {
    await handlePdfFile(file);
  } else {
    status.textContent = '不支持的文件类型（请上传 .pdf / .txt / .md）';
  }
}

generate.addEventListener('click', run);
cancelBtn.addEventListener('click', () => abortController && abortController.abort());
uploadBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
  handleFile(e.target.files[0]);
  e.target.value = '';
});
rangeConfirm.addEventListener('click', confirmRangeDialog);
rangeCancel.addEventListener('click', cancelRangeDialog);
rangeOverlay.addEventListener('click', (e) => {
  if (e.target === rangeOverlay) cancelRangeDialog();
});
exportTextBtn.addEventListener('click', exportText);
exportTimelineBtn.addEventListener('click', exportTimeline);
geoBtn.addEventListener('click', geocodeTimeline);
clearTimelineBtn.addEventListener('click', clearState);
editSaveBtn.addEventListener('click', saveEdit);
editCancelBtn.addEventListener('click', closeEditor);
editDeleteBtn.addEventListener('click', deleteEdit);
editorOverlay.addEventListener('click', (e) => {
  if (e.target === editorOverlay) closeEditor();
});
// 时间线内「编辑」按钮用事件委托（避免大列表时为每个事件挂监听器）
timeline.addEventListener('click', (e) => {
  const btn = e.target.closest('.edit-btn');
  if (!btn) return;
  const item = btn.closest('.vitem');
  if (!item) return;
  openEditor(Number(item.dataset.idx));
});
archiveSaveBtn.addEventListener('click', archiveCurrent);
archiveName.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') archiveCurrent();
});
presetTangBtn.addEventListener('click', () => loadPreset('tang'));
presetHanBtn.addEventListener('click', () => loadPreset('han'));
presetSongBtn.addEventListener('click', () => loadPreset('song'));
presetMingBtn.addEventListener('click', () => loadPreset('ming'));
presetQingBtn.addEventListener('click', () => loadPreset('qing'));

// ---------- 历史事件地图 ----------

const mapWrap = document.getElementById('map-wrap');
const mapTitle = document.getElementById('map-title');
const mapYearStart = document.getElementById('map-year-start');
const mapYearEnd = document.getElementById('map-year-end');
const mapZoomIn = document.getElementById('map-zoom-in');
const mapZoomOut = document.getElementById('map-zoom-out');
const mapReset = document.getElementById('map-reset');
const mapEl = document.getElementById('map');
const mapDetailOverlay = document.getElementById('map-detail-overlay');
const mapDetailTitle = document.getElementById('map-detail-title');
const mapDetailList = document.getElementById('map-detail-list');
const mapDetailClose = document.getElementById('map-detail-close');
const mapPlay = document.getElementById('map-play');
const mapPlayReset = document.getElementById('map-play-reset');
const mapPlaySlider = document.getElementById('map-play-slider');
const mapPlayYear = document.getElementById('map-play-year');
const mapPlayCaption = document.getElementById('map-play-caption');
const mapEra = document.getElementById('map-era');
const mapEraTag = document.getElementById('map-era-tag');
const mapEraDate = document.getElementById('map-era-date');

let mapChart = null;
let mapGeoPromise = null;
let mapGeoReady = false;
let mapEvents = [];
let mapZoom = 1.1;
let mapCenter = [104.5, 36.5];
let mapPlaying = false;
let mapPlayTimer = null;
let playIndex = null;
let playEvents = [];

// 省级行政区按大区着色（墨色舆图：深墨底 + 细微色相差异，凸显朱砂/金高亮）
const REGION_COLORS = {
  华北: '#4a443c', 东北: '#453f38', 华东: '#414840', 华中: '#48423a',
  华南: '#433e36', 西南: '#40443c', 西北: '#48403a',
};
const PROVINCE_REGION = {
  '北京市': '华北', '天津市': '华北', '河北省': '华北', '山西省': '华北', '内蒙古自治区': '华北',
  '辽宁省': '东北', '吉林省': '东北', '黑龙江省': '东北',
  '上海市': '华东', '江苏省': '华东', '浙江省': '华东', '安徽省': '华东', '福建省': '华东', '江西省': '华东', '山东省': '华东', '台湾省': '华东',
  '河南省': '华中', '湖北省': '华中', '湖南省': '华中',
  '广东省': '华南', '广西壮族自治区': '华南', '海南省': '华南', '香港特别行政区': '华南', '澳门特别行政区': '华南',
  '重庆市': '西南', '四川省': '西南', '贵州省': '西南', '云南省': '西南', '西藏自治区': '西南',
  '陕西省': '西北', '甘肃省': '西北', '青海省': '西北', '宁夏回族自治区': '西北', '新疆维吾尔自治区': '西北',
};
const GEO_REGIONS = Object.entries(PROVINCE_REGION).map(([name, r]) => ({
  name,
  itemStyle: { areaColor: REGION_COLORS[r] },
}));

// 重点城市：[名称, 经度, 纬度]
const MAJOR_CITIES = [
  ['北京', 116.4074, 39.9042], ['天津', 117.2009, 39.0842], ['石家庄', 114.5149, 38.0428],
  ['太原', 112.5489, 37.8706], ['呼和浩特', 111.7492, 40.8426], ['沈阳', 123.4315, 41.8057],
  ['长春', 125.3235, 43.8171], ['哈尔滨', 126.5349, 45.8038], ['上海', 121.4737, 31.2304],
  ['南京', 118.7969, 32.0603], ['杭州', 120.1551, 30.2741], ['合肥', 117.2272, 31.8206],
  ['福州', 119.2965, 26.0745], ['南昌', 115.8579, 28.6820], ['济南', 117.1201, 36.6512],
  ['郑州', 113.6254, 34.7466], ['武汉', 114.3055, 30.5928], ['长沙', 112.9388, 28.2282],
  ['广州', 113.2644, 23.1291], ['南宁', 108.3200, 22.8240], ['海口', 110.1983, 20.0440],
  ['重庆', 106.5516, 29.5630], ['成都', 104.0668, 30.5728], ['贵阳', 106.6302, 26.6470],
  ['昆明', 102.7183, 25.0389], ['拉萨', 91.1721, 29.6520], ['西安', 108.9398, 34.3416],
  ['兰州', 103.8343, 36.0611], ['西宁', 101.7782, 36.6171], ['银川', 106.2309, 38.4872],
  ['乌鲁木齐', 87.6168, 43.8256], ['台北', 121.5654, 25.0330],
  ['洛阳', 112.4540, 34.6197], ['开封', 114.3076, 34.7973],
];
const CITY_SERIES = {
  id: 'cities',
  name: '城市',
  type: 'scatter',
  coordinateSystem: 'geo',
  silent: true,
  data: MAJOR_CITIES.map((c) => ({ name: c[0], value: [c[1], c[2]] })),
  symbolSize: 4,
  itemStyle: { color: '#b7a888', borderColor: 'rgba(255,255,255,0.4)', borderWidth: 1 },
  label: {
    show: true, formatter: (d) => d.name, position: 'right',
    color: '#c9bda0', fontSize: 11,
  },
};

function calendarYearStr(date) {
  let m = date.match(/^公元前(\d+)年/);
  if (m) return -parseInt(m[1], 10);
  m = date.match(/^公元(\d+)年/);
  if (m) return parseInt(m[1], 10);
  m = date.match(/^(\d+)年/);
  if (m) return parseInt(m[1], 10);
  return null;
}

function hideMap() {
  mapWrap.classList.add('hidden');
  mapEvents = [];
}

// ---------- 上传时间线：自动地名定位 ----------

let placesPromise = null;
let placesKeys = null;

function loadPlaces() {
  if (!placesPromise) {
    placesPromise = offlineRequest('/data/places.json')
      .then((r) => r.json())
      .then((dict) => {
        placesKeys = Object.keys(dict).sort((a, b) => b.length - a.length);
        return dict;
      });
  }
  return placesPromise;
}

function matchPlaceInText(text) {
  if (!placesKeys) return null;
  for (const k of placesKeys) {
    if (text.includes(k)) return k;
  }
  return null;
}

async function geocodeTimeline() {
  if (!state.events.length) return;
  status.textContent = '正在识别地名并标注到地图…';
  let dict;
  try {
    dict = await loadPlaces();
  } catch (e) {
    status.textContent = '地名库加载失败';
    return;
  }
  let n = 0;
  for (const e of state.events) {
    if (e.lat != null) continue;
    const place = matchPlaceInText((e.title || '') + ' ' + (e.summary || ''));
    if (!place) continue;
    const c = dict[place];
    e.place = place;
    e.lat = c[0];
    e.lng = c[1];
    e.year = calendarYearStr(e.date);
    n++;
  }
  if (n === 0) {
    status.textContent = '未识别到可定位的地名（事件标题/总结里没有收录的地名）';
    return;
  }
  saveState();
  syncMap();
  status.textContent = `已在图上定位 ${n} 个事件（共 ${state.events.length} 个，未匹配地名的不显示）`;
}

function syncMap() {
  const pts = state.events
    .map((e, idx) => ({ e, idx }))
    .filter((x) => x.e.lat != null && x.e.lng != null);
  if (!pts.length) {
    hideMap();
    return;
  }
  mapEvents = pts.map((x) => ({
    lat: x.e.lat, lng: x.e.lng, year: x.e.year,
    date: x.e.date, title: x.e.title, summary: x.e.summary, place: x.e.place,
    kind: x.e.kind || null, idx: x.idx,
  }));
  const years = mapEvents.map((e) => e.year).filter((y) => y != null);
  const min = Math.min(...years);
  const max = Math.max(...years);
  mapYearStart.value = min;
  mapYearEnd.value = max;
  stopPlayback();
  playIndex = null;
  playEvents = computePlayEvents();
  mapPlaySlider.min = 0;
  mapPlaySlider.max = playEvents.length;
  mapPlaySlider.value = 0;
  mapPlayYear.textContent = '';
  mapTitle.textContent = `历史事件地图 · ${mapEvents.length} 个地点`;
  mapWrap.classList.remove('hidden');
  ensureMap().then(() => {
    if (mapChart) mapChart.resize();
    updateMapSeries();
  });
}

function loadChinaGeo() {
  if (mapGeoPromise) return mapGeoPromise;
  mapGeoPromise = offlineRequest('/data/china.json')
    .then((r) => r.json())
    .then((g) => {
      echarts.registerMap('china', g);
      mapGeoReady = true;
      return g;
    });
  return mapGeoPromise;
}

async function ensureMap() {
  if (typeof echarts === 'undefined') {
    status.textContent = '地图组件未加载，请刷新页面';
    return;
  }
  await loadChinaGeo();
  if (!mapChart) {
    mapChart = echarts.init(mapEl);
    mapChart.setOption({
      tooltip: {
        trigger: 'item',
        confine: true,
        backgroundColor: '#fbf6ea',
        borderColor: '#c9a65a',
        borderWidth: 1,
        textStyle: { color: '#2a231a', fontSize: 13 },
        formatter: mapTooltip,
      },
      geo: geoOption(),
      series: [CITY_SERIES],
    });
    mapChart.on('georoam', () => {
      const g = mapChart.getOption().geo[0];
      mapZoom = g.zoom || 1.1;
      mapCenter = g.center || [104.5, 36.5];
      updateMapSeries();
    });
    mapChart.on('click', (p) => {
      if (p.data && p.data.m === 'cluster') openMapDetail(p.data);
    });
    window.addEventListener('resize', () => mapChart && mapChart.resize());
  }
}

function buildClusters(points, zoom) {
  if (!points.length) return { singles: [], clusters: [] };
  const cell = Math.max(0.25, 8 / Math.pow(2, zoom));
  const grid = new Map();
  for (const p of points) {
    const k = `${Math.floor(p.lng / cell)}|${Math.floor(p.lat / cell)}`;
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(p);
  }
  const singles = [];
  const clusters = [];
  for (const arr of grid.values()) {
    if (arr.length === 1) {
      singles.push({ ...arr[0], m: 'single' });
    } else {
      const lng = arr.reduce((s, p) => s + p.lng, 0) / arr.length;
      const lat = arr.reduce((s, p) => s + p.lat, 0) / arr.length;
      clusters.push({ m: 'cluster', lng, lat, count: arr.length, items: arr });
    }
  }
  return { singles, clusters };
}

function mapTooltip(p) {
  const d = p.data || {};
  if (d.m === 'cluster') {
    const lines = d.items.slice(0, 8).map((it) => `${esc(it.date)} ${esc(it.title)}`);
    const more = d.items.length > 8 ? `<br>…共 ${d.items.length} 个` : '';
    return `<b>${d.count} 个事件</b>（点击查看全部）<br>${lines.join('<br>')}${more}`;
  }
  const place = d.place ? `<br>📍 ${esc(d.place)}` : '';
  return `<b>${esc(d.date)}</b> ${esc(d.title)}${place}<br>${esc(d.summary || '')}`;
}

function geoOption() {
  return {
    map: 'china',
    roam: true,
    zoom: mapZoom,
    center: mapCenter,
    scaleLimit: { min: 0.8, max: 12 },
    label: { show: false },
    itemStyle: { areaColor: '#413d36', borderColor: '#8a7a58', borderWidth: 0.6 },
    emphasis: { itemStyle: { areaColor: '#4f4a41' }, label: { show: false } },
    regions: GEO_REGIONS,
  };
}

function applyGeo() {
  if (mapChart) mapChart.setOption({ geo: geoOption() });
}

function updateMapSeries() {
  if (!mapChart || !mapGeoReady) return;
  const s = parseInt(mapYearStart.value, 10);
  const en = parseInt(mapYearEnd.value, 10);
  const filtered = mapEvents.filter((e) => {
    if (e.year == null) return false;
    if (!Number.isNaN(s) && e.year < s) return false;
    if (!Number.isNaN(en) && e.year > en) return false;
    return true;
  });
  const revealed = playIndex == null ? filtered : playEvents.slice(0, playIndex);
  const current = playIndex != null && playIndex > 0 ? playEvents[playIndex - 1] : null;
  const { singles, clusters } = buildClusters(revealed, mapZoom);
  const iconEmoji = { war: '⚔️', founding: '👑' };
  const dots = [];
  const icons = [];
  for (const x of singles) {
    if (x.kind && iconEmoji[x.kind]) icons.push({ ...x, icon: iconEmoji[x.kind] });
    else dots.push(x);
  }
  const series = [];
  if (playIndex != null && revealed.length >= 2) {
    series.push({
      id: 'trail',
      name: '轨迹',
      type: 'lines',
      coordinateSystem: 'geo',
      polyline: true,
      silent: true,
      data: [{ coords: revealed.map((e) => [e.lng, e.lat]) }],
      lineStyle: { color: '#d9a94a', width: 1.8, opacity: 0.7, curveness: 0 },
      effect: { show: false },
    });
  }
  series.push(
    {
      id: 'dots',
      name: '事件',
      type: 'scatter',
      coordinateSystem: 'geo',
      data: dots.map((x) => ({ ...x, value: [x.lng, x.lat] })),
      symbolSize: 11,
      itemStyle: { color: '#d14a2f', borderColor: 'rgba(255,255,255,0.85)', borderWidth: 1.5 },
      emphasis: { scale: 1.6 },
    },
    {
      id: 'icons',
      name: '特色事件',
      type: 'scatter',
      coordinateSystem: 'geo',
      data: icons.map((x) => ({ ...x, value: [x.lng, x.lat] })),
      symbolSize: 16,
      itemStyle: { color: 'rgba(0,0,0,0)', borderWidth: 0 },
      label: { show: true, formatter: (d) => d.data.icon, position: 'inside', fontSize: 16 },
      emphasis: { scale: 1.3 },
    },
    {
      id: 'clusters',
      name: '聚合',
      type: 'scatter',
      coordinateSystem: 'geo',
      data: clusters.map((c) => ({ ...c, value: [c.lng, c.lat] })),
      symbolSize: (d) => Math.min(44, 18 + d.count * 2.2),
      itemStyle: { color: '#f6efdd', borderColor: '#c9a65a', borderWidth: 2.5 },
      label: { show: true, formatter: (d) => d.data.count, color: '#1f1a12', fontSize: 14, fontWeight: 'bold' },
      emphasis: { scale: 1.15 },
    }
  );
  series.push({
    id: 'current',
    name: '当前',
    type: 'effectScatter',
    coordinateSystem: 'geo',
    data: current ? [{ ...current, value: [current.lng, current.lat] }] : [],
    symbolSize: 18,
    showEffectOn: 'render',
    rippleEffect: { brushType: 'stroke', scale: 3.2, period: 3 },
    itemStyle: { color: '#f0a020', shadowBlur: 18, shadowColor: 'rgba(240,160,32,0.9)' },
    label: { show: false },
    zlevel: 2,
  });
  mapChart.setOption({ series });
}

function mapZoomBy(factor) {
  if (!mapChart) return;
  const cur = mapChart.getOption().geo[0].zoom || mapZoom;
  mapZoom = Math.min(12, Math.max(0.8, cur * factor));
  applyGeo();
  updateMapSeries();
}

function resetMapView() {
  if (!mapChart) return;
  mapZoom = 1.1;
  mapCenter = [104.5, 36.5];
  const years = mapEvents.map((e) => e.year).filter((y) => y != null);
  mapYearStart.value = Math.min(...years);
  mapYearEnd.value = Math.max(...years);
  applyGeo();
  updateMapSeries();
}

function openMapDetail(cluster) {
  const items = (cluster.items || []).slice().sort((a, b) => (a.year || 0) - (b.year || 0));
  const place = items[0] && items[0].place ? ` · ${items[0].place}` : '';
  mapDetailTitle.textContent = `${items.length} 个事件${place}`;
  mapDetailList.innerHTML = '';
  for (const it of items) {
    const row = el('div', 'md-item');
    const d = el('div', 'md-date');
    d.textContent = it.date;
    const t = el('div', 'md-title');
    t.textContent = it.title;
    const s = el('div', 'md-summary');
    s.textContent = it.summary || '';
    row.append(d, t, s);
    mapDetailList.appendChild(row);
  }
  mapDetailOverlay.classList.remove('hidden');
}

function closeMapDetail() {
  mapDetailOverlay.classList.add('hidden');
}

// ---------- 历史回放 ----------

function playWindow() {
  const ys = mapEvents.map((e) => e.year).filter((y) => y != null);
  let s = parseInt(mapYearStart.value, 10);
  let en = parseInt(mapYearEnd.value, 10);
  if (Number.isNaN(s)) s = Math.min(...ys);
  if (Number.isNaN(en)) en = Math.max(...ys);
  return { start: s, end: en };
}

function computePlayEvents() {
  const { start, end } = playWindow();
  return mapEvents
    .filter((e) => e.year != null && e.year >= start && e.year <= end)
    .sort((a, b) => (a.year - b.year) || (a.idx - b.idx));
}

function stopPlayback() {
  mapPlaying = false;
  if (mapPlayTimer) {
    clearInterval(mapPlayTimer);
    mapPlayTimer = null;
  }
  mapPlay.textContent = '▶ 播放';
}

function startPlayback() {
  playEvents = computePlayEvents();
  if (!playEvents.length) return;
  if (playIndex == null || playIndex >= playEvents.length) playIndex = 0;
  mapPlaying = true;
  mapPlay.textContent = '⏸ 暂停';
  mapPlayTimer = setInterval(playTick, 1000);
}

function playTick() {
  if (playIndex >= playEvents.length) {
    stopPlayback();
    return;
  }
  playIndex++;
  const cur = playEvents[playIndex - 1];
  mapPlaySlider.value = playIndex;
  mapPlayYear.textContent = `${playIndex}/${playEvents.length} · ${cur.date} · ${cur.title}`;
  setPlayCaption(cur);
  updateMapSeries();
  syncTimelineToEvent(cur.idx);
  if (playIndex >= playEvents.length) stopPlayback();
}

function resetPlayback() {
  stopPlayback();
  playIndex = null;
  mapPlaySlider.value = 0;
  mapPlayYear.textContent = '';
  clearPlayCaption();
  clearTimelineHighlight();
  updateMapSeries();
}

function onYearFilterInput() {
  stopPlayback();
  playIndex = null;
  playEvents = computePlayEvents();
  mapPlaySlider.max = playEvents.length;
  mapPlaySlider.value = 0;
  mapPlayYear.textContent = '';
  clearPlayCaption();
  clearTimelineHighlight();
  updateMapSeries();
}

function clearTimelineHighlight() {
  const prev = timeline.querySelector('.playing');
  if (prev) prev.classList.remove('playing');
}

function setPlayCaption(cur) {
  if (!cur) {
    clearPlayCaption();
    return;
  }
  mapPlayCaption.classList.remove('hidden');
  mapPlayCaption.innerHTML = '';
  const d = el('div', 'cap-date');
  d.textContent = cur.date;
  const t = el('div', 'cap-title');
  t.textContent = cur.title;
  const s = el('div', 'cap-sum');
  s.textContent = cur.summary || '';
  mapPlayCaption.append(d, t, s);
  mapPlayCaption.classList.remove('pop');
  void mapPlayCaption.offsetWidth;
  mapPlayCaption.classList.add('pop');
  // 地图角落大号年份角标
  mapEraDate.textContent = cur.date;
  mapEra.classList.remove('hidden');
}

function clearPlayCaption() {
  mapPlayCaption.classList.add('hidden');
  mapPlayCaption.innerHTML = '';
  mapEra.classList.add('hidden');
}

function syncTimelineToEvent(idx) {
  if (idx == null) return;
  clearTimelineHighlight();
  const node = timeline.querySelector(`[data-idx="${idx}"]`);
  if (node) node.classList.add('playing');
}

mapZoomIn.addEventListener('click', () => mapZoomBy(1.6));
mapZoomOut.addEventListener('click', () => mapZoomBy(1 / 1.6));
mapReset.addEventListener('click', resetMapView);
[mapYearStart, mapYearEnd].forEach((inp) => inp.addEventListener('input', onYearFilterInput));
mapPlay.addEventListener('click', () => {
  if (mapPlaying) stopPlayback();
  else startPlayback();
});
mapPlayReset.addEventListener('click', resetPlayback);
mapPlaySlider.addEventListener('input', () => {
  playIndex = parseInt(mapPlaySlider.value, 10) || 0;
  const cur = playIndex > 0 ? playEvents[playIndex - 1] : null;
  mapPlayYear.textContent = cur ? `${playIndex}/${playEvents.length} · ${cur.date} · ${cur.title}` : '';
  if (cur) setPlayCaption(cur);
  else clearPlayCaption();
  updateMapSeries();
  if (cur) syncTimelineToEvent(cur.idx);
});
mapDetailClose.addEventListener('click', closeMapDetail);
mapDetailOverlay.addEventListener('click', (e) => {
  if (e.target === mapDetailOverlay) closeMapDetail();
});

// ---------- 模式切换（历史 / 个人大事记 / 关系时间线） ----------

const PLACEHOLDER_HISTORY = '在此粘贴章节内容，例如：\n公元前221年，秦王嬴政灭六国，建立中国历史上第一个统一的中央集权国家。\n前210年，秦始皇东巡途中病逝于沙丘。\n前209年，陈胜、吴广在大泽乡起义。\n前207年，刘邦率军攻入咸阳，秦朝灭亡。';
const PLACEHOLDER_PERSONAL = '在此粘贴你的简历、日记、朋友圈或聊天记录，例如：\n2001年，出生于四川成都。\n2010年9月，上小学。\n2019年6月，参加高考。\n2023年7月，大学毕业，入职一家公司。\n2025年10月1日，第一次出国旅行。';
const PLACEHOLDER_RELATIONSHIP = '在此粘贴聊天记录（微信导出文本或「日期+昵称+内容」都行），例如：\n2023-05-01 12:30:00 阿明\n你好，认识一下～\n2023-05-01 12:31:00 小美\n你好呀😊\n2023-08-14 22:10:00 阿明\n你到底想怎样，别烦我\n2023-08-14 22:12:00 小美\n对不起……\n2024-02-14 09:00:00 阿明\n情人节快乐，宝贝❤';

function modeLabel(m) {
  return m === 'personal' ? '个人大事记' : m === 'relationship' ? '关系时间线' : '历史时间线';
}

function applyModeUI() {
  const isPersonal = appMode === 'personal';
  const isRel = appMode === 'relationship';
  document.body.classList.toggle('mode-personal', isPersonal);
  document.body.classList.toggle('mode-relationship', isRel);
  if (isRel) {
    headerSeal.textContent = '缘';
    headerTitle.textContent = '关系时间线';
    headerSub.textContent = '粘贴聊天记录 · 还原相识、争吵与甜蜜 · 情绪强度可见';
    chapter.placeholder = PLACEHOLDER_RELATIONSHIP;
  } else if (isPersonal) {
    headerSeal.textContent = '记';
    headerTitle.textContent = '个人大事记';
    headerSub.textContent = '粘贴简历 / 日记 / 聊天记录 · 自动整理成人生时间轴';
    chapter.placeholder = PLACEHOLDER_PERSONAL;
  } else {
    headerSeal.textContent = '史';
    headerTitle.textContent = '历史事件时间线';
    headerSub.textContent = '粘贴历史书章节 · 自动提取日期 · AI 总结事件 · 地图回放历史';
    chapter.placeholder = PLACEHOLDER_HISTORY;
  }
  presetSection.hidden = isPersonal || isRel;
  pageRange.hidden = isRel;   // 关系时间线不需要"默认年/默认月"
  appendOpt.hidden = isRel;   // 关系时间线始终重建，不支持追加
  mapEraTag.textContent = isRel ? '缘' : isPersonal ? '我' : '汉';
  modeHistoryBtn.classList.toggle('active', !isPersonal && !isRel);
  modePersonalBtn.classList.toggle('active', isPersonal);
  modeRelationshipBtn.classList.toggle('active', isRel);
  renderCatLegend();
}

function setMode(mode) {
  if (mode === appMode) return;
  saveState(); // 先把当前模式的时间线存到它自己的 key 下
  appMode = mode;
  try { exhibitionStore.setItem(MODE_KEY, appMode); } catch (e) { /* ignore */ }
  state.events = [];
  lastText = '';
  hideMap();
  applyModeUI();
  if (loadState()) {
    resetView();
    render();
    wrap.classList.remove('hidden');
    refreshExportButtons();
    syncMap();
    status.textContent = `已切换到「${modeLabel(appMode)}」，恢复 ${state.events.length} 个事件`;
  } else {
    wrap.classList.add('hidden');
    render();
    refreshExportButtons();
    status.textContent = `已切换到「${modeLabel(appMode)}」`;
  }
  renderArchiveList();
}

modeHistoryBtn.addEventListener('click', () => setMode('history'));
modePersonalBtn.addEventListener('click', () => setMode('personal'));
modeRelationshipBtn.addEventListener('click', () => setMode('relationship'));

// 启动时：恢复模式、渲染归档列表，并恢复上次保存的时间线
try {
  const savedMode = exhibitionStore.getItem(MODE_KEY);
  if (savedMode === 'personal' || savedMode === 'relationship' || savedMode === 'history') appMode = savedMode;
} catch (e) { /* ignore */ }
applyModeUI();
renderArchiveList();
if (loadState()) {
  resetView();
  render();
  wrap.classList.remove('hidden');
  refreshExportButtons();
  syncMap();
  status.textContent = `已恢复上次的时间线，共 ${state.events.length} 个事件`;
}

// 开屏动画：点击「进入」后淡出
const splash = document.getElementById('splash');
const splashEnter = document.getElementById('splash-enter');
if (splash && splashEnter) {
  splashEnter.addEventListener('click', () => {
    splash.classList.add('splash-hide');
    setTimeout(() => splash.remove(), 600);
  });
}

// ---------- 事件因果图 ----------

let graphChart = null;
let graphReqId = 0;
let graphNodeMap = new Map();
let graphRelations = [];

async function openGraph() {
  if (!state.events.length) return;
  graphOverlay.classList.remove('hidden');
  hideGraphDetail();
  graphStatus.textContent = '正在分析因果关系…';
  const reqId = ++graphReqId;
  const send = state.events.slice(0, 150).map((e) => ({ date: e.date, title: e.title, summary: e.summary }));
  try {
    const resp = await offlineRequest('/api/causality', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ events: send }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || '分析失败');
    if (reqId !== graphReqId) return;
    const relations = Array.isArray(data.relations) ? data.relations : [];
    renderGraph(send, relations);
    graphStatus.textContent = relations.length ? `共 ${relations.length} 条因果链` : '未发现明显因果关系';
  } catch (err) {
    if (reqId !== graphReqId) return;
    graphStatus.textContent = '出错了：' + err.message;
    renderGraph([], []);
  }
}

function renderGraph(events, relations) {
  if (!graphChart) {
    graphChart = echarts.init(graphEl);
    graphChart.on('click', (p) => {
      if (p.dataType === 'node') {
        showGraphDetail(p.data);
        graphChart.dispatchAction({ type: 'focusNodeAdjacency', seriesIndex: 0, dataIndex: p.dataIndex });
      } else {
        graphChart.dispatchAction({ type: 'unfocusNodeAdjacency', seriesIndex: 0 });
        hideGraphDetail();
      }
    });
    window.addEventListener('resize', () => graphChart && graphChart.resize());
  }

  const involved = new Set();
  for (const r of relations) { involved.add(r.from); involved.add(r.to); }
  graphRelations = relations;

  graphNodeMap = new Map();
  const catList = activeCats();
  const catKeys = Object.keys(catList);
  const nodes = [];
  for (const idx of involved) {
    const e = events[idx];
    if (!e) continue;
    const catKey = classifyEvent({ title: e.title, summary: e.summary, kind: null });
    const ci = catKeys.indexOf(catKey);
    const node = {
      id: String(idx),
      name: e.title,
      date: e.date,
      summary: e.summary,
      category: ci >= 0 ? ci : 0,
      symbolSize: 22,
    };
    nodes.push(node);
    graphNodeMap.set(String(idx), node);
  }

  const links = relations
    .filter((r) => graphNodeMap.has(String(r.from)) && graphNodeMap.has(String(r.to)))
    .map((r) => ({ source: String(r.from), target: String(r.to), reason: r.reason }));

  const categories = catKeys.map((k) => ({ name: catList[k].label, itemStyle: { color: catList[k].color } }));

  graphChart.setOption({
    tooltip: {
      trigger: 'item',
      confine: true,
      backgroundColor: '#fbf6ea',
      borderColor: '#c9a65a',
      textStyle: { color: '#2a231a', fontSize: 12 },
      formatter: (p) => {
        if (p.dataType === 'edge') return '因果：' + esc(p.data.reason || '');
        return `<b>${esc(p.data.date)}</b> ${esc(p.data.name)}<br>${esc(p.data.summary || '')}`;
      },
    },
    series: [{
      type: 'graph',
      layout: 'force',
      roam: true,
      draggable: true,
      data: nodes,
      links,
      categories,
      edgeSymbol: ['none', 'arrow'],
      edgeSymbolSize: 8,
      lineStyle: { color: '#c9a65a', width: 1.2, curveness: 0.12, opacity: 0.75 },
      label: { show: true, position: 'right', formatter: (p) => p.data.name, fontSize: 12, color: '#2a231a' },
      emphasis: {
        focus: 'adjacency',
        lineStyle: { width: 2.5, color: '#b23a2e' },
        itemStyle: { borderColor: '#b23a2e', borderWidth: 2 },
      },
      itemStyle: { borderColor: '#fff', borderWidth: 1.5 },
      force: { repulsion: 260, edgeLength: [70, 170], gravity: 0.08 },
    }],
  }, true);
  if (graphChart) graphChart.resize();
}

function showGraphDetail(node) {
  const out = graphRelations.filter((r) => String(r.from) === node.id);
  const inn = graphRelations.filter((r) => String(r.to) === node.id);

  graphDetail.innerHTML = '';
  const d = el('div', 'g-date'); d.textContent = node.date;
  const t = el('div', 'g-title'); t.textContent = node.name;
  const s = el('div', 'g-sum'); s.textContent = node.summary || '';
  graphDetail.append(d, t, s);

  appendRelSection('▶ 导致了', out, 'to');
  appendRelSection('◀ 起因于', inn, 'from');

  graphDetail.classList.remove('hidden');
}

function appendRelSection(secTitle, rels, dir) {
  const sec = el('div', 'g-sec');
  sec.textContent = secTitle;
  graphDetail.append(sec);
  if (!rels.length) {
    const empty = el('div', 'g-empty');
    empty.textContent = '（无）';
    graphDetail.append(empty);
    return;
  }
  for (const r of rels) {
    const targetId = dir === 'to' ? r.to : r.from;
    const node = graphNodeMap.get(String(targetId));
    const it = el('div', 'g-item');
    const nm = el('div');
    nm.textContent = (dir === 'to' ? '→ ' : '← ') + (node ? node.name : '?');
    const rs = el('div', 'g-reason');
    rs.textContent = r.reason || '';
    it.append(nm, rs);
    graphDetail.append(it);
  }
}

function hideGraphDetail() {
  graphDetail.classList.add('hidden');
  graphDetail.innerHTML = '';
}

function closeGraph() {
  graphOverlay.classList.add('hidden');
  graphReqId++;
}

graphBtn.addEventListener('click', openGraph);
graphClose.addEventListener('click', closeGraph);
graphOverlay.addEventListener('click', (e) => {
  if (e.target === graphOverlay) closeGraph();
});

// ---------- 平行时间线（彩蛋模式） ----------

function openParallelMode() {
  if (!state.events.length) {
    status.textContent = '请先生成一条时间线，再输入彩蛋口令';
    return;
  }
  parallelEvent.innerHTML = '';
  state.events.forEach((e, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `${e.date} · ${e.title}`;
    parallelEvent.appendChild(opt);
  });
  parallelChange.value = '';
  parallelResult.innerHTML = '';
  parallelStatus.textContent = '';
  parallelOverlay.classList.remove('hidden');
  chapter.value = '';
}

function closeParallel() {
  parallelOverlay.classList.add('hidden');
}

async function generateParallel() {
  const idx = Number(parallelEvent.value);
  const changeDesc = parallelChange.value.trim();
  if (!changeDesc) {
    parallelStatus.textContent = '请描述事件如何改变';
    return;
  }
  parallelStatus.textContent = '正在推演平行时间线…';
  parallelGenerate.disabled = true;
  try {
    const send = state.events.slice(0, 150).map((e) => ({ date: e.date, title: e.title, summary: e.summary }));
    const resp = await offlineRequest('/api/parallel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ events: send, changeIdx: idx, changeDesc }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || '生成失败');
    renderParallelResult(data.results || [], data.mode, data.story || '');
    parallelStatus.textContent = data.mode === 'ai'
      ? '平行时间线已生成（像写小说一样推演）'
      : '演示模式（未配置 API Key，仅标注改写点）';
  } catch (err) {
    parallelStatus.textContent = '出错了：' + err.message;
  } finally {
    parallelGenerate.disabled = false;
  }
}

function renderParallelResult(results, mode, story) {
  parallelResult.innerHTML = '';
  if (story) {
    const block = el('div', 'parallel-story');
    const h = el('div', 'parallel-story-title');
    h.textContent = '平行历史故事';
    const p = el('div', 'parallel-story-body');
    p.textContent = story;
    block.append(h, p);
    parallelResult.appendChild(block);
  }
  if (!results.length) {
    if (!story) parallelResult.textContent = '（无结果）';
    return;
  }
  const list = el('div', 'vlist');
  results.forEach((r) => {
    const item = el('div', 'vitem');
    const cat = classifyEvent({ title: r.title, summary: r.summary, kind: null });
    const meta = activeCats()[cat] || { color: '#b23a2e' };
    item.style.setProperty('--cat-color', meta.color);
    if (r.changed) item.classList.add('changed');
    if (r.future) item.classList.add('future');
    const d = el('span', 'vdate');
    d.textContent = r.date;
    const t = el('div', 'vtitle');
    t.textContent = r.title;
    const s = el('div', 'vsum');
    s.textContent = r.summary;
    item.append(d, t, s);
    list.appendChild(item);
  });
  parallelResult.appendChild(list);
}

parallelGenerate.addEventListener('click', generateParallel);
parallelClose.addEventListener('click', closeParallel);
parallelOverlay.addEventListener('click', (e) => {
  if (e.target === parallelOverlay) closeParallel();
});
