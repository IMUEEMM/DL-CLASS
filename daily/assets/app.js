/* ==========================================================================
   日课 · 身体记录
   纯本地：本次记录保存在内存中，不上传、不联网、无账号。
   ========================================================================== */
(function () {
  'use strict';

  /* ---------------- 基础工具 ---------------- */
  var KEY = 'daily-log-v1';
  var WEEK_CN = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'];
  var WEEK_1 = ['日', '一', '二', '三', '四', '五', '六'];
  var EX_TYPES = ['跑步', '力量', '快走', '骑车', '游泳', '拉伸'];

  /* 食物库：k = 每单位热量，u = 单位 */
  var FOODS = [
    { n: '米饭', k: 116, u: '100g' }, { n: '馒头', k: 223, u: '100g' },
    { n: '面条（煮）', k: 110, u: '100g' }, { n: '全麦面包', k: 246, u: '100g' },
    { n: '燕麦片', k: 367, u: '100g' }, { n: '包子', k: 230, u: '100g' },
    { n: '饺子', k: 240, u: '100g' }, { n: '白粥', k: 46, u: '100g' },
    { n: '蛋炒饭', k: 190, u: '100g' }, { n: '鸡蛋', k: 78, u: '1 个' },
    { n: '牛奶', k: 54, u: '100ml' }, { n: '豆浆', k: 31, u: '100ml' },
    { n: '酸奶', k: 72, u: '100g' }, { n: '鸡胸肉', k: 133, u: '100g' },
    { n: '鸡腿', k: 181, u: '100g' }, { n: '牛肉', k: 125, u: '100g' },
    { n: '猪里脊', k: 143, u: '100g' }, { n: '五花肉', k: 518, u: '100g' },
    { n: '三文鱼', k: 139, u: '100g' }, { n: '虾', k: 93, u: '100g' },
    { n: '豆腐', k: 82, u: '100g' }, { n: '西兰花', k: 34, u: '100g' },
    { n: '土豆', k: 77, u: '100g' }, { n: '红薯', k: 86, u: '100g' },
    { n: '玉米', k: 112, u: '100g' }, { n: '苹果', k: 53, u: '100g' },
    { n: '香蕉', k: 93, u: '100g' }, { n: '橙子', k: 48, u: '100g' },
    { n: '蓝莓', k: 57, u: '100g' }, { n: '坚果', k: 600, u: '100g' },
    { n: '薯片', k: 536, u: '100g' }, { n: '巧克力', k: 546, u: '100g' },
    { n: '可乐', k: 43, u: '100ml' }, { n: '拿铁', k: 55, u: '100ml' },
    { n: '奶茶', k: 65, u: '100ml' }, { n: '啤酒', k: 43, u: '100ml' },
    { n: '汉堡', k: 250, u: '1 个' }, { n: '炸鸡', k: 300, u: '1 份' },
    { n: '披萨', k: 266, u: '100g' }, { n: '麻辣烫', k: 600, u: '1 份' },
    { n: '沙拉', k: 120, u: '1 份' }
  ];

  var ACTIVITY = [
    { v: 1.2, n: '久坐', d: '几乎不动' },
    { v: 1.375, n: '轻度', d: '每周 1–3 次' },
    { v: 1.55, n: '中度', d: '每周 3–5 次' },
    { v: 1.725, n: '高强度', d: '每周 6–7 次' },
    { v: 1.9, n: '极高', d: '体力工作' }
  ];

  var GOAL_MODES = [
    { k: 'cut', n: '减脂', f: -0.15 },
    { k: 'keep', n: '维持', f: 0 },
    { k: 'bulk', n: '增肌', f: 0.1 }
  ];

  var METRIC = {
    weight: { n: '体重', unit: 'kg', dec: 1, minSpan: 0.8, hasTarget: true },
    bodyFat: { n: '体脂率', unit: '%', dec: 1, minSpan: 0.8, hasTarget: false },
    waist: { n: '腰围', unit: 'cm', dec: 1, minSpan: 1.6, hasTarget: false }
  };

  function $(s, r) { return (r || document).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function dkey(d) { d = d || new Date(); return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()); }
  function parseKey(k) { var p = k.split('-'); return new Date(+p[0], +p[1] - 1, +p[2]); }
  function shift(k, n) { var d = parseKey(k); d.setDate(d.getDate() + n); return dkey(d); }
  function todayKey() { return dkey(new Date()); }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c];
    });
  }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function round1(v) { return Math.round(v * 10) / 10; }
  function nz(v) { return typeof v === 'number' && isFinite(v); }

  var toastTimer = null;
  function toast(msg) {
    var t = $('#toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.hidden = true; }, 1800);
  }

  function copyText(str) {
    function done() { toast('已复制到剪贴板'); }
    function fallback() {
      var ta = document.createElement('textarea');
      ta.value = str;
      ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0';
      document.body.appendChild(ta);
      ta.select();
      ta.setSelectionRange(0, str.length);
      var ok = false;
      try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      toast(ok ? '已复制到剪贴板' : '复制失败，请手动选择');
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(str).then(done, fallback);
    } else fallback();
  }

  /* ---------------- 演示数据 ---------------- */
  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  function seed() {
    var rnd = mulberry32(20261209);
    var days = {};
    var base = 72.8;
    for (var i = 29; i >= 1; i--) {
      var k = shift(todayKey(), -i);
      var t = 29 - i;
      var w = round1(base - t * 0.055 + (rnd() - 0.5) * 0.55);
      var ex = rnd() > 0.5
        ? [{ t: EX_TYPES[Math.floor(rnd() * 4)], m: [20, 30, 40, 45][Math.floor(rnd() * 4)] }]
        : [];
      var meals = [];
      var nMeals = 2 + Math.floor(rnd() * 2);
      for (var mi = 0; mi < nMeals; mi++) {
        var f = FOODS[Math.floor(rnd() * FOODS.length)];
        meals.push({
          id: 's' + i + '_' + mi, t: f.n,
          kcal: Math.round(f.k * (0.8 + rnd() * 0.6)),
          tm: ['08:10', '12:30', '18:40', '21:00'][mi], photo: ''
        });
      }
      var dayTarget = 1750 + rnd() * 700;
      var daySum = meals.reduce(function (a, m) { return a + m.kcal; }, 0) || 1;
      meals.forEach(function (m) { m.kcal = Math.round(m.kcal * dayTarget / daySum / 5) * 5; });
      days[k] = {
        weight: w,
        water: Math.round((1700 + rnd() * 1400) / 100) * 100,
        sleep: round1(6.1 + rnd() * 1.9),
        steps: Math.round((3200 + rnd() * 6000) / 100) * 100,
        bodyFat: round1(19.4 - t * 0.05 + (rnd() - 0.5) * 0.5),
        waist: round1(85.6 - t * 0.045 + (rnd() - 0.5) * 0.7),
        meals: meals,
        exercise: ex,
        habits: { h1: rnd() > 0.18, h2: rnd() > 0.52, h3: rnd() > 0.6, h4: rnd() > 0.42 },
        note: ''
      };
    }
    days[todayKey()] = {
      weight: null, water: 800, sleep: 7.1, steps: 4260,
      bodyFat: null, waist: null,
      meals: [
        { id: 'td1', t: '米饭', kcal: 232, tm: '12:20', photo: '' },
        { id: 'td2', t: '鸡胸肉', kcal: 160, tm: '18:30', photo: '' }
      ],
      exercise: [], habits: { h1: true, h2: false, h3: false, h4: false }, note: ''
    };
    return {
      demo: true,
      profile: {
        sex: 'm', height: 175, target: 68, waterGoal: 2400,
        age: 28, activity: 1.375, kcalGoal: 2100, goalMode: 'cut'
      },
      habits: [
        { id: 'h1', name: '早起一杯水' },
        { id: 'h2', name: '运动 30 分钟' },
        { id: 'h3', name: '睡前不刷手机' },
        { id: 'h4', name: '拉伸 10 分钟' }
      ],
      days: days
    };
  }

  /* ---------------- 状态 ---------------- */
  var S = null;

  function blankDay() {
    return {
      weight: null, water: 0, sleep: null, steps: null,
      bodyFat: null, waist: null, meals: [], exercise: [], habits: {}, note: ''
    };
  }

  function load(){return seed()}
  function save(){}
  function dayOf(k) { return S.days[k] || blankDay(); }
  function ensureDay(k) {
    if (!S.days[k]) S.days[k] = blankDay();
    var d = S.days[k];
    if (!Array.isArray(d.exercise)) d.exercise = [];
    if (!Array.isArray(d.meals)) d.meals = [];
    if (!d.habits || typeof d.habits !== 'object') d.habits = {};
    return d;
  }

  function prevWeight(beforeKey) {
    var k = shift(beforeKey, -1);
    for (var i = 0; i < 120; i++) {
      var d = S.days[k];
      if (d && nz(d.weight)) return d.weight;
      k = shift(k, -1);
    }
    return null;
  }

  function avg(field, n) {
    var sum = 0, c = 0;
    for (var i = 0; i < n; i++) {
      var d = S.days[shift(todayKey(), -i)];
      if (d && nz(d[field])) { sum += d[field]; c++; }
    }
    return c ? sum / c : null;
  }

  function sumMinutes(n) {
    var total = 0;
    for (var i = 0; i < n; i++) {
      var d = S.days[shift(todayKey(), -i)];
      if (d && Array.isArray(d.exercise)) {
        d.exercise.forEach(function (x) { total += (+x.m || 0); });
      }
    }
    return total;
  }

  function streakOf(h) {
    var k = todayKey();
    var d = S.days[k];
    if (!(d && d.habits && d.habits[h.id])) k = shift(k, -1);
    var n = 0;
    for (var i = 0; i < 400; i++) {
      var dd = S.days[k];
      if (dd && dd.habits && dd.habits[h.id]) { n++; k = shift(k, -1); } else break;
    }
    return n;
  }

  function bmiOf() {
    var w = latestWeight() || avg('weight', 7);
    var h = S.profile.height;
    if (!w || !h) return null;
    var v = w / Math.pow(h / 100, 2);
    var tag = v < 18.5 ? '偏轻' : v < 24 ? '正常' : v < 28 ? '偏重' : '肥胖';
    return { v: v, tag: tag };
  }

  function latestOf(field) {
    var k = todayKey();
    for (var i = 0; i < 120; i++) {
      var d = S.days[k];
      if (d && nz(d[field])) return d[field];
      k = shift(k, -1);
    }
    return null;
  }
  function latestWeight() { return latestOf('weight'); }

  function kcalOf(d) {
    var sum = 0;
    (d.meals || []).forEach(function (m) { sum += (+m.kcal || 0); });
    return Math.round(sum);
  }

  function kcalGoal() { return S.profile.kcalGoal || 2000; }

  /* 标准代谢公式：Mifflin-St Jeor / Harris-Benedict(rev) / Katch-McArdle */
  function bmrWith(mode, w, bf) {
    var p = S.profile, ht = p.height, a = p.age || 28, male = p.sex !== 'f';
    if (!w || !ht) return null;
    if (mode === 'katch') {
      if (!nz(bf) || bf <= 0 || bf >= 70) return null;
      return 370 + 21.6 * w * (1 - bf / 100);
    }
    if (mode === 'harris') {
      return male
        ? 88.362 + 13.397 * w + 4.799 * ht - 5.677 * a
        : 447.593 + 9.247 * w + 3.098 * ht - 4.33 * a;
    }
    return male
      ? 10 * w + 6.25 * ht - 5 * a + 5
      : 10 * w + 6.25 * ht - 5 * a - 161;
  }

  function bmrOf() {
    var w = latestWeight();
    var b = bmrWith(S.profile.bmrMode || 'mifflin', w, latestOf('bodyFat'));
    if (b == null) b = bmrWith('mifflin', w, null);
    return b == null ? null : Math.round(b);
  }

  function tdeeOf() {
    var b = bmrOf();
    return b ? Math.round(b * (S.profile.activity || 1.375)) : null;
  }

  function suggestedKcal() {
    var t = tdeeOf();
    if (!t) return null;
    var mode = S.profile.goalMode || 'cut';
    var f = 0;
    GOAL_MODES.forEach(function (g) { if (g.k === mode) f = g.f; });
    return Math.round(t * (1 + f) / 10) * 10;
  }

  function mealTag(tm) {
    var hh = parseInt(String(tm || '').slice(0, 2), 10);
    if (!isFinite(hh)) return '记录';
    if (hh < 10) return '早餐';
    if (hh < 15) return '午餐';
    if (hh < 20) return '晚餐';
    return '加餐';
  }

  /* ---------------- 图表 ---------------- */
  function emptyBox(line1, line2) {
    return '<div class="empty">' + line1 + (line2 ? '<br><span>' + line2 + '</span>' : '') + '</div>';
  }

  function chartMetric(field, range) {
    var cfg = METRIC[field];
    var keys = [], i;
    for (i = range - 1; i >= 0; i--) keys.push(shift(todayKey(), -i));

    var pts = [];
    for (i = 0; i < keys.length; i++) {
      var d = S.days[keys[i]];
      if (d && nz(d[field]) && d[field] > 0) pts.push({ i: i, v: d[field] });
    }
    if (pts.length < 2) {
      return emptyBox('至少需要 2 天' + cfg.n + '记录');
    }

    var W = 320, H = 172, L = 36, R = 14, T = 16, B = 26;
    var vals = pts.map(function (p) { return p.v; });
    var vmin = Math.min.apply(null, vals);
    var vmax = Math.max.apply(null, vals);
    var span = Math.max(cfg.minSpan, vmax - vmin);
    var mn = vmin - span * 0.38;
    var mx = vmax + span * 0.38;
    var tgt = cfg.hasTarget ? S.profile.target : null;
    var tgtVisible = nz(tgt) && tgt > 0 && tgt >= mn && tgt <= mx;

    function X(idx) { return L + (idx / (range - 1)) * (W - L - R); }
    function Y(v) { return T + (1 - (v - mn) / (mx - mn)) * (H - T - B); }
    function fx(v) { return v.toFixed(cfg.dec); }

    var g = '';

    [0.2, 0.5, 0.8].forEach(function (f) {
      var v = mn + (mx - mn) * f;
      var y = Y(v);
      g += '<line class="gl" x1="' + L + '" y1="' + y.toFixed(1) + '" x2="' + (W - R) + '" y2="' + y.toFixed(1) + '"/>';
      g += '<text x="' + (L - 6) + '" y="' + (y + 3).toFixed(1) + '" text-anchor="end">' + fx(v) + '</text>';
    });

    if (tgtVisible) {
      var ty = Y(tgt);
      g += '<line class="tgl" x1="' + L + '" y1="' + ty.toFixed(1) + '" x2="' + (W - R) + '" y2="' + ty.toFixed(1) + '"/>';
      g += '<text class="tgt-t" x="' + (W - R) + '" y="' + (ty - 4).toFixed(1) + '" text-anchor="end">目标 ' + tgt + '</text>';
    } else if (nz(tgt) && tgt > 0) {
      g += '<text class="tgt-t" x="' + (W - R) + '" y="' + (T + 9) + '" text-anchor="end">目标 ' +
        tgt + (tgt < mn ? ' ↓' : ' ↑') + '</text>';
    }

    var pstr = pts.map(function (p) {
      return X(p.i).toFixed(1) + ' ' + Y(p.v).toFixed(1);
    }).join(' L ');

    g += '<path class="ar" d="M' + X(pts[0].i).toFixed(1) + ' ' + (H - B) + ' L ' + pstr +
      ' L ' + X(pts[pts.length - 1].i).toFixed(1) + ' ' + (H - B) + ' Z"/>';

    if (range >= 14) {
      var map = {}, av = [];
      pts.forEach(function (p) { map[p.i] = p.v; });
      for (var idx = 0; idx < range; idx++) {
        if (map[idx] == null) continue;
        var win = [];
        for (var j = idx - 6; j <= idx; j++) if (map[j] != null) win.push(map[j]);
        if (win.length >= 3) {
          av.push({ i: idx, v: win.reduce(function (a, b) { return a + b; }, 0) / win.length });
        }
      }
      if (av.length >= 2) {
        g += '<polyline class="av" points="' + av.map(function (p) {
          return X(p.i).toFixed(1) + ',' + Y(p.v).toFixed(1);
        }).join(' ') + '"/>';
      }
    }

    g += '<polyline class="ln" points="' + pts.map(function (p) {
      return X(p.i).toFixed(1) + ',' + Y(p.v).toFixed(1);
    }).join(' ') + '"/>';

    var lastP = pts[pts.length - 1];
    var lx = X(lastP.i), ly = Y(lastP.v);
    var lblY = ly - 9;
    if (ly - 22 < T) lblY = ly + 16;
    g += '<rect x="' + (lx - 32).toFixed(1) + '" y="' + (lblY - 10).toFixed(1) + '" width="29" height="13" fill="var(--card)"/>';
    g += '<circle class="dot" cx="' + lx.toFixed(1) + '" cy="' + ly.toFixed(1) + '" r="3"/>';
    g += '<text class="last" x="' + (lx - 5).toFixed(1) + '" y="' + lblY.toFixed(1) + '" text-anchor="end">' + fx(lastP.v) + '</text>';

    function md(k) { var p = k.split('-'); return (+p[1]) + '/' + (+p[2]); }
    g += '<text x="' + L + '" y="' + (H - 8) + '">' + md(keys[0]) + '</text>';
    g += '<text x="' + (W - R) + '" y="' + (H - 8) + '" text-anchor="end">今天</text>';

    return '<svg class="chart-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + cfg.n + '趋势曲线">' + g + '</svg>';
  }

  function chartWater() {
    var keys = [], i;
    for (i = 6; i >= 0; i--) keys.push(shift(todayKey(), -i));

    var goal = S.profile.waterGoal || 2400;
    var vals = keys.map(function (k) { var d = S.days[k]; return d && nz(d.water) ? d.water : 0; });
    var maxV = Math.max.apply(null, vals);
    if (maxV === 0) return emptyBox('还没有饮水记录');

    var W = 320, H = 136, T = 10, B = 24;
    var base = H - B;
    var top = Math.max(goal, maxV) * 1.06;
    var bw = (W - 10) / 7;
    var g = '';

    var gy = base - (goal / top) * (base - T);
    g += '<line class="goal" x1="6" y1="' + gy.toFixed(1) + '" x2="' + (W - 4) + '" y2="' + gy.toFixed(1) + '"/>';
    g += '<text x="' + (W - 4) + '" y="' + (gy - 4).toFixed(1) + '" text-anchor="end">目标 ' + goal + '</text>';

    vals.forEach(function (v, idx) {
      var h = Math.max(2, (v / top) * (base - T));
      var x = 6 + idx * bw + bw * 0.26;
      var w = bw * 0.48;
      g += '<rect class="bar' + (v >= goal ? ' full' : '') + '" x="' + x.toFixed(1) + '" y="' + (base - h).toFixed(1) +
        '" width="' + w.toFixed(1) + '" height="' + h.toFixed(1) + '" rx="2"/>';
      g += '<text x="' + (x + w / 2).toFixed(1) + '" y="' + (H - 9) + '" text-anchor="middle">' +
        WEEK_1[parseKey(keys[idx]).getDay()] + '</text>';
    });

    return '<svg class="chart-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="近七日饮水量">' + g + '</svg>';
  }

  /* ---------------- 今天 ---------------- */
  function waterExpect(goal) {
    var now = new Date();
    var h = now.getHours() + now.getMinutes() / 60;
    if (h < 7) return 0;
    var frac = clamp((h - 7) / 15, 0, 1);
    return Math.round(goal * frac / 100) * 100;
  }

  var curDay = todayKey();

  function isCurToday() { return curDay === todayKey(); }
  function dayLabel(k) {
    if (k === todayKey()) return '今天';
    if (k === shift(todayKey(), -1)) return '昨天';
    return '补记';
  }

  function renderToday() {
    var k = curDay;
    var d = ensureDay(k);
    var p = S.profile;
    var goal = p.waterGoal || 2400;
    var dt = parseKey(k);
    var realNow = new Date();
    var expect = waterExpect(goal);

    var wpct = goal > 0 ? d.water / goal : 0;
    var ringLen = 2 * Math.PI * 46;
    var offset = ringLen * (1 - clamp(wpct, 0, 1));

    var prev = prevWeight(k);
    var diff = (nz(d.weight) && nz(prev)) ? d.weight - prev : null;
    var toTarget = (nz(d.weight) && nz(p.target)) ? d.weight - p.target : null;

    var exMin = d.exercise.reduce(function (a, x) { return a + (+x.m || 0); }, 0);
    var doneH = S.habits.filter(function (h) { return d.habits[h.id]; }).length;

    var expect = waterExpect(goal);
    var late = isCurToday() && d.water < expect && realNow.getHours() >= 10;

    var wpts = [];
    for (var si = 13; si >= 0; si--) {
      var sday = S.days[shift(k, -si)];
      if (sday && nz(sday.weight)) wpts.push({ x: 13 - si, v: sday.weight });
    }

    var h = '';

    h += '<header class="phead"><div>' +
      '<div class="daynav">' +
      '<button class="navar" data-act="day-prev" aria-label="前一天">‹</button>' +
      '<span class="pdate">' + (dt.getMonth() + 1) + '月' + dt.getDate() + '日 · ' + WEEK_CN[dt.getDay()] + '</span>' +
      '<button class="navar" data-act="day-next"' + (isCurToday() ? ' disabled' : '') + ' aria-label="后一天">›</button>' +
      '</div>' +
      '<h1>' + dayLabel(k) + '</h1><p class="pen">DAILY / ' + k.replace(/-/g,'.') + '</p></div>' +
      '<button class="mini" data-act="copy-summary">复制小结</button></header>';

    /* 体重 */
    h += '<section class="card"><div class="card-top"><h2>体重</h2><span class="hint">' + (wpts.length >= 2 ? '近 14 天' : 'KG') + '</span></div>';
    if (nz(d.weight)) {
      h += '<div class="wmain"><div class="wnum"><b>' + d.weight.toFixed(1) + '</b><span class="unit">kg</span></div>' +
        '<div class="wside">' +
        (diff == null ? '<span class="delta flat">首次记录</span>' :
          '<span class="delta ' + (diff > 0.05 ? 'up' : diff < -0.05 ? 'down' : 'flat') + '">' +
          (diff > 0 ? '+' : '') + diff.toFixed(1) + ' kg 较上次</span>') +
        (toTarget == null ? '' : '<span class="sub">距目标 ' + (toTarget > 0 ? '还差 ' : '已超额 ') + Math.abs(toTarget).toFixed(1) + ' kg</span>') +
        '</div></div>';
    } else {
      h += '<div class="wmain"><div class="wnum is-empty"><b>未记录</b></div>' +
        '<div class="wside"><span class="sub">' + (prev == null ? '第一次记录从这里开始' : '上次 ' + prev.toFixed(1) + ' kg') + '</span></div></div>';
    }
    if (wpts.length >= 2) {
      var wv = wpts.map(function (q) { return q.v; });
      var vmn = Math.min.apply(null, wv), vmx = Math.max.apply(null, wv);
      var padw = Math.max(0.4, (vmx - vmn) * 0.3);
      var mnw = vmn - padw, mxw = vmx + padw;
      function XW(x) { return 4 + x / 13 * 312; }
      function YW(v) { return 4 + (1 - (v - mnw) / (mxw - mnw)) * 34; }
      var sparkPts = wpts.map(function (q) {
        return 'L' + XW(q.x).toFixed(1) + ' ' + YW(q.v).toFixed(1);
      }).join(' ');
      var lastW = wpts[wpts.length - 1];
      h += '<div class="spark"><svg class="spark-svg" viewBox="0 0 320 44">' +
        '<path class="ar" d="M' + XW(wpts[0].x).toFixed(1) + ' 40 ' + sparkPts +
        ' L' + XW(lastW.x).toFixed(1) + ' 40 Z"/>' +
        '<polyline class="ln" points="' + wpts.map(function (q) {
          return XW(q.x).toFixed(1) + ',' + YW(q.v).toFixed(1);
        }).join(' ') + '"/>' +
        '<circle class="dot" cx="' + XW(lastW.x).toFixed(1) + '" cy="' + YW(lastW.v).toFixed(1) + '" r="3"/></svg></div>';
    }
    h += '<div class="wrow">' +
      '<button class="wstep" data-act="w-step" data-d="-0.1" aria-label="减零点一公斤">−</button>' +
      '<input class="winput" data-day="weight" type="number" step="0.1" inputmode="decimal" placeholder="输入今天体重" value="' +
      (nz(d.weight) ? d.weight.toFixed(1) : '') + '">' +
      '<button class="wstep" data-act="w-step" data-d="0.1" aria-label="加零点一公斤">+</button></div>';
    h += '</section>';

    /* 饮水 */
    h += '<section class="card"><div class="card-top"><h2>饮水</h2><span class="hint">目标 ' + goal + ' ML</span></div>';
    h += '<div class="wbody"><div class="ringwrap">' +
      '<svg class="ring" viewBox="0 0 100 100" aria-hidden="true">' +
      '<circle class="rb" cx="50" cy="50" r="46"/>' +
      '<circle class="rf" cx="50" cy="50" r="46" stroke-dasharray="' + ringLen.toFixed(1) + '" stroke-dashoffset="' + offset.toFixed(1) + '"/>' +
      '</svg><div class="ringtxt"><b>' + d.water + '</b><span>/ ' + goal + '</span></div></div>';
    h += '<div class="water-side"><p class="wpct">' + Math.round(wpct * 100) + '%<small>' +
      (d.water >= goal ? '已达标' : '还差 ' + (goal - d.water) + ' ml') + '</small></p>' +
      '<p class="whint' + (late ? ' is-late' : '') + '">' +
      (!isCurToday() ? '正在补记这一天，改动即时保存'
        : realNow.getHours() < 7 ? '还没到该喝水的时段' :
          (late ? '这个点该喝到 <b>' + expect + '</b> ml' :
            '此时段建议累计 <b>' + expect + '</b> ml')) + '</p></div></div>';
    h += '<div class="quick">' +
      '<button class="qbtn" data-act="water" data-ml="200">+200</button>' +
      '<button class="qbtn" data-act="water" data-ml="300">+300</button>' +
      '<button class="qbtn" data-act="water" data-ml="500">+500</button>' +
      '<button class="qbtn is-menu" data-act="water" data-ml="-200">−200</button></div>';
    h += '</section>';

    /* 热量 */
    var intake = kcalOf(d);
    var kGoal = kcalGoal();
    var kLeft = kGoal - intake;
    var kpct = kGoal ? Math.min(100, Math.round(intake / kGoal * 100)) : 0;
    h += '<section class="card"><div class="card-top"><h2>热量</h2><span class="hint">目标 ' + kGoal + ' KCAL</span></div>' +
      '<div class="kmain"><b>' + intake + '</b><span>kcal</span>' +
      '<button class="mini" data-act="go-intake">拍照记录</button></div>' +
      '<div class="kbar"><i style="width:' + kpct + '%" class="' + (kLeft < 0 ? 'over' : '') + '"></i></div>' +
      '<div class="kfoot"><span>' + (kLeft < 0 ? '超出 ' + (-kLeft) : '还可吃 ' + kLeft) + ' kcal</span>' +
      '<span>' + d.meals.length + ' 条记录</span></div></section>';

    /* 运动 */
    h += '<section class="card"><div class="card-top"><h2>运动</h2><span class="hint">' +
      (d.exercise.length ? d.exercise.length + ' 项' : '未记录') + '</span></div>';
    if (exMin) {
      h += '<div class="exbig"><b>' + exMin + '</b><span>分钟 · 共 ' + d.exercise.length + ' 项</span></div>';
    }
    h += '<div class="chips">' + EX_TYPES.map(function (t) {
      return '<button class="chip" data-act="ex-add" data-t="' + t + '">+ ' + t + '</button>';
    }).join('') + '</div>';
    if (d.exercise.length) {
      h += '<div class="exlist">' + d.exercise.map(function (x, i) {
        return '<div class="exrow" data-i="' + i + '"><i class="tag"></i>' +
          '<span class="nm">' + esc(x.t) + '</span>' +
          '<button class="stp" data-act="ex-min" data-i="' + i + '" data-d="-5">−</button>' +
          '<span class="minutes">' + x.m + '′</span>' +
          '<button class="stp" data-act="ex-min" data-i="' + i + '" data-d="5">+</button>' +
          '<button class="del" data-act="ex-del" data-i="' + i + '" aria-label="删除">×</button></div>';
      }).join('') + '</div>';
    } else {
      h += '<p class="empty-line">还没有运动记录。</p>';
    }
    h += '</section>';

    /* 身体数据 */
    h += '<section class="card"><div class="card-top"><h2>身体数据</h2></div><div class="two">' +
      '<div class="field-box"><label>睡眠时长 h</label>' +
      '<input data-day="sleep" type="number" step="0.5" inputmode="decimal" placeholder="—" value="' + (nz(d.sleep) ? d.sleep : '') + '"></div>' +
      '<div class="field-box"><label>今日步数</label>' +
      '<input data-day="steps" type="number" step="500" inputmode="numeric" placeholder="—" value="' + (nz(d.steps) ? d.steps : '') + '"></div>' +
      '</div><div class="two" style="margin-top:9px">' +
      '<div class="field-box"><label>体脂率 %</label>' +
      '<input data-day="bodyFat" type="number" step="0.1" inputmode="decimal" placeholder="—" value="' + (nz(d.bodyFat) ? d.bodyFat : '') + '"></div>' +
      '<div class="field-box"><label>腰围 cm</label>' +
      '<input data-day="waist" type="number" step="0.5" inputmode="decimal" placeholder="—" value="' + (nz(d.waist) ? d.waist : '') + '"></div>' +
      '</div></section>';

    /* 习惯 */
    h += '<section class="card"><div class="card-top"><h2>习惯打卡</h2><span class="hint">' +
      doneH + ' / ' + S.habits.length + '</span></div>';
    if (!S.habits.length) {
      h += '<p class="empty-line">还没有习惯。</p>';
    } else {
      h += S.habits.map(function (x) {
        var on = !!d.habits[x.id];
        var st = streakOf(x);
        return '<button class="chk-row' + (on ? ' on' : '') + '" data-act="habit-toggle" data-id="' + x.id + '">' +
          '<i class="chk-box"><svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6.4L4.7 9 10 3.2"/></svg></i>' +
          '<span class="nm">' + esc(x.name) + '</span>' +
          '<span class="stk' + (st ? ' on' : '') + '">' + (st ? st + ' 天' : '—') + '</span></button>';
      }).join('');
    }
    h += '</section>';

    /* 备注 */
    h += '<section class="card"><div class="card-top"><h2>今日备注</h2></div>' +
      '<textarea class="note" data-day="note" placeholder="吃了什么、身体感觉、为什么没达标…">' + esc(d.note) + '</textarea></section>';

    return h;
  }

  /* ---------------- 趋势 ---------------- */
  var trendRange = 7;
  var trendMetric = 'weight';

  function renderTrend() {
    var m = METRIC[trendMetric];
    var cur = latestOf(trendMetric);
    var a7 = avg(trendMetric, 7);
    var a30 = avg(trendMetric, 30);
    var bmi = bmiOf();
    var target = S.profile.target;

    var h = '';
    h += '<header class="phead"><div><p class="pdate">近 ' + trendRange + ' 天</p><h1>趋势</h1><p class="pen">TRENDS</p></div></header>';

    h += '<section class="card"><div class="card-top"><h2>' + m.n + '曲线</h2>' +
      '<div class="seg"><button data-act="range" data-r="7" class="' + (trendRange === 7 ? 'on' : '') + '">7 天</button>' +
      '<button data-act="range" data-r="30" class="' + (trendRange === 30 ? 'on' : '') + '">30 天</button></div></div>';

    h += '<div class="mtabs">' + ['weight', 'bodyFat', 'waist'].map(function (key) {
      return '<button data-act="metric" data-m="' + key + '" class="' + (trendMetric === key ? 'on' : '') + '">' +
        METRIC[key].n + '</button>';
    }).join('') + '</div>';

    h += '<div class="chart">' + chartMetric(trendMetric, trendRange) + '</div>';

    var cell4;
    if (trendMetric === 'weight') {
      cell4 = '<label>距目标还差</label><b>' +
        (cur != null && nz(target) ? ((cur - target) > 0 ? (cur - target).toFixed(1) : '已达成') : '—') +
        (cur != null && nz(target) && (cur - target) > 0 ? '<small>kg</small>' : '') + '</b>';
    } else {
      var first = null;
      for (var i = 29; i >= 0; i--) {
        var d0 = S.days[shift(todayKey(), -i)];
        if (d0 && nz(d0[trendMetric])) { first = d0[trendMetric]; break; }
      }
      var chg = (cur != null && first != null) ? cur - first : null;
      cell4 = '<label>30 天变化</label><b>' +
        (chg == null ? '—' : (chg > 0 ? '+' : '') + chg.toFixed(1) + '<small>' + m.unit + '</small>') + '</b>';
    }

    h += '<div class="statrow">' +
      '<div class="stat"><label>最新</label><b>' + (cur != null ? cur.toFixed(1) : '—') + '<small>' + m.unit + '</small></b></div>' +
      '<div class="stat"><label>7 日均值</label><b>' + (a7 != null ? a7.toFixed(1) : '—') + '<small>' + m.unit + '</small></b></div>' +
      '<div class="stat"><label>30 日均值</label><b>' + (a30 != null ? a30.toFixed(1) : '—') + '<small>' + m.unit + '</small></b></div>' +
      '<div class="stat">' + cell4 + '</div>' +
      '</div>' +
      '</section>';

    var goalK = kcalGoal();
    var kHit = 0, kSum = 0, kDays = 0;
    for (var di = 0; di < 7; di++) {
      var dm = S.days[shift(todayKey(), -di)];
      if (!dm || !Array.isArray(dm.meals) || !dm.meals.length) continue;
      var kv = kcalOf(dm);
      kSum += kv; kDays++;
      if (kv <= goalK) kHit++;
    }
    h += '<section class="card"><div class="card-top"><h2>热量 7 日</h2><span class="hint">目标 ' + goalK + ' KCAL</span></div>' +
      '<div class="rows">' +
      '<div class="row-i"><span>日均摄入</span><b>' + (kDays ? Math.round(kSum / kDays) + ' kcal' : '—') + '</b></div>' +
      '<div class="row-i"><span>没有超标</span><b class="' + (kDays && kHit >= 5 ? 'ok' : '') + '">' + kHit + ' / ' + kDays + ' 天</b></div>' +
      '<div class="row-i"><span>日均缺口</span><b>' + (kDays ? Math.round((goalK * kDays - kSum) / kDays) + ' kcal' : '—') + '</b></div>' +
      '</div></section>';

    var waterGoal = S.profile.waterGoal || 2400;
    var hit = 0;
    for (var wi = 0; wi < 7; wi++) {
      var dd = S.days[shift(todayKey(), -wi)];
      if (dd && nz(dd.water) && dd.water >= waterGoal) hit++;
    }
    var avgWater = avg('water', 7);
    var exTotal = sumMinutes(7);
    var avgSleep = avg('sleep', 7);
    var avgSteps = avg('steps', 7);
    var logged = 0;
    for (var j = 0; j < 7; j++) if (S.days[shift(todayKey(), -j)]) logged++;

    h += '<section class="card"><div class="card-top"><h2>饮水 7 日</h2><span class="hint">达标 ' + hit + ' / 7</span></div>';
    h += '<div class="chart">' + chartWater() + '</div>';
    h += '<div class="rows">' +
      '<div class="row-i"><span>日均饮水</span><b>' + (avgWater ? Math.round(avgWater) + ' ml' : '—') + '</b></div>' +
      '<div class="row-i"><span>日均达成率</span><b class="' + (avgWater && avgWater >= waterGoal ? 'ok' : '') + '">' +
      (avgWater ? Math.round(avgWater / waterGoal * 100) + '%' : '—') + '</b></div>' +
      '</div></section>';

    h += '<section class="card"><div class="card-top"><h2>本周概览</h2><span class="hint">近 7 天</span></div><div class="rows">' +
      '<div class="row-i"><span>记录天数</span><b>' + logged + ' / 7</b></div>' +
      '<div class="row-i"><span>运动总时长</span><b class="' + (exTotal >= 150 ? 'amber' : '') + '">' + exTotal + ' 分钟</b></div>' +
      '<div class="row-i"><span>平均睡眠</span><b class="' + (avgSleep && avgSleep >= 7 ? 'ok' : '') + '">' +
      (avgSleep ? avgSleep.toFixed(1) + ' 小时' : '—') + '</b></div>' +
      '<div class="row-i"><span>平均步数</span><b>' + (avgSteps ? Math.round(avgSteps).toLocaleString('en-US') + ' 步' : '—') + '</b></div>' +
      '<div class="row-i"><span>BMI</span><b>' + (bmi ? bmi.v.toFixed(1) + ' · ' + bmi.tag : '—') + '</b></div>' +
      '</div></section>';

    return h;
  }

  /* ---------------- 饮食 ---------------- */
  function renderIntake() {
    var k = todayKey();
    var d = ensureDay(k);
    var goalK = kcalGoal();
    var intake = kcalOf(d);
    var left = goalK - intake;

    var h = '';
    h += '<header class="phead"><div><p class="pdate">今日 ' + d.meals.length + ' 餐 · ' +
      (intake ? intake + ' KCAL' : '未记录') + '</p><h1>饮食</h1><p class="pen">INTAKE / CALORIES</p></div>' +
      '<button class="mini" data-act="go-me">代谢</button></header>';

    /* 按餐次分组 */
    var groups = {};
    var ORDER = ['早餐', '午餐', '晚餐', '加餐', '记录'];
    d.meals.forEach(function (m) {
      var t = mealTag(m.tm);
      (groups[t] = groups[t] || []).push(m);
    });

    /* 热量圆环 + 三餐分布 */
    var bars = ORDER.map(function (t) {
      var v = (groups[t] || []).reduce(function (a, m) { return a + (+m.kcal || 0); }, 0);
      return { n: t === '记录' ? '其他' : t.slice(0, 1), v: Math.round(v) };
    });
    var vals = bars.map(function (b) { return b.v; });
    vals.push(goalK / 3);
    var bmax = Math.max.apply(null, vals) || 1;
    var ringLen = 2 * Math.PI * 44;
    var roff = ringLen * (1 - clamp(intake / (goalK || 1), 0, 1));

    h += '<section class="card kcard"><div class="card-top"><h2>今日摄入</h2>' +
      '<span class="hint">目标 ' + goalK + ' KCAL</span></div>';
    h += '<div class="krow"><div class="kring-wrap">' +
      '<svg class="kring" viewBox="0 0 100 100" aria-hidden="true">' +
      '<circle class="rb" cx="50" cy="50" r="44"/>' +
      '<circle class="rf' + (left < 0 ? ' over' : '') + '" cx="50" cy="50" r="44" stroke-dasharray="' +
      ringLen.toFixed(1) + '" stroke-dashoffset="' + roff.toFixed(1) + '"/></svg>' +
      '<div class="kring-txt' + (left < 0 ? ' over' : '') + '"><label>' + (left < 0 ? '已超出' : '还可吃') +
      '</label><b>' + Math.abs(left) + '</b><span>kcal</span></div></div>';
    h += '<div class="mealbars">' + bars.map(function (b) {
      var hp = Math.max(3, Math.round(b.v / bmax * 100));
      return '<div class="mb"><span class="v' + (b.v ? '' : ' zero') + '">' + (b.v || '\u2014') + '</span>' +
        '<div class="t"><i style="height:' + (b.v ? hp : 0) + '%"></i></div>' +
        '<span class="l">' + b.n + '</span></div>';
    }).join('') + '</div></div>';
    h += '<div class="kact">' +
      '<button class="btn btn-amber" data-act="pick-photo">拍照 / 选图</button>' +
      '<button class="btn" data-act="meal-custom">手动输入</button></div>';
    h += '</section>';

    /* 今日记录 · 按餐分组 */
    h += '<section class="card"><div class="card-top"><h2>今日记录</h2><span class="hint">' +
      (d.meals.length ? d.meals.length + ' 条 · ' + intake + ' KCAL' : '空') + '</span></div>';
    if (!d.meals.length) {
      h += '<p class="empty-line">今天还没有记录。</p>';
    } else {
      ORDER.forEach(function (t) {
        var items = groups[t];
        if (!items || !items.length) return;
        var sub = items.reduce(function (a, m) { return a + (+m.kcal || 0); }, 0);
        h += '<div class="mg"><div class="mg-head"><span>' + (t === '记录' ? '其他' : t) + '</span>' +
          '<em>' + items.length + ' 项 · ' + Math.round(sub) + ' kcal</em></div><div class="meals">';
        items.forEach(function (m) {
          var thumb = m.photo
            ? '<i class="thumb" style="background-image:url(' + m.photo + ')"></i>'
            : '<i class="thumb is-empty">' + esc(String(m.t || '.').slice(0, 1)) + '</i>';
          h += '<div class="mrow">' + thumb +
            '<div class="mi"><b>' + esc(m.t) + '</b><span>' + (m.tm ? esc(m.tm) + ' · ' + (t === '记录' ? '其他' : t) : (t === '记录' ? '未记时间' : t)) + '</span></div>' +
            '<b class="mk">' + Math.round(m.kcal) + '<small>kcal</small></b>' +
            '<button class="del" data-act="meal-del" data-id="' + m.id + '" aria-label="删除">\u00d7</button></div>';
        });
        h += '</div></div>';
      });
    }
    h += '</section>';

    /* 食物库 */
    h += '<section class="card"><div class="card-top"><h2>食物库</h2></div>' +
      '<input class="food-q" id="foodQ" placeholder="搜食物，例如 鸡蛋 / 拿铁" autocomplete="off">' +
      '<div class="foods" id="foodList">' +
      FOODS.map(function (f) {
        return '<button class="food-row" data-act="food-add" data-n="' + esc(f.n) + '" data-k="' + f.k +
          '" data-name="' + esc(f.n).toLowerCase() + '"><span>' + esc(f.n) + '</span>' +
          '<em>' + f.k + ' kcal<span class="fu"> / ' + f.u + '</span></em></button>';
      }).join('') +
      '</div>' +
      '</section>';

    return h;
  }

  /* ---------------- 习惯 ---------------- */
  function renderHabits() {
    var k = todayKey();
    var d = ensureDay(k);
    var done = S.habits.filter(function (x) { return d.habits[x.id]; }).length;

    var h = '<header class="phead"><div><p class="pdate">今日 ' + done + ' / ' + S.habits.length + '</p><h1>习惯</h1><p class="pen">HABITS / 14 DAYS</p></div></header>';

    h += '<section class="card"><div class="card-top"><h2>新增习惯</h2></div>' +
      '<div class="add-line"><input id="habitName" placeholder="例如：晚饭后散步 20 分钟" maxlength="24" autocomplete="off">' +
      '<button class="btn btn-amber" data-act="habit-add">添加</button></div>' +
      '</section>';

    h += '<section class="card"><div class="card-top"><h2>打卡情况</h2><span class="hint">近 14 天</span></div>';
    if (!S.habits.length) {
      h += '<p class="empty-line">还没有任何习惯。</p>';
    } else {
      h += S.habits.map(function (x) {
        var cells = '';
        for (var i = 13; i >= 0; i--) {
          var kk = shift(todayKey(), -i);
          var dd = S.days[kk];
          var on = !!(dd && dd.habits && dd.habits[x.id]);
          cells += '<i class="' + (on ? 'on' : '') + (i === 0 ? ' now' : '') + '" title="' + kk + '"></i>';
        }
        var st = streakOf(x);
        var todayDone = !!(d.habits[x.id]);
        var cls = st ? (todayDone ? '' : ' pending') : ' zero';
        return '<div class="hblock"><div class="hblock-top">' +
          '<span class="hname">' + esc(x.name) + '</span>' +
          '<div class="hmeta"><span class="streak ' + cls + '">' + (st ? '连续 ' + st + ' 天' : '中断') + '</span>' +
          '<button class="hdel" data-act="habit-del" data-id="' + x.id + '" aria-label="删除习惯">×</button></div>' +
          '</div><div class="hgrid">' + cells + '</div>' +
          '<div class="axis"><span>13 天前</span><span>今天</span></div></div>';
      }).join('');
    }
    h += '</section>';

    var total = 0, perfect = 0;
    for (var i = 0; i < 14; i++) {
      var dd = S.days[shift(todayKey(), -i)];
      if (!dd) continue;
      var c = S.habits.filter(function (x) { return dd.habits && dd.habits[x.id]; }).length;
      total += c;
      if (S.habits.length && c === S.habits.length) perfect++;
    }
    h += '<section class="card"><div class="card-top"><h2>近 14 天</h2></div><div class="rows">' +
      '<div class="row-i"><span>累计打卡次数</span><b>' + total + ' 次</b></div>' +
      '<div class="row-i"><span>全勤天数</span><b class="' + (perfect ? 'ok' : '') + '">' + perfect + ' 天</b></div>' +
      '<div class="row-i"><span>今日完成</span><b>' + done + ' / ' + S.habits.length + '</b></div>' +
      '</div></section>';

    return h;
  }

  /* ---------------- 我的 ---------------- */
  var BMR_MODES = [
    { k: 'mifflin', n: 'Mifflin' },
    { k: 'harris', n: 'Harris' },
    { k: 'katch', n: 'Katch' }
  ];

  function macroOf(kcal, w, mode) {
    var pg = mode === 'cut' ? 2.0 : mode === 'bulk' ? 1.8 : 1.6;
    var prot = Math.round(w * pg);
    var fat = Math.round(kcal * 0.25 / 9);
    var carb = Math.max(0, Math.round((kcal - prot * 4 - fat * 9) / 4));
    return { p: prot, c: carb, f: fat };
  }

  function avgIntake7() {
    var win = [];
    for (var i = 1; i <= 7; i++) {
      var d = S.days[shift(todayKey(), -i)];
      if (d && Array.isArray(d.meals) && d.meals.length) win.push(kcalOf(d));
    }
    if (win.length < 3) return null;
    return win.reduce(function (a, b) { return a + b; }, 0) / win.length;
  }

  function weeklyChange() {
    var t = tdeeOf(), s = suggestedKcal();
    if (!t || !s) return null;
    return (s - t) * 7 / 7700;
  }

  function chartEnergy(range) {
    var keys = [], i;
    for (i = range; i >= 1; i--) keys.push(shift(todayKey(), -i));

    var lastW = null, back = shift(keys[0], -1);
    for (i = 0; i < 120; i++) {
      var db = S.days[back];
      if (db && nz(db.weight) && db.weight > 0) { lastW = db.weight; break; }
      back = shift(back, -1);
    }

    var bfNow = latestOf('bodyFat');
    var mode = S.profile.bmrMode || 'mifflin';
    var act = S.profile.activity || 1.375;
    var raw = [], tdee = [];

    for (i = 0; i < keys.length; i++) {
      var d = S.days[keys[i]];
      if (d && nz(d.weight) && d.weight > 0) lastW = d.weight;
      var b = lastW == null ? null : bmrWith(mode, lastW, (d && nz(d.bodyFat)) ? d.bodyFat : bfNow);
      tdee.push(b == null ? null : Math.round(b * act));
      raw.push(d && Array.isArray(d.meals) && d.meals.length ? kcalOf(d) : null);
    }

    var avg = [];
    for (i = 0; i < raw.length; i++) {
      if (raw[i] == null) continue;
      var win = [];
      for (var j = i - 6; j <= i; j++) if (raw[j] != null) win.push(raw[j]);
      if (win.length >= 3) {
        avg.push({ i: i, v: win.reduce(function (a, x) { return a + x; }, 0) / win.length });
      }
    }
    if (avg.length < 2) return emptyBox('热量收支曲线需要更多饮食记录');

    var all = avg.map(function (p) { return p.v; });
    tdee.forEach(function (v) { if (v != null) all.push(v); });
    var vmin = Math.min.apply(null, all), vmax = Math.max.apply(null, all);
    var pad = Math.max(80, (vmax - vmin) * 0.35);
    var mn = vmin - pad, mx = vmax + pad;

    function X(idx) { return 40 + (idx / (range - 1)) * (320 - 40 - 14); }
    function Y(v) { return 18 + (1 - (v - mn) / (mx - mn)) * (172 - 18 - 26); }

    var g = '';
    [0.15, 0.5, 0.85].forEach(function (f) {
      var v = mn + (mx - mn) * f, y = Y(v);
      g += '<line class="gl" x1="40" y1="' + y.toFixed(1) + '" x2="' + (320 - 14) + '" y2="' + y.toFixed(1) + '"/>';
      g += '<text x="34" y="' + (y + 3).toFixed(1) + '" text-anchor="end">' + Math.round(v) + '</text>';
    });

    var tpts = [];
    tdee.forEach(function (v, idx) { if (v != null) tpts.push({ i: idx, v: v }); });

    g += '<path class="ar" d="M' + X(avg[0].i).toFixed(1) + ' ' + (172 - 26) + ' L ' +
      avg.map(function (x) { return X(x.i).toFixed(1) + ' ' + Y(x.v).toFixed(1); }).join(' L ') +
      ' L ' + X(avg[avg.length - 1].i).toFixed(1) + ' ' + (172 - 26) + ' Z"/>';

    if (tpts.length >= 2) {
      g += '<polyline class="ln2" points="' + tpts.map(function (x) {
        return X(x.i).toFixed(1) + ',' + Y(x.v).toFixed(1);
      }).join(' ') + '"/>';
    }

    g += '<polyline class="ln" points="' + avg.map(function (x) {
      return X(x.i).toFixed(1) + ',' + Y(x.v).toFixed(1);
    }).join(' ') + '"/>';

    var la = avg[avg.length - 1], lt = tpts[tpts.length - 1];
    var lx = X(la.i);
    g += '<circle class="dot" cx="' + lx.toFixed(1) + '" cy="' + Y(la.v).toFixed(1) + '" r="3"/>';
    g += '<rect x="' + (lx - 59).toFixed(1) + '" y="' + (Y(la.v) - 19).toFixed(1) +
      '" width="51" height="13" fill="var(--card)"/>';
    g += '<text class="last" x="' + (lx - 8).toFixed(1) + '" y="' + (Y(la.v) - 8).toFixed(1) +
      '" text-anchor="end">摄入 ' + Math.round(la.v) + '</text>';
    if (lt) {
      g += '<circle class="dot2" cx="' + X(lt.i).toFixed(1) + '" cy="' + Y(lt.v).toFixed(1) + '" r="2.6"/>';
      g += '<text class="tdee-t" x="' + (X(lt.i) - 8).toFixed(1) + '" y="' + (Y(lt.v) - 6).toFixed(1) +
        '" text-anchor="end">TDEE ' + Math.round(lt.v) + '</text>';
    }

    function md(k) { var q = k.split('-'); return (+q[1]) + '/' + (+q[2]); }
    g += '<text x="40" y="' + (172 - 8) + '">' + md(keys[0]) + '</text>';
    g += '<text x="' + (320 - 14) + '" y="' + (172 - 8) + '" text-anchor="end">昨天</text>';

    return '<svg class="chart-svg" viewBox="0 0 320 172" role="img" aria-label="热量收支曲线">' + g + '</svg>';
  }

  function renderMe() {
    var p = S.profile;
    var bmi = bmiOf();
    var w = latestWeight();
    var recommend = w ? Math.round(w * 33 / 100) * 100 : 2000;
    var dayCount = Object.keys(S.days).length;
    var bytes = 0;
    try { bytes = new Blob([JSON.stringify(S)]).size; } catch (e) { bytes = JSON.stringify(S).length; }
    var sizeTxt = bytes < 1024 ? bytes + ' B' : Math.round(bytes / 1024) + ' KB';

    var mode = p.bmrMode || 'mifflin';
    var bf = latestOf('bodyFat');
    var bmr = bmrOf(), tdee = tdeeOf(), sug = suggestedKcal();
    var gm = p.goalMode || 'cut';
    var macros = (sug && w) ? macroOf(sug, w, gm) : null;
    var wk = weeklyChange();
    var gapTxt = '';

    var h = '<header class="phead"><div><p class="pdate">身体资料</p><h1>我的</h1><p class="pen">PROFILE / METABOLISM</p></div></header>';

    /* 基础资料 */
    h += '<section class="card"><div class="card-top"><h2>基础资料</h2><span class="hint">BODY</span></div>';
    h += '<div class="sex-row">' +
      '<button data-act="sex" data-v="m" class="' + (p.sex === 'm' ? 'on' : '') + '">男</button>' +
      '<button data-act="sex" data-v="f" class="' + (p.sex === 'f' ? 'on' : '') + '">女</button></div>';
    h += '<div class="two">' +
      '<div class="field-box"><label>身高 cm</label><input data-profile="height" type="number" inputmode="numeric" value="' + (p.height || '') + '"></div>' +
      '<div class="field-box"><label>目标体重 kg</label><input data-profile="target" type="number" step="0.5" inputmode="decimal" value="' + (p.target || '') + '"></div>' +
      '</div>';
    h += '<div class="two" style="margin-top:9px">' +
      '<div class="field-box"><label>每日饮水 ml</label><input data-profile="waterGoal" type="number" step="100" inputmode="numeric" value="' + (p.waterGoal || '') + '"></div>' +
      '<div class="field-box"><label>按体重推荐</label><b class="ph">' + recommend + ' ml</b></div>' +
      '</div>';
    h += '<button class="btn btn-block" style="margin-top:9px" data-act="use-recommend">用推荐值 ' + recommend + ' ml</button>';
    if (bmi) {
      h += '<div class="bmi"><b>' + bmi.v.toFixed(1) + '</b><span class="tag">' + bmi.tag + '</span></div>';
    }
    h += '</section>';

    /* 代谢 */
    h += '<section class="card"><div class="card-top"><h2>代谢</h2><span class="hint">KCAL / DAY</span></div>';
    h += '<div class="mtabs">' + BMR_MODES.map(function (m) {
      var off = m.k === 'katch' && !nz(bf);
      return '<button data-act="bmr-mode" data-v="' + m.k + '" class="' + (mode === m.k ? 'on' : '') + '"' +
        (off ? ' disabled' : '') + '>' + m.n + '</button>';
    }).join('') + '</div>';
    h += '<div class="metab-grid">' +
      '<div class="metab-cell"><label>基础代谢 BMR</label><b>' + (bmr || '—') + (bmr ? '<small>kcal</small>' : '') + '</b></div>' +
      '<div class="metab-cell"><label>日常消耗 TDEE</label><b>' + (tdee || '—') + (tdee ? '<small>kcal</small>' : '') + '</b></div>' +
      '</div>';
    h += '<div class="act-row">' + ACTIVITY.map(function (a) {
      return '<button class="act-btn' + (Math.abs((p.activity || 1.375) - a.v) < 0.001 ? ' on' : '') +
        '" data-act="activity" data-v="' + a.v + '">' + a.n + '</button>';
    }).join('') + '</div>';
    h += '</section>';

    /* 热量目标 */
    h += '<section class="card"><div class="card-top"><h2>热量目标</h2><span class="hint">GOAL</span></div>';
    h += '<div class="sex-row">' + GOAL_MODES.map(function (g) {
      return '<button data-act="goal-mode" data-v="' + g.k + '" class="' + (gm === g.k ? 'on' : '') + '">' + g.n + '</button>';
    }).join('') + '</div>';
    h += '<div class="sug"><label>建议摄入</label><b>' + (sug || '—') + '</b>' +
      (sug ? '<span>kcal</span>' : '') +
      (wk == null ? '' : '<em class="wk">' + (wk > 0 ? '+' : wk < 0 ? '\u2212' : '') + Math.abs(wk).toFixed(1) + ' kg / 周</em>') + '</div>';
    if (macros && sug) {
      h += '<div class="macro-grid">' +
        '<div class="macro"><label>蛋白质</label><b>' + macros.p + '<small>g</small></b><i>' +
        (macros.p * 4) + ' kcal · ' + Math.round(macros.p * 4 / sug * 100) + '%</i></div>' +
        '<div class="macro"><label>碳水</label><b>' + macros.c + '<small>g</small></b><i>' +
        (macros.c * 4) + ' kcal · ' + Math.round(macros.c * 4 / sug * 100) + '%</i></div>' +
        '<div class="macro"><label>脂肪</label><b>' + macros.f + '<small>g</small></b><i>' +
        (macros.f * 9) + ' kcal · ' + Math.round(macros.f * 9 / sug * 100) + '%</i></div>' +
        '</div>';
    }
    h += '<button class="btn btn-amber btn-block" style="margin-top:10px" data-act="use-kcal">设为每日目标 ' + (sug || '—') + ' kcal</button>';
    h += '</section>';

    /* 热量收支 */
    var avgIn = avgIntake7();
    if (avgIn != null && tdee) {
      var gapNow = Math.round(avgIn - tdee);
      gapTxt = (gapNow <= 0 ? '缺口 ' + (-gapNow) : '盈余 ' + gapNow) + ' KCAL';
    }
    h += '<section class="card"><div class="card-top"><h2>热量收支</h2><span class="hint">' + (gapTxt || '30 天') + '</span></div>' +
      '<div class="chart">' + chartEnergy(30) + '</div>' +
      '<div class="legend"><span><i></i>摄入 · 7 日均</span><span><i class="dash"></i>TDEE 消耗</span></div>' +
      '</section>';

    h += '<section class="card">本页使用模拟记录，关闭后将重置。</section>';
    return h;
  }

  /* ---------------- 路由 ---------------- */
  var TABS = ['today', 'intake', 'trend', 'habits', 'me'];
  var lastTab = '';

  let activeView = 'today'
  function currentTab(){return activeView}
  function goTo(tab){activeView=tab;route()}
  document.addEventListener('click',function(e){
    let a=e.target.closest('.tabbar a');if(!a)return;
    e.preventDefault();goTo(a.dataset.tab)
  })
  function route() {
    var t = currentTab();
    var html = t === 'trend' ? renderTrend()
      : t === 'intake' ? renderIntake()
        : t === 'habits' ? renderHabits()
          : t === 'me' ? renderMe()
            : renderToday();
    $('#view').innerHTML = html;
    $$('.tabbar a').forEach(function (a) {
      a.classList.toggle('on', a.getAttribute('data-tab') === t);
    });
    if (t !== 'today') curDay = todayKey();
    if (t !== lastTab) {
      window.scrollTo(0, 0);
      lastTab = t;
    }
  }

  /* ---------------- 交互 ---------------- */
  function summaryText() {
    var k = curDay;
    var d = dayOf(k);
    var dt = parseKey(k);
    var goal = S.profile.waterGoal || 2400;
    var prev = prevWeight(k);
    var diff = (nz(d.weight) && nz(prev)) ? d.weight - prev : null;
    var ex = d.exercise || [];
    var exTxt = ex.length ? ex.map(function (x) { return x.t + ' ' + x.m + '′'; }).join('、') + '（共 ' +
      ex.reduce(function (a, x) { return a + (+x.m || 0); }, 0) + ' 分钟）' : '无';
    var doneH = S.habits.filter(function (x) { return d.habits && d.habits[x.id]; });

    var lines = [];
    lines.push((dt.getMonth() + 1) + '月' + dt.getDate() + '日 ' + WEEK_CN[dt.getDay()] + ' · 日课');
    lines.push('体重 ' + (nz(d.weight) ? d.weight.toFixed(1) + ' kg' + (diff == null ? '' : '（较上次 ' + (diff > 0 ? '+' : '') + diff.toFixed(1) + '）') : '未记录'));
    lines.push('饮水 ' + d.water + ' / ' + goal + ' ml（' + Math.round(d.water / goal * 100) + '%）');
    lines.push('运动 ' + exTxt);
    lines.push('睡眠 ' + (nz(d.sleep) ? d.sleep + ' 小时' : '—') + ' · 步数 ' + (nz(d.steps) ? d.steps : '—'));
    if (d.meals && d.meals.length) lines.push('热量 ' + kcalOf(d) + ' / ' + kcalGoal() + ' kcal（' + d.meals.length + ' 条）');
    if (nz(d.bodyFat) || nz(d.waist)) {
      lines.push('体脂 ' + (nz(d.bodyFat) ? d.bodyFat + '%' : '—') + ' · 腰围 ' + (nz(d.waist) ? d.waist + ' cm' : '—'));
    }
    if (S.habits.length) {
      lines.push('习惯 ' + doneH.length + ' / ' + S.habits.length +
        (doneH.length ? '：' + doneH.map(function (x) { return x.name; }).join('、') : ''));
    }
    if (d.note) lines.push('备注 ' + d.note);
    return lines.join('\n');
  }

  function addExercise(t) {
    var d = ensureDay(curDay);
    d.exercise.push({ t: t, m: 30 });
    save();
    route();
    toast('已记 ' + t + ' 30 分钟');
  }

  function addHabit() {
    var inp = $('#habitName');
    if (!inp) return;
    var name = inp.value.trim();
    if (!name) { inp.focus(); return toast('先写一个习惯名'); }
    if (S.habits.length >= 10) return toast('习惯最多 10 条');
    S.habits.push({ id: 'h' + Date.now(), name: name });
    save();
    route();
    toast('已添加');
  }

  var pendingPhoto = '';

  function sheetEl() {
    var w = document.getElementById('sheetWrap');
    if (!w) {
      w = document.createElement('div');
      w.id = 'sheetWrap';
      w.className = 'sheet-wrap';
      w.addEventListener('click', function (e) { if (e.target === w) closeSheet(); });
      document.body.appendChild(w);
    }
    return w;
  }

  function closeSheet() {
    var w = document.getElementById('sheetWrap');
    if (w) { w.classList.remove('on'); w.innerHTML = ''; }
  }

  function openMealSheet(photo, name, kcal) {
    pendingPhoto = photo || '';
    var inner = '<div class="sheet-head"><h3>这一餐吃了什么</h3>' +
      '<button class="sclose" data-act="sheet-close" aria-label="关闭">×</button></div>' +
      '<div class="sheet-body">' +
      (photo ? '<i class="shot" style="background-image:url(' + photo + ')"></i>' : '') +
      '<div class="two" style="margin-top:' + (photo ? '12px' : '0') + '">' +
      '<div class="field-box"><label>名称</label><input id="mealName" placeholder="例如 番茄炒蛋" maxlength="20" value="' + esc(name || '') + '"></div>' +
      '<div class="field-box"><label>热量 kcal</label><input id="mealKcal" type="number" inputmode="numeric" placeholder="0" value="' + (kcal || '') + '"></div>' +
      '</div>' +
      '</div>' +
      '<div class="sheet-foot"><button class="btn" data-act="sheet-close">取消</button>' +
      '<button class="btn btn-amber" data-act="meal-save">保存</button></div>';
    var w = sheetEl();
    w.innerHTML = '<div class="sheet">' + inner + '</div>';
    w.classList.add('on');
  }

  function addMeal(name, kcal, tm, photo) {
    var d = ensureDay(todayKey());
    var now = new Date();
    d.meals.push({
      id: 'm' + Date.now() + Math.floor(Math.random() * 900),
      t: name || '自定义',
      kcal: Math.max(0, Math.round(kcal) || 0),
      tm: tm || (pad(now.getHours()) + ':' + pad(now.getMinutes())),
      photo: photo || ''
    });
    save();
  }

  function compressImage(file, cb) {
    var fr = new FileReader();
    fr.onload = function () {
      var img = new Image();
      img.onload = function () {
        var max = 300;
        var r = Math.min(1, max / Math.max(img.width, img.height));
        var cv = document.createElement('canvas');
        cv.width = Math.max(1, Math.round(img.width * r));
        cv.height = Math.max(1, Math.round(img.height * r));
        cv.getContext('2d').drawImage(img, 0, 0, cv.width, cv.height);
        try { cb(cv.toDataURL('image/jpeg', 0.6)); } catch (e) { cb(''); }
      };
      img.onerror = function () { cb(''); };
      img.src = String(fr.result);
    };
    fr.onerror = function () { cb(''); };
    fr.readAsDataURL(file);
  }

  document.addEventListener('click', function (e) {
    var el = e.target.closest ? e.target.closest('[data-act]') : null;
    if (!el) return;
    var act = el.getAttribute('data-act');
    var k = curDay;
    var d;

    if (act === 'day-prev') {
      if (k <= shift(todayKey(), -89)) return toast('最多回看 90 天');
      curDay = shift(k, -1);
      route();
      return;
    }
    if (act === 'day-next') {
      if (isCurToday()) return;
      curDay = shift(k, 1);
      route();
      return;
    }

    if (act === 'water') {
      d = ensureDay(k);
      var ml = +el.getAttribute('data-ml');
      d.water = clamp(Math.round(d.water + ml), 0, 20000);
      save(); route();
      return;
    }
    if (act === 'w-step') {
      d = ensureDay(k);
      var step = +el.getAttribute('data-d');
      var base = nz(d.weight) ? d.weight : (prevWeight(k) || 70);
      d.weight = clamp(round1(base + step), 20, 300);
      save(); route();
      return;
    }
    if (act === 'ex-add') return addExercise(el.getAttribute('data-t'));
    if (act === 'ex-min') {
      d = ensureDay(k);
      var i = +el.getAttribute('data-i');
      var dd = +el.getAttribute('data-d');
      if (!d.exercise[i]) return;
      d.exercise[i].m = clamp((d.exercise[i].m || 0) + dd, 0, 600);
      if (d.exercise[i].m === 0) d.exercise.splice(i, 1);
      save(); route();
      return;
    }
    if (act === 'ex-del') {
      d = ensureDay(k);
      d.exercise.splice(+el.getAttribute('data-i'), 1);
      save(); route();
      return;
    }
    if (act === 'habit-toggle') {
      d = ensureDay(k);
      var id = el.getAttribute('data-id');
      d.habits[id] = !d.habits[id];
      save(); route();
      return;
    }
    if (act === 'habit-add') return addHabit();
    if (act === 'habit-del') {
      var hid = el.getAttribute('data-id');
      if(el.dataset.confirmed!=='yes'){el.dataset.confirmed='yes'; toast('再点一次删除此习惯');return;}
      S.habits = S.habits.filter(function (x) { return x.id !== hid; });
      Object.keys(S.days).forEach(function (kk) {
        if (S.days[kk].habits) delete S.days[kk].habits[hid];
      });
      save(); route(); toast('已删除');
      return;
    }
    if (act === 'range') {
      trendRange = +el.getAttribute('data-r');
      route();
      return;
    }
    if (act === 'sex') {
      S.profile.sex = el.getAttribute('data-v');
      save(); route();
      return;
    }
    if (act === 'use-recommend') {
      var rec = latestWeight() ? Math.round(latestWeight() * 33 / 100) * 100 : 2000;
      S.profile.waterGoal = rec;
      save(); route(); toast('饮水目标改为 ' + rec + ' ml');
      return;
    }
    if (act === 'go-intake') { goTo('intake'); return; }
    if (act === 'go-me') { goTo('me'); return; }
    if (act === 'metric') { trendMetric = el.getAttribute('data-m'); route(); return; }
    if (act === 'activity') { S.profile.activity = +el.getAttribute('data-v'); save(); route(); return; }
    if (act === 'goal-mode') { S.profile.goalMode = el.getAttribute('data-v'); save(); route(); return; }
    if (act === 'bmr-mode') { S.profile.bmrMode = el.getAttribute('data-v'); save(); route(); return; }
    if (act === 'use-kcal') {
      var sk = suggestedKcal();
      if (!sk) return toast('先补上身高和体重');
      S.profile.kcalGoal = sk;
      save(); route(); toast('每日目标改为 ' + sk + ' kcal');
      return;
    }
    if (act === 'food-add') {
      addMeal(el.getAttribute('data-n'), +el.getAttribute('data-k'), '', '');
      route(); toast('已加入 ' + el.getAttribute('data-n'));
      return;
    }
    if (act === 'meal-del') {
      var mid = el.getAttribute('data-id');
      var md = ensureDay(todayKey());
      md.meals = md.meals.filter(function (m) { return m.id !== mid; });
      save(); route(); toast('已删除');
      return;
    }
    if (act === 'pick-photo') {
      var pi = $('#photoInput');
      if (pi) { pi.value = ''; pi.click(); }
      return;
    }
    if (act === 'meal-custom') { openMealSheet('', '', ''); return; }
    if (act === 'sheet-close') { closeSheet(); return; }
    if (act === 'meal-save') {
      var nmEl = $('#mealName'), kcEl = $('#mealKcal');
      var nm = nmEl ? nmEl.value.trim() : '';
      var kc = kcEl ? +kcEl.value : 0;
      if (!nm && !(kc > 0)) return toast('名称或热量填一个');
      addMeal(nm || '拍照记录', kc || 0, '', pendingPhoto);
      pendingPhoto = '';
      closeSheet(); route(); toast('已加入今日记录');
      return;
    }
    if (act === 'copy-summary') return copyText(summaryText());
    if (act === 'export') {
      var blob = new Blob([JSON.stringify(S, null, 2)], { type: 'application/json' });
      var a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = '日课备份-' + todayKey() + '.json';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 2000);
      toast('已导出备份');
      return;
    }
    if (act === 'import') {
      var f = $('#importFile');
      f.value = '';
      f.click();
      return;
    }
    if (act === 'clear-demo') {
      if (!S.demo) return toast('当前没有演示数据');
      if (!confirm('清除 30 天的演示记录？你自己添加的今天记录会保留。')) return;
      var keep = todayKey();
      var mine = S.days[keep];
      Object.keys(S.days).forEach(function (kk) { if (kk !== keep) delete S.days[kk]; });
      S.days[keep] = mine || blankDay();
      S.demo = false;
      save(); route(); toast('演示数据已清除');
      return;
    }
    if (act === 'reset') {
      if (!confirm('清空全部记录并恢复初始状态？该操作不可撤销，建议先导出备份。')) return;
      S = seed();
      save(); route(); toast('已重置');
      return;
    }
  });

  document.addEventListener('change', function (e) {
    var el = e.target;
    if (!el || !el.getAttribute) return;

    var dayField = el.getAttribute('data-day');
    if (dayField) {
      var d = ensureDay(curDay);
      var raw = el.value.trim();
      var v = raw === '' ? null : +raw;
      if (dayField === 'note') d.note = el.value;
      else if (dayField === 'weight') d.weight = (v == null || !isFinite(v)) ? null : clamp(round1(v), 20, 300);
      else if (dayField === 'sleep') d.sleep = (v == null || !isFinite(v)) ? null : clamp(round1(v), 0, 24);
      else if (dayField === 'steps') d.steps = (v == null || !isFinite(v)) ? null : clamp(Math.round(v), 0, 200000);
      else if (dayField === 'bodyFat') d.bodyFat = (v == null || !isFinite(v)) ? null : clamp(round1(v), 2, 60);
      else if (dayField === 'waist') d.waist = (v == null || !isFinite(v)) ? null : clamp(round1(v), 40, 200);
      save(); route();
      return;
    }

    var pf = el.getAttribute('data-profile');
    if (pf) {
      var raw2 = el.value.trim();
      var n = raw2 === '' ? null : +raw2;
      if (pf === 'height') S.profile.height = (n == null || !isFinite(n)) ? null : clamp(Math.round(n), 80, 250);
      if (pf === 'target') S.profile.target = (n == null || !isFinite(n)) ? null : clamp(round1(n), 30, 200);
      if (pf === 'waterGoal') S.profile.waterGoal = (n == null || !isFinite(n)) ? 2000 : clamp(Math.round(n), 500, 6000);
      if (pf === 'age') S.profile.age = (n == null || !isFinite(n)) ? 28 : clamp(Math.round(n), 12, 100);
      if (pf === 'kcalGoal') S.profile.kcalGoal = (n == null || !isFinite(n)) ? 2000 : clamp(Math.round(n), 800, 6000);
      save(); route();
      return;
    }

    if (el.id === 'photoInput' && el.files && el.files[0]) {
      compressImage(el.files[0], function (data) {
        if (!data) return toast('图片读取失败');
        openMealSheet(data, '', '');
      });
      return;
    }

    if (el.id === 'importFile' && el.files && el.files[0]) {
      var reader = new FileReader();
      reader.onload = function () {
        try {
          var o = JSON.parse(String(reader.result));
          if (!o || !o.days || !o.profile) throw new Error('格式不符');
          if (!confirm('导入将覆盖当前全部数据，继续？')) return;
          S = o;
          if (!Array.isArray(S.habits)) S.habits = [];
          S.demo = false;
          save(); route(); toast('导入成功');
        } catch (err) { toast('文件格式不对，需要日课导出的 JSON'); }
      };
      reader.readAsText(el.files[0]);
    }
  });

  document.addEventListener('input', function (e) {
    var el = e.target;
    if (el && el.id === 'foodQ') {
      var q = el.value.trim().toLowerCase();
      $$('.food-row').forEach(function (r) {
        var nm2 = r.getAttribute('data-name') || '';
        r.hidden = q !== '' && nm2.indexOf(q) < 0;
      });
      return;
    }
    if (el && el.getAttribute && el.getAttribute('data-day') === 'note') {
      var d = ensureDay(curDay);
      d.note = el.value;
      save();
    }
  });

  document.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && e.target && e.target.id === 'habitName') {
      e.preventDefault();
      addHabit();
    }
  });

  window.addEventListener('hashchange', route);

  /* ---------------- 启动 ---------------- */
  S = load();
  route();
})();
