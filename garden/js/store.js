const demoStorage={data:new Map(),getItem(k){return this.data.get(k)??null},setItem(k,v){this.data.set(k,String(v))},removeItem(k){this.data.delete(k)}};
/* =========================================================
   微习惯花园 · 状态与数据逻辑
   ========================================================= */

const Store = (function () {
  const KEY = 'micro-habit-garden-v1';
  let memStore = null;

  /* ---------- 日期工具 ---------- */
  const pad = n => String(n).padStart(2, '0');
  const dateKey = (d = new Date()) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const timeKey = (d = new Date()) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  const toMin = t => { const [h, m] = String(t).split(':').map(Number); return (h || 0) * 60 + (m || 0); };
  const fromMin = m => `${pad(Math.floor(m / 60) % 24)}:${pad(m % 60)}`;
  const addDays = (key, n) => {
    const [y, m, d] = key.split('-').map(Number);
    const dt = new Date(y, m - 1, d);
    dt.setDate(dt.getDate() + n);
    return dateKey(dt);
  };
  const weekdayCN = key => ['日', '一', '二', '三', '四', '五', '六'][new Date(key.replace(/-/g, '/')).getDay()];

  /* ---------- 默认状态 ---------- */
  function defaultState() {
    const now = new Date();
    return {
      v: 1,
      points: 100,
      earned: 100,
      habits: [
        { id: 'h_' + Date.now() + '_a', name: '早起', emoji: '⏰', target: '07:00', records: {} },
        { id: 'h_' + Date.now() + '_b', name: '读书 20 分钟', emoji: '📖', target: '21:30', records: {} },
        { id: 'h_' + Date.now() + '_c', name: '出门走走', emoji: '🚶', target: '18:30', records: {} }
      ],
      owned: [...DEFAULT_OWNED],
      garden: { phase: phaseOf(now), autoTime: true, pos: defaultPos() },
      room: { lampOn: true, lampAuto: true, curtainClosed: false, pos: {} },
      novel: { site: 'qidian' },
      flags: { welcome: false, drawerDate: '', wishes: 0 },
      counters: { checkins: 0, pets: 0, waters: 0, strings: 0 }
    };
  }

  /* ---------- 读写 ---------- */
  let S = null;

  function load() {
    try {
      const raw = demoStorage.getItem(KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        S = Object.assign(defaultState(), parsed);
        S.garden = Object.assign({ phase: null, autoTime: true, pos: null }, parsed.garden);
        S.garden.pos = Object.assign(defaultPos(), S.garden.pos || {});
        // 兼容旧存档里的 night 布尔值
        if (!S.garden.phase) S.garden.phase = parsed.garden && parsed.garden.night ? 'night' : phaseOf(new Date());
        if (S.garden.autoTime !== false) S.garden.autoTime = true;
        S.room = Object.assign({ lampOn: true, lampAuto: true, curtainClosed: false, pos: {} }, parsed.room);
        S.room.pos = parsed.room && parsed.room.pos ? parsed.room.pos : {};
        S.novel = Object.assign({ site: 'qidian' }, parsed.novel);
        S.flags = Object.assign({ welcome: false, drawerDate: '', wishes: 0 }, parsed.flags);
        S.counters = Object.assign({ checkins: 0, pets: 0, waters: 0, strings: 0 }, parsed.counters);
        if (!Array.isArray(S.habits)) S.habits = defaultState().habits;
        if (!Array.isArray(S.owned)) S.owned = [...DEFAULT_OWNED];
        return;
      }
    } catch (e) {
      console.warn('[花园] 读取本地数据失败，使用新存档', e);
    }
    S = defaultState();
    save();
  }

  function save() {
    try { demoStorage.setItem(KEY, JSON.stringify(S)); }
    catch (e) { memStore = JSON.stringify(S); }
  }

  /* ---------- 时间 ---------- */
  function syncTime() {
    if (!S.garden.autoTime) return false;
    const p = phaseOf(new Date());
    if (S.garden.phase === p) return false;
    S.garden.phase = p;
    if (S.room.lampAuto !== false) {
      S.room.lampOn = (p === 'night' || p === 'dusk');
    }
    save();
    return true;
  }

  function setPhase(p) {
    S.garden.phase = p;
    S.garden.autoTime = false;
    save();
  }

  function setAutoTime(on) {
    S.garden.autoTime = !!on;
    if (on) {
      S.garden.phase = phaseOf(new Date());
      if (S.room.lampAuto !== false) S.room.lampOn = (S.garden.phase === 'night' || S.garden.phase === 'dusk');
    }
    save();
  }

  /* ---------- 花园摆放 ---------- */
  function defaultPos() {
    const out = {};
    Object.keys(GARDEN_ITEMS).forEach(id => {
      out[id] = [GARDEN_ITEMS[id].x, GARDEN_ITEMS[id].y];
    });
    return out;
  }

  function posOf(id) {
    const d = GARDEN_ITEMS[id];
    const p = S.garden.pos ? S.garden.pos[id] : null;
    if (Array.isArray(p) && p.length === 2) return [p[0], p[1]];
    return d ? [d.x, d.y] : [0, 0];
  }

  function setPos(id, x, y) {
    if (!S.garden.pos) S.garden.pos = defaultPos();
    S.garden.pos[id] = [Math.round(x), Math.round(y)];
    save();
  }

  function resetLayout() {
    S.garden.pos = defaultPos();
    save();
  }

  /* ---------- 房间摆放（存偏移量） ---------- */
  function roomPosOf(id) {
    const p = S.room.pos ? S.room.pos[id] : null;
    return Array.isArray(p) && p.length === 2 ? [p[0], p[1]] : [0, 0];
  }

  function setRoomPos(id, dx, dy) {
    if (!S.room.pos) S.room.pos = {};
    S.room.pos[id] = [Math.round(dx), Math.round(dy)];
    save();
  }

  function resetRoomLayout() {
    S.room.pos = {};
    save();
  }

  /* ---------- 积分 ---------- */
  function addPoints(n, silent) {
    if (!n) return;
    S.points += n;
    if (n > 0) S.earned += n;
    if (S.points < 0) S.points = 0;
    save();
    if (!silent && window.UI) UI.refreshPoints(true);
  }

  function spend(n) {
    if (S.points < n) return false;
    S.points -= n;
    save();
    if (window.UI) UI.refreshPoints(true);
    return true;
  }

  /* ---------- 打卡判定 ---------- */
  function evaluate(timeStr, targetStr) {
    const diff = toMin(timeStr) - toMin(targetStr);
    const tier = TIERS.find(t => diff <= t.max) || TIERS[TIERS.length - 1];
    return { diff, tier, points: tier.pts, timeStr };
  }

  /* 连续天数（截至 dateKey 的前一天往前数） */
  function streakBefore(habit, key) {
    let n = 0;
    let cur = addDays(key, -1);
    while (habit.records[cur]) { n++; cur = addDays(cur, -1); }
    return n;
  }

  function streakNow(habit) {
    const t = dateKey();
    let n = 0, cur = habit.records[t] ? t : addDays(t, -1);
    while (habit.records[cur]) { n++; cur = addDays(cur, -1); }
    return n;
  }

  function bonusFor(streak) {
    if (streak >= 14) return 6;
    if (streak >= 7) return 4;
    if (streak >= 3) return 2;
    return 0;
  }

  /* ---------- 打卡 ---------- */
  function checkIn(habitId, timeStr) {
    const habit = S.habits.find(h => h.id === habitId);
    if (!habit) return null;
    const key = dateKey();
    if (habit.records[key]) return { already: true, record: habit.records[key] };

    const res = evaluate(timeStr, habit.target);
    const streak = streakBefore(habit, key);
    const bonus = bonusFor(streak);
    const total = res.points + bonus;

    habit.records[key] = {
      time: timeStr,
      tier: res.tier.key,
      pts: res.points,
      bonus,
      total,
      ts: Date.now()
    };
    S.counters.checkins++;
    addPoints(total, true);
    save();
    return { record: habit.records[key], diff: res.diff, tier: res.tier, bonus, total, streak };
  }

  function undoCheckIn(habitId) {
    const habit = S.habits.find(h => h.id === habitId);
    if (!habit) return false;
    const key = dateKey();
    const rec = habit.records[key];
    if (!rec) return false;
    addPoints(-rec.total, true);
    delete habit.records[key];
    S.counters.checkins = Math.max(0, S.counters.checkins - 1);
    save();
    return true;
  }

  /* ---------- 习惯增删改 ---------- */
  function addHabit({ name, emoji, target }) {
    const habit = {
      id: 'h_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6),
      name: name.trim() || '新习惯',
      emoji: emoji || '🌱',
      target: target || '08:00',
      records: {}
    };
    S.habits.push(habit);
    save();
    return habit;
  }

  function updateHabit(id, patch) {
    const h = S.habits.find(x => x.id === id);
    if (!h) return;
    Object.assign(h, patch);
    save();
  }

  function removeHabit(id) {
    S.habits = S.habits.filter(h => h.id !== id);
    save();
  }

  /* ---------- 装饰 ---------- */
  const isOwned = id => S.owned.includes(id);

  function buy(item) {
    if (isOwned(item.id)) return { ok: false, reason: 'owned' };
    if (S.points < item.price) return { ok: false, reason: 'poor' };
    S.points -= item.price;
    S.owned.push(item.id);
    save();
    return { ok: true };
  }

  /* ---------- 统计 ---------- */
  function totalCheckins() {
    return S.habits.reduce((sum, h) => sum + Object.keys(h.records).length, 0);
  }

  function todayRecords() {
    const k = dateKey();
    return S.habits.map(h => ({ habit: h, record: h.records[k] || null }));
  }

  function todayPoints() {
    const k = dateKey();
    return S.habits.reduce((s, h) => s + (h.records[k] ? h.records[k].total : 0), 0);
  }

  function bestStreak() {
    return S.habits.reduce((m, h) => Math.max(m, streakNow(h)), 0);
  }

  function levelInfo() {
    const names = ['初芽', '嫩叶', '小花', '繁花', '绿荫', '小森林', '四季花园'];
    const lv = Math.min(names.length, Math.floor(S.earned / 260) + 1);
    const cur = S.earned % 260;
    return { lv, name: names[lv - 1], next: 260 - cur, pct: Math.round((cur / 260) * 100) };
  }

  function weekOf(habit, days = 7) {
    const out = [];
    const t = dateKey();
    for (let i = days - 1; i >= 0; i--) {
      const k = addDays(t, -i);
      out.push({ key: k, wd: weekdayCN(k), rec: habit.records[k] || null, isToday: i === 0 });
    }
    return out;
  }

  function reset() {
    try { demoStorage.removeItem(KEY); } catch (e) {}
    S = defaultState();
    save();
  }

  return {
    load, save, defaultState,
    get state() { return S; },
    dateKey, timeKey, toMin, fromMin, addDays, weekdayCN, pad,
    addPoints, spend, evaluate, checkIn, undoCheckIn, streakNow, streakBefore, bonusFor,
    posOf, setPos, resetLayout, defaultPos, syncTime, setPhase, setAutoTime,
    roomPosOf, setRoomPos, resetRoomLayout,
    addHabit, updateHabit, removeHabit, isOwned, buy,
    totalCheckins, todayRecords, todayPoints, bestStreak, levelInfo, weekOf, reset
  };
})();
