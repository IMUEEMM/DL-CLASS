/* =========================================================
   微习惯花园 · 界面渲染与交互
   ========================================================= */

const UI = (function () {
  const $ = sel => document.querySelector(sel);
  const $$ = sel => Array.from(document.querySelectorAll(sel));
  const pick = arr => arr[Math.floor(Math.random() * arr.length)];
  const tierByKey = k => TIERS.find(t => t.key === k) || TIERS[2];

  let toastTimer = null;

  /* ================= toast ================= */
  function toast(msg, type) {
    const area = $('#toastArea');
    if (!area) return;
    const el = document.createElement('div');
    el.className = 'toast' + (type ? ' ' + type : '');
    el.textContent = msg;
    area.appendChild(el);
    while (area.children.length > 3) area.firstChild.remove();
    setTimeout(() => {
      el.classList.add('out');
      setTimeout(() => el.remove(), 320);
    }, 2600);
  }

  /* ================= 弹窗 ================= */
  function closeModal() {
    const root = $('#modalRoot');
    root.classList.remove('open');
    root.innerHTML = '';
  }

  function modal({ title, sub, body, actions, onMount }) {
    const root = $('#modalRoot');
    root.innerHTML = `
      <div class="modal-mask" data-close="1"></div>
      <div class="modal" role="dialog" aria-modal="true">
        <button class="modal-close" data-close="1" aria-label="关闭">✕</button>
        ${title ? `<h3>${title}</h3>` : ''}
        ${sub ? `<p class="sub">${sub}</p>` : ''}
        <div class="modal-body">${body || ''}</div>
        <div class="modal-actions">${actions || ''}</div>
      </div>`;
    root.classList.add('open');
    root.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', closeModal));
    if (onMount) onMount(root.querySelector('.modal'));
    return root.querySelector('.modal');
  }

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeModal();
  });

  /* ================= 积分 ================= */
  function refreshPoints(bump) {
    const v = Store.state.points;
    $('#pointsVal').textContent = v;
    $('#shopPoints').textContent = v;
    const pill = $('#pointsPill');
    if (bump) {
      pill.classList.add('bump');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => pill.classList.remove('bump'), 320);
    }
    renderShop();
    renderStats();
    renderToday();
    renderHabits();
  }

  /* ================= 现实时间 ================= */
  function updateTimeChip() {
    const st = Store.state;
    const now = new Date();
    const hh = String(now.getHours()).padStart(2, '0');
    const mm = String(now.getMinutes()).padStart(2, '0');
    const meta = phaseMeta(st.garden.phase);
    document.querySelectorAll('.time-chip').forEach(c => {
      c.querySelector('.chip-icon').textContent = meta.icon;
      c.querySelector('.chip-text').textContent = st.garden.autoTime
        ? `${hh}:${mm} · ${meta.name}`
        : `${meta.name}`;
      c.querySelector('.chip-mode').textContent = st.garden.autoTime ? '跟随现实' : '手动';
      c.title = `现在 ${hh}:${mm}，点一下可以切换 跟随现实 / 手动`;
      c.classList.toggle('manual', !st.garden.autoTime);
    });

    // 墙上的挂钟跟着真实时间走
    const hh2 = now.getHours() % 12;
    const mm2 = now.getMinutes() + now.getSeconds() / 60;
    const hHand = document.querySelector('.clock-hand-h');
    const mHand = document.querySelector('.clock-hand-m');
    if (hHand) hHand.setAttribute('transform', `rotate(${(hh2 + mm2 / 60) * 30})`);
    if (mHand) mHand.setAttribute('transform', `rotate(${mm2 * 6})`);
  }

  function bindTime() {
    document.querySelectorAll('.time-chip').forEach(c => {
      c.addEventListener('click', () => {
        const backToAuto = !Store.state.garden.autoTime;
        Store.setAutoTime(backToAuto);
        Scene.refresh();
        updateTimeChip();
        toast(backToAuto ? '时间已恢复跟随现实' : '时间固定在这一段，点标签可恢复');
      });
    });

    setInterval(() => {
      if (Store.syncTime()) Scene.refresh();
      updateTimeChip();
    }, 15000);

    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) {
        if (Store.syncTime()) Scene.refresh();
        updateTimeChip();
      }
    });
  }

  /* ================= 今日打卡列表 ================= */
  function renderToday() {
    const list = $('#todayList');
    const rows = Store.todayRecords();

    $('#todayDate').textContent = `${
      new Date().getMonth() + 1
    }月${new Date().getDate()}日 · 周${Store.weekdayCN(Store.dateKey())}`;

    if (!rows.length) {
      list.innerHTML = `<div class="empty-tip">还没有习惯<br>去「习惯」页添加第一个吧 🌱</div>`;
      $('#todayPoints').textContent = '+0';
      return;
    }

    list.innerHTML = rows.map(({ habit, record }) => {
      let chip = `<span class="status-chip">未打卡</span>`;
      if (record) {
        const t = tierByKey(record.tier);
        chip = `<span class="status-chip ${t.chip}">${t.name} +${record.total}</span>`;
      }
      return `
        <div class="habit-row" data-habit="${habit.id}">
          <div class="habit-emoji">${habit.emoji}</div>
          <div class="habit-main">
            <div class="habit-name">${escapeHtml(habit.name)}</div>
            <div class="habit-meta">目标 ${habit.target}<span class="dot"></span>${chip}</div>
          </div>
          ${record
            ? `<button class="chk-btn done" data-act="detail">已打卡</button>`
            : `<button class="chk-btn" data-act="checkin">打卡</button>`}
        </div>`;
    }).join('');

    $('#todayPoints').textContent = '+' + Store.todayPoints();
  }

  /* ================= 花园/房间数据卡 ================= */
  function renderStats() {
    const g = $('#gardenStats');
    if (g) {
      const lv = Store.levelInfo();
      g.innerHTML = `
        <div class="stat"><b>${Store.totalCheckins()}</b><span>累计打卡</span></div>
        <div class="stat"><b>${Store.bestStreak()} 天</b><span>最长连续</span></div>
        <div class="stat"><b>${Store.state.owned.length}</b><span>已解锁装饰</span></div>
        <div class="stat"><b>Lv.${lv.lv} ${lv.name}</b><span>再 ${lv.next} 积分升级</span></div>`;
    }
    renderRoomStats();
    renderHotspots();
  }

  function renderRoomStats() {
    const r = $('#roomStats');
    if (!r) return;
    const c = Store.state.counters;
    r.innerHTML = `
      <div class="stat"><b>${c.pets}</b><span>摸猫次数</span></div>
      <div class="stat"><b>${c.waters}</b><span>浇水次数</span></div>
      <div class="stat"><b>${c.strings}</b><span>弹了两下</span></div>
      <div class="stat"><b>${Store.state.flags.wishes || 0}</b><span>许愿次数</span></div>`;
  }

  const HOTSPOTS = [
    { id: 'bookshelf', label: '📚 书架 → 小说' },
    { id: 'lamp', label: '💡 台灯' },
    { id: 'window', label: '🪟 窗帘' },
    { id: 'cat', label: '🐱 猫' },
    { id: 'plant', label: '🪴 绿植' },
    { id: 'record', label: '🎵 唱片机' },
    { id: 'guitar', label: '🎸 吉他' },
    { id: 'poster', label: '🖼️ 海报' },
    { id: 'rug', label: '🧶 地毯' },
    { id: 'drawer', label: '🗄️ 抽屉' },
    { id: 'wallclock', label: '🕰️ 挂钟' },
    { id: 'floorlamp', label: '🛋️ 落地灯' },
    { id: 'candle', label: '🕯️ 蜡烛' },
    { id: 'globe', label: '🌍 地球仪' },
    { id: 'cushion', label: '🟤 蒲团' },
    { id: 'cattree', label: '🐾 猫爬架' },
    { id: 'dog', label: '🐕 柴犬' },
    { id: 'rabbit', label: '🐰 灰兔' }
  ];

  function renderHotspots() {
    const box = $('#hotspotList');
    if (!box) return;
    box.innerHTML = HOTSPOTS.map(h => {
      const owned = h.id === 'drawer' ? Store.isOwned('desk') : Store.isOwned(h.id);
      return `<button class="hotspot" data-spot="${h.id}" ${owned ? '' : 'style="opacity:.45"'}>${h.label}</button>`;
    }).join('');
  }

  /* ================= 习惯页 ================= */
  function renderRules() {
    const grid = $('#ruleGrid');
    if (!grid) return;
    const ranges = ['早于目标 60 分钟以上', '提前 15 分钟以上', '±5 分钟以内', '晚 6–20 分钟', '晚 21–45 分钟', '晚 45 分钟以上'];
    grid.innerHTML = TIERS.map((t, i) => `
      <div class="rule-item">
        <div class="rng">${ranges[i]}</div>
        <div class="nm">${t.name}</div>
        <div class="pt">+${t.pts} 积分</div>
      </div>`).join('');
  }

  function renderHabits() {
    const grid = $('#habitGrid');
    if (!grid) return;
    const habits = Store.state.habits;

    if (!habits.length) {
      grid.innerHTML = `<div class="card empty-tip" style="grid-column:1/-1">还没有习惯。点右上角「＋ 新增习惯」开始种第一颗种子。</div>`;
      return;
    }

    grid.innerHTML = habits.map(h => {
      const week = Store.weekOf(h);
      const streak = Store.streakNow(h);
      const total = Object.keys(h.records).length;
      const cells = week.map(d => {
        let cls = 'miss', txt = '·';
        if (d.rec) {
          const t = tierByKey(d.rec.tier);
          cls = t.chip === 'early' ? 'early' : t.chip === 'ontime' ? 'ontime' : 'late';
          txt = t.chip === 'early' ? '早' : t.chip === 'ontime' ? '准' : '迟';
        }
        return `<div class="day ${cls} ${d.isToday ? 'today' : ''}"><div class="cell">${txt}</div>${d.wd}</div>`;
      }).join('');

      return `
        <div class="habit-card" data-habit="${h.id}">
          <div class="habit-card-top">
            <div class="habit-emoji">${h.emoji}</div>
            <div>
              <h3>${escapeHtml(h.name)}</h3>
              <div class="tgt">目标 ${h.target} · 连续 ${streak} 天 · 共 ${total} 次</div>
            </div>
          </div>
          <div class="week">${cells}</div>
          <div class="habit-actions">
            <button class="mini-btn ${h.records[Store.dateKey()] ? 'done' : ''}" data-act="checkin">${h.records[Store.dateKey()] ? '已打卡' : '打卡'}</button>
            <button class="mini-btn" data-act="edit">编辑</button>
            <button class="mini-btn" data-act="history">记录</button>
          </div>
        </div>`;
    }).join('');
  }

  /* ================= 打卡弹窗 ================= */
  function openCheckIn(habitId) {
    const habit = Store.state.habits.find(h => h.id === habitId);
    if (!habit) return;
    const today = Store.dateKey();
    if (habit.records[today]) return openRecordDetail(habitId);

    const nowTime = Store.timeKey();
    const streak = Store.streakBefore(habit, today);
    const bonus = Store.bonusFor(streak);

    const body = `
      <div class="field">
        <label>习惯</label>
        <div style="display:flex;align-items:center;gap:10px;font-size:14px;font-weight:600">
          <span style="font-size:20px">${habit.emoji}</span>${escapeHtml(habit.name)}
          <span class="muted" style="font-weight:400">目标 ${habit.target}</span>
        </div>
      </div>
      <div class="field">
        <label>打卡时间</label>
        <div style="display:flex;gap:8px">
          <input class="input" type="time" id="ciTime" value="${nowTime}">
          <button class="btn btn-ghost" id="ciNow" style="white-space:nowrap">用现在</button>
        </div>
      </div>
      <div class="preview-box">
        <div class="big" id="ciPts">+0</div>
        <div class="lbl" id="ciLbl">积分</div>
        <div class="st" id="ciSt"></div>
        ${bonus ? `<div class="lbl" style="margin-top:6px">含连续 ${streak} 天奖励 +${bonus}</div>` : ''}
      </div>`;

    const actions = `
      <button class="btn btn-ghost" data-close="1">取消</button>
      <button class="btn btn-primary" id="ciOk">确认打卡</button>`;

    modal({
      title: '打卡',
      sub: '按打卡时间与目标时间的差值给积分',
      body, actions,
      onMount(m) {
        const input = m.querySelector('#ciTime');
        const preview = () => {
          const res = Store.evaluate(input.value || nowTime, habit.target);
          const d = res.diff;
          m.querySelector('#ciPts').textContent = '+' + (res.points + bonus);
          m.querySelector('#ciLbl').textContent =
            d === 0 ? '正好准时' : d < 0 ? `比目标早 ${Math.abs(d)} 分钟` : `比目标晚 ${d} 分钟`;
          const st = m.querySelector('#ciSt');
          st.textContent = `${res.tier.name} · ${res.tier.hint}`;
          st.style.color = res.tier.chip === 'early' ? '#4c88b5' : res.tier.chip === 'ontime' ? '#4f8342' : '#c96a52';
        };
        input.addEventListener('input', preview);
        preview();
        m.querySelector('#ciNow').addEventListener('click', () => {
          input.value = Store.timeKey();
          preview();
        });
        m.querySelector('#ciOk').addEventListener('click', () => {
          const res = Store.checkIn(habit.id, input.value || nowTime);
          closeModal();
          if (res && !res.already) {
            toast(`打卡成功 ${res.tier.name} +${res.total} 积分`);
            const sceneEl = document.querySelector('#view-garden.is-active #gardenScene');
            if (sceneEl) Scene.fxAt({ clientX: 0, clientY: 0, currentTarget: sceneEl }, '✦');
            checkMilestone();
          }
          refreshPoints(true);
        });
      }
    });
  }

  function openRecordDetail(habitId) {
    const habit = Store.state.habits.find(h => h.id === habitId);
    if (!habit) return;
    const rec = habit.records[Store.dateKey()];
    if (!rec) return openCheckIn(habitId);
    const t = tierByKey(rec.tier);
    modal({
      title: '今天已经打过卡了',
      sub: `${habit.emoji} ${escapeHtml(habit.name)}`,
      body: `
        <div class="preview-box">
          <div class="big">+${rec.total}</div>
          <div class="lbl">${rec.time} 打卡 · ${t.name}${rec.bonus ? ` · 含连续奖励 +${rec.bonus}` : ''}</div>
          <div class="st" style="color:var(--ink-2)">${t.hint}</div>
        </div>`,
      actions: `
        <button class="btn btn-danger" id="ciUndo">撤销打卡</button>
        <button class="btn btn-primary" data-close="1">好</button>`,
      onMount(m) {
        m.querySelector('#ciUndo').addEventListener('click', () => {
          Store.undoCheckIn(habit.id);
          closeModal();
          toast('已撤销，积分也退回去了');
          refreshPoints(true);
        });
      }
    });
  }

  /* ================= 习惯表单 ================= */
  function openHabitForm(habit) {
    const isEdit = !!habit;
    const data = habit || { name: '', emoji: '🌱', target: '08:00' };
    let emoji = data.emoji;

    const body = `
      <div class="field">
        <label>习惯名称</label>
        <input class="input" id="hfName" maxlength="12" placeholder="比如：早起、读书、拉伸" value="${escapeHtml(data.name)}">
      </div>
      <div class="field">
        <label>图标</label>
        <div class="emoji-picker" id="hfEmoji">
          ${HABIT_EMOJIS.map(e => `<button class="emoji-opt ${e === emoji ? 'sel' : ''}" data-emoji="${e}">${e}</button>`).join('')}
        </div>
      </div>
      <div class="field">
        <label>目标时间</label>
        <input class="input" type="time" id="hfTime" value="${data.target}">
      </div>`;

    const actions = isEdit
      ? `<button class="btn btn-danger" id="hfDel">删除</button><button class="btn btn-primary" id="hfSave">保存</button>`
      : `<button class="btn btn-ghost" data-close="1">取消</button><button class="btn btn-primary" id="hfSave">创建</button>`;

    modal({
      title: isEdit ? '编辑习惯' : '新增习惯',
      sub: '给它一个名字、一个图标，和一个你想守住的时间',
      body, actions,
      onMount(m) {
        m.querySelectorAll('.emoji-opt').forEach(b => {
          b.addEventListener('click', () => {
            emoji = b.dataset.emoji;
            m.querySelectorAll('.emoji-opt').forEach(x => x.classList.remove('sel'));
            b.classList.add('sel');
          });
        });

        m.querySelector('#hfSave').addEventListener('click', () => {
          const name = m.querySelector('#hfName').value.trim();
          const time = m.querySelector('#hfTime').value || '08:00';
          if (!name) { toast('先给习惯起个名字吧'); return; }
          if (isEdit) {
            Store.updateHabit(habit.id, { name, emoji, target: time });
            toast('已保存');
          } else {
            Store.addHabit({ name, emoji, target: time });
            toast(`「${name}」已种下 🌱`);
          }
          closeModal();
          refreshPoints();
        });

        const del = m.querySelector('#hfDel');
        if (del) del.addEventListener('click', () => {
          const count = Object.keys(habit.records).length;
          modal({
            title: '删除这个习惯？',
            sub: `「${escapeHtml(habit.name)}」和它的 ${count} 条打卡记录都会一起消失，没法恢复。`,
            body: '',
            actions: `<button class="btn btn-ghost" data-close="1">再想想</button>
                      <button class="btn btn-danger" id="hfDelOk">删除</button>`,
            onMount(mm) {
              mm.querySelector('#hfDelOk').addEventListener('click', () => {
                Store.removeHabit(habit.id);
                closeModal();
                toast('习惯已删除');
                refreshPoints();
              });
            }
          });
        });
      }
    });
  }

  /* ================= 历史记录 ================= */
  function openHistory(habitId) {
    const habit = Store.state.habits.find(h => h.id === habitId);
    if (!habit) return;
    const keys = Object.keys(habit.records).sort().reverse().slice(0, 30);
    const rows = keys.map(k => {
      const r = habit.records[k];
      const t = tierByKey(r.tier);
      return `<div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px dashed var(--line)">
        <span style="font-size:12.5px;color:var(--ink-2)">${k} 周${Store.weekdayCN(k)} · ${r.time}</span>
        <span style="font-size:12.5px;font-weight:600;color:${t.chip === 'late' ? '#c96a52' : 'var(--green-d)'}">${t.name} +${r.total}</span>
      </div>`;
    }).join('') || `<div class="empty-tip">还没有记录</div>`;

    modal({
      title: `${habit.emoji} ${escapeHtml(habit.name)}`,
      sub: `最近 ${keys.length} 次打卡记录`,
      body: rows,
      actions: `<button class="btn btn-primary" data-close="1">关闭</button>`
    });
  }

  /* ================= 商店 ================= */
  let shopFilter = 'all';
  const thumbCache = new Map();

  /* 把场景里真实的物件克隆出来做缩略图 */
  function ensureMeasureLayer() {
    let layer = document.getElementById('measureLayer');
    if (!layer) {
      layer = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      layer.setAttribute('id', 'measureLayer');
      layer.setAttribute('style', 'position:fixed;left:-9999px;top:0;width:400px;height:400px;visibility:hidden;pointer-events:none');
      document.body.appendChild(layer);
    }
    return layer;
  }

  function buildThumbs() {
    const layer = ensureMeasureLayer();
    const defsIndex = new Map();
    document.querySelectorAll('#gardenSvg defs > *, #roomSvg defs > *').forEach(el => {
      if (el.id) defsIndex.set(el.id, el.outerHTML);
    });

    ITEMS.forEach(item => {
      const src = document.querySelector(`#gardenScene [data-item="${item.id}"], #roomScene [data-item="${item.id}"]`);
      if (!src) return;
      const clone = src.cloneNode(true);
      clone.removeAttribute('transform');
      clone.style.transform = '';        // 宠物是内联 CSS 位移，克隆时要清掉
      clone.style.transition = '';
      clone.style.willChange = '';
      clone.classList.remove('locked');
      clone.classList.remove('dragging');
      layer.appendChild(clone);
      let bb = null;
      try { bb = clone.getBBox(); } catch (e) { bb = null; }
      layer.removeChild(clone);
      if (!bb || !bb.width || !bb.height) return;
      const side = Math.max(bb.width, bb.height) * 1.12;
      const cx = bb.x + bb.width / 2, cy = bb.y + bb.height / 2;
      const vb = [cx - side / 2, cy - side / 2, side, side].map(n => n.toFixed(1)).join(' ');
      // 跨 <svg> 引用 pattern 会失效，把用到的 defs 内联进来并改名
      let markup = new XMLSerializer().serializeToString(clone);
      const refs = new Set([...markup.matchAll(/url\(#([\w-]+)\)/g)].map(m => m[1]));
      const defsParts = [];
      refs.forEach(id => {
        const def = defsIndex.get(id);
        if (!def) return;
        defsParts.push(def.replace(`id="${id}"`, `id="t_${id}"`));
        markup = markup.split(`url(#${id})`).join(`url(#t_${id})`);
      });
      const defs = defsParts.length ? `<defs>${defsParts.join('')}</defs>` : '';
      thumbCache.set(item.id, `<svg class="thumb-svg" viewBox="${vb}" preserveAspectRatio="xMidYMid meet">${defs}${markup}</svg>`);
    });
  }

  function renderShop() {
    const grid = $('#shopGrid');
    if (!grid) return;
    const items = ITEMS.filter(i => shopFilter === 'all' || i.cat === shopFilter);

    grid.innerHTML = items.map(i => {
      const owned = Store.isOwned(i.id);
      const poor = Store.state.points < i.price;
      let btn;
      if (owned) btn = `<button class="shop-buy owned" disabled>已拥有</button>`;
      else if (poor) btn = `<button class="shop-buy" data-buy="${i.id}" disabled>还差 ${i.price - Store.state.points}</button>`;
      else btn = `<button class="shop-buy" data-buy="${i.id}"><span class="price">${i.price}</span> 购买</button>`;

      return `
        <div class="shop-item">
          <div class="shop-thumb ${(i.zone || i.cat) === 'room' ? 'room-thumb' : ''}">${thumbCache.get(i.id) || `<span class="thumb-emoji">${i.emoji}</span>`}</div>
          <h4>${i.name}${i.cat === 'pet' ? `<span class="zone-tag">${(i.zone || 'room') === 'garden' ? '室外' : '室内'}</span>` : ''}</h4>
          <p class="desc">${i.desc}</p>
          ${btn}
        </div>`;
    }).join('');
  }

  function buyItem(id) {
    const item = ITEMS.find(i => i.id === id);
    if (!item) return;
    const res = Store.buy(item);
    if (!res.ok) {
      toast(res.reason === 'poor' ? '积分还不够，再去打几次卡吧' : '你已经拥有它了');
      return;
    }
    const zone = item.zone || (item.cat === 'room' ? 'room' : 'garden');
    toast(`${item.emoji} ${item.name} 已放进${zone === 'garden' ? '花园' : '房间'}`);
    refreshPoints(true);
    Scene.refresh();
    const el = document.querySelector(`.scene .obj[data-item="${id}"]`);
    if (el) {
      el.classList.add('pop');
      setTimeout(() => el.classList.remove('pop'), 600);
    }
  }

  /* ================= 小说网站 ================= */
  function openNovelPicker() {
    let cur = Store.state.novel.site;
    const cards = () => NOVEL_SITES.map(s => `
      <div class="site-card ${s.id === cur ? 'is-default' : ''}" data-site="${s.id}">
        <div class="site-logo" style="background:${s.color}">${s.short}</div>
        <div class="site-info">
          <b>${s.name}${s.id === cur ? ' <span class="star">★ 默认</span>' : ''}</b>
          <span>${s.desc}</span>
        </div>
        <button class="site-star ${s.id === cur ? 'on' : ''}" data-star="${s.id}"
          title="${s.id === cur ? '当前默认' : '设为默认'}">${s.id === cur ? '★' : '☆'}</button>
        <div class="site-go">打开 ↗</div>
      </div>`).join('');

    modal({
      title: '📚 从书架上抽一本书',
      sub: '三个地方，随便挑',
      body: `<div class="site-list" id="siteList">${cards()}</div>
             <p class="muted" style="margin-top:12px;text-align:center">点卡片直接打开网站；点 ☆ 可以设为默认</p>`,
      actions: `<button class="btn btn-ghost" data-close="1">就在房间里待着</button>`,
      onMount(m) {
        const list = m.querySelector('#siteList');
        list.addEventListener('click', e => {
          const star = e.target.closest('[data-star]');
          if (star) {
            e.stopPropagation();
            Store.state.novel.site = star.dataset.star;
            cur = star.dataset.star;
            Store.save();
            const s = NOVEL_SITES.find(x => x.id === star.dataset.star);
            list.innerHTML = cards();
            toast(`默认改成 ${s.name}`);
            return;
          }
          const card = e.target.closest('.site-card');
          if (!card) return;
          const s = NOVEL_SITES.find(x => x.id === card.dataset.site);
          Store.state.novel.site = s.id;
          Store.save();
          window.open(s.url, '_blank', 'noopener');
          toast(`去 ${s.name} 逛逛`);
          closeModal();
        });
      }
    });
  }

  /* ================= 便签 / 许愿 ================= */
  function openNote(title, text, quote) {
    modal({
      title,
      sub: '',
      body: `<p style="font-size:13.5px;line-height:2;color:var(--ink-2)">${text}</p>
             ${quote ? `<div style="margin-top:14px;padding:14px;border-radius:14px;background:#fff;border:1px dashed var(--line);font-size:13px;color:var(--ink)">「${quote}」</div>` : ''}`,
      actions: `<button class="btn btn-primary" data-close="1">收起</button>`
    });
  }

  function openWish() {
    modal({
      title: '⛲ 许愿池',
      sub: '投一枚硬币（3 积分），说一句想说的话',
      body: `<p style="font-size:13px;color:var(--ink-2);line-height:2">
        喷泉边上有一小盒硬币，是给路过的人准备的。
      </p>`,
      actions: `<button class="btn btn-ghost" data-close="1">算了</button>
                <button class="btn btn-primary" id="wishBtn">投一枚 (3 积分)</button>`,
      onMount(m) {
        m.querySelector('#wishBtn').addEventListener('click', () => {
          if (Store.state.points < 3) { toast('积分不够啦'); return; }
          Store.addPoints(-3);
          Store.state.flags.wishes = (Store.state.flags.wishes || 0) + 1;
          Store.save();
          closeModal();
          toast(pick(['硬币沉下去，水面荡开一圈。', '你许了个愿，风替你收好了。', '扑通一声，愿望开始发酵。']));
          refreshPoints(true);
        });
      }
    });
  }

  /* ================= 里程碑 ================= */
  function checkMilestone() {
    const total = Store.totalCheckins();
    if (MILESTONES[total]) {
      setTimeout(() => toast('🌿 ' + MILESTONES[total]), 900);
    }
  }

  /* ================= 工具 ================= */
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  /* ================= 事件绑定 ================= */
  function switchView(v) {
    if (!document.getElementById('view-' + v)) return;
    const target = document.getElementById('view-' + v);
    $$('.tab').forEach(t => t.classList.toggle('is-active', t.dataset.view === v));
    $$('.view').forEach(s => s.classList.toggle('is-active', s === target));
    // 仅在切换时做淡入，首屏不淡入，避免首帧空白
    target.classList.remove('enter');
    void target.offsetWidth;
    target.classList.add('enter');
    setTimeout(() => target.classList.remove('enter'), 320);
    if (v === 'garden' || v === 'room') Scene.refresh();
    if (v === 'shop') renderShop();
    if (v === 'habits') renderHabits();
  }

  function bindEvents() {
    // 切换标签
    $$('.tab').forEach(tab => {
      tab.addEventListener('click', () => switchView(tab.dataset.view));
    });

    // 今日列表
    $('#todayList').addEventListener('click', e => {
      const row = e.target.closest('.habit-row');
      if (!row) return;
      const id = row.dataset.habit;
      const act = e.target.closest('[data-act]');
      if (!act) return;
      if (act.dataset.act === 'checkin') openCheckIn(id);
      else openRecordDetail(id);
    });

    // 习惯卡片
    $('#habitGrid').addEventListener('click', e => {
      const card = e.target.closest('.habit-card');
      if (!card) return;
      const id = card.dataset.habit;
      const btn = e.target.closest('[data-act]');
      if (!btn) return;
      const act = btn.dataset.act;
      if (act === 'checkin') openCheckIn(id);
      if (act === 'edit') openHabitForm(Store.state.habits.find(h => h.id === id));
      if (act === 'history') openHistory(id);
    });

    $('#addHabitBtn').addEventListener('click', () => openHabitForm(null));

    // 商店
    $('#shopGrid').addEventListener('click', e => {
      const b = e.target.closest('[data-buy]');
      if (b) buyItem(b.dataset.buy);
    });
    $('#shopFilters').addEventListener('click', e => {
      const chip = e.target.closest('.chip');
      if (!chip) return;
      $$('#shopFilters .chip').forEach(c => c.classList.remove('is-active'));
      chip.classList.add('is-active');
      shopFilter = chip.dataset.filter;
      renderShop();
    });

    // 房间热点按钮
    $('#hotspotList').addEventListener('click', e => {
      const b = e.target.closest('[data-spot]');
      if (!b) return;
      const id = b.dataset.spot;
      const owned = id === 'drawer' ? Store.isOwned('desk') : Store.isOwned(id);
      if (!owned) { toast('还没有这件家具，去商店看看？'); return; }
      Scene.trigger('room', id);
    });

    // 重置
    $('#resetBtn').addEventListener('click', () => {
      modal({
        title: '清空所有数据？',
        sub: '习惯、积分、装饰都会消失，且不能恢复。',
        body: '',
        actions: `<button class="btn btn-ghost" data-close="1">再想想</button>
                  <button class="btn btn-danger" id="doReset">确认清空</button>`,
        onMount(m) {
          m.querySelector('#doReset').addEventListener('click', () => {
            Store.reset();
            closeModal();
            location.reload();
          });
        }
      });
    });
  }

  /* ================= 启动 ================= */
  function init() {
    Store.load();
    Store.syncTime();
    Scene.init();
    renderRules();
    refreshPoints();
    bindEvents();
    buildThumbs();
    bindTime();
    Scene.refresh();
    updateTimeChip();

    // 支持 ?view=room 这样的直达链接
    const params = new URLSearchParams(location.search);
    const v = params.get('view');
    if (v) switchView(v);

    const s = Store.state;
    if (!s.flags.welcome) {
      s.flags.welcome = true;
      Store.save();
      setTimeout(() => toast('欢迎来到你的花园，先送你 100 积分做种子基金 ✦'), 600);
    }
  }

  return {
    init, toast, modal, closeModal, refreshPoints, refreshRoomStats: renderRoomStats, updateTimeChip,
    renderToday, renderHabits, renderShop, renderStats,
    openCheckIn, openNovelPicker, openNote,
    openHabitForm, openHistory, openWish, escapeHtml
  };
})();

/* 顶层 const 不会挂到 window 上，这里显式注册，供 scene.js / store.js 调用 */
window.UI = UI;
window.Store = Store;
window.Scene = Scene;

document.addEventListener('DOMContentLoaded', () => UI.init());
