/* =========================================================
   微习惯花园 · 场景渲染与互动
   ========================================================= */

const Scene = (function () {
  let gardenScene = null;
  let roomScene = null;
  let gardenSvg = null;
  let itemsLayer = null;
  let roomSvg = null;
  const roomBase = new Map();     // 房间物件原始 transform 位移

  let drag = null;                 // 正在拖拽的物件
  let suppressClickUntil = 0;      // 拖拽结束后短暂屏蔽点击
  let dragHintShown = false;

  const roamState = new Map();     // 宠物 id → { dx, dy, face, room }
  const roamTimers = new Map();    // 宠物 id → 下一次决定的计时器
  const roamMuted = new Set();     // 正在被拖拽 / 暂时不动的宠物

  const pick = arr => arr[Math.floor(Math.random() * arr.length)];
  const say = (t, type) => window.UI && UI.toast(t, type);

  /* ---------- 场景内飘字特效 ---------- */
  function fxAt(evt, text) {
    const scene = evt && evt.currentTarget && evt.currentTarget.closest
      ? (evt.currentTarget.closest('.scene') || gardenScene)
      : gardenScene;
    if (!scene) return;
    const rect = scene.getBoundingClientRect();
    let x = rect.width / 2, y = rect.height / 2;
    if (evt && typeof evt.clientX === 'number' && evt.clientX) {
      x = evt.clientX - rect.left;
      y = evt.clientY - rect.top;
    }
    const el = document.createElement('div');
    let mode = '';
    if (/[💧❄️]/u.test(text)) mode = ' fall';          // 水往下落
    else if (/[🌸🍂🍃]/u.test(text)) mode = ' drift';   // 花瓣落叶飘落
    el.className = 'fx' + mode;
    el.textContent = text;
    el.style.left = x + 'px';
    el.style.top = y + 'px';
    scene.appendChild(el);
    setTimeout(() => el.remove(), 1200);
  }

  /* ---------- 花园互动 ---------- */
  const gardenHandlers = {
    tree(evt) {
      say(pick(['树叶沙沙地响了一下。', '你摸了摸树干，粗糙又温热。', '树影在地上慢慢晃。']));
      fxAt(evt, '🍃');
    },
    sakura(evt) {
      say('风一吹，花瓣落了一地。');
      fxAt(evt, '🌸');
      fxAt(evt, '🌸');
    },
    flowerbed(evt) {
      const s = Store.state;
      s.counters.waters++;
      Store.save();
      say(pick(['你给小雏菊浇了点水，它们抬起头。', '水珠顺着花瓣滑下去，亮亮的。', '又开了一朵，颜色很淡。']));
      fxAt(evt, '💧');
    },
    lantern(evt) {
      if (Store.state.garden.phase === 'night') {
        say('石灯笼亮着，暖黄的一小块。');
        fxAt(evt, '🏮');
      } else {
        say('白天它只是一块安静的石头。天黑再来看看。');
      }
    },
    bench(evt) {
      say(pick(BENCH_LINES));
      fxAt(evt, '🍂');
    },
    birdhouse(evt) {
      say(pick(['小鸟探头看了你一眼，又缩回去了。', '有人在家里。你听见细碎的啾啾声。']));
      fxAt(evt, '🐦');
      fxAt(evt, '🎵');
    },
    pond(evt) {
      say(pick(['锦鲤摆了一下尾巴，转了个圈。', '水面被风揉皱了，又慢慢铺平。']));
      fxAt(evt, '🐟');
    },
    fireflies(evt) {
      say('萤火虫绕着你的指尖转了一圈。');
      fxAt(evt, '✨');
    },
    fountain(evt) {
      fxAt(evt, '⛲');
      UI.openWish();
    },
    swing(evt) {
      say('推了一下秋千，它晃晃悠悠摆了很半天。');
      fxAt(evt, '🍃');
    },
    windmill(evt) {
      say(pick(['风车转得飞快，像在跟风较劲。', '一片叶子卡在叶片上，又被甩掉了。']));
      fxAt(evt, '💨');
    },
    mailbox(evt) {
      say(pick([
        '信箱里躺着一张明信片：「今天也要好好吃饭。」',
        '信箱是空的，只有一片叶子。',
        '一张便利贴：「记得喝水。」',
        '有一封没写完的信，停在「其实我……」'
      ]));
      fxAt(evt, '✉️');
    },
    birdbath(evt) {
      say(pick(['一只麻雀落下来，低头喝了两口水。', '水面上有一小圈涟漪。']));
      fxAt(evt, '🐦');
    },
    trellis(evt) {
      say(pick(['藤蔓又往上爬了一小截。', '摸到一片新叶，还带着绒毛。']));
      fxAt(evt, '🌿');
    },
    lounger(evt) {
      say(pick(['躺下来，太阳正好落在脸上，眼睛都睁不开。', '椅子吱呀一声，然后安静了。']));
      fxAt(evt, '☀️');
    },
    duck(evt) {
      say(pick(['鸭子划了两下脚蹼，转了个方向。', '它把头扎进水里，又抬起来甩了甩。']));
      fxAt(evt, '💧');
    },
    hedgehog(evt) {
      say(pick(['刺猬缩成一团，过一会儿又慢慢展开。', '它嗅了嗅你的手指，鼻子一动一动。']));
      fxAt(evt, '🍂');
    }
  };

  /* ---------- 房间互动 ---------- */
  const roomHandlers = {
    bookshelf(evt) {
      fxAt(evt, '📚');
      UI.openNovelPicker();
    },
    lamp(evt) {
      const s = Store.state;
      s.room.lampOn = !s.room.lampOn;
      s.room.lampAuto = false;
      Store.save();
      refresh();
      say(s.room.lampOn ? '啪。灯亮了，房间暖了一点。' : '啪。灯灭了，只剩窗外的光。');
      if (s.room.lampOn) fxAt(evt, '💡');
    },
    window(evt) {
      const s = Store.state;
      s.room.curtainClosed = !s.room.curtainClosed;
      Store.save();
      refresh();
      say(s.room.curtainClosed ? '你把窗帘拉上了，外面的事先放一放。' : '拉开窗帘，天光一下子涌进来。');
      fxAt(evt, s.room.curtainClosed ? '🌙' : '☀️');
    },
    poster(evt) {
      fxAt(evt, '🖼️');
      UI.openNote('墙上的海报', pick(POSTER_NOTES), pick(QUOTES));
    },
    cat(evt) {
      const s = Store.state;
      s.counters.pets++;
      Store.save();
      say(pick(CAT_LINES));
      fxAt(evt, '💛');
      setTimeout(() => fxAt(evt, '❤️'), 180);
      UI.refreshRoomStats();
    },
    plant(evt) {
      const s = Store.state;
      s.counters.waters++;
      Store.save();
      say(pick(['叶子上的灰被擦掉了，绿得发亮。', '你浇了点水，土是湿的。', '新抽了一片小叶子。']));
      fxAt(evt, '💧');
    },
    rug(evt) {
      say(pick(['你在地毯上坐下，背靠着床。', '地毯软得让人不想起来。']));
      fxAt(evt, '🧶');
    },
    guitar(evt) {
      Store.state.counters.strings++;
      Store.save();
      say(pick(['你随手拨了两下，弦有点跑调。', '一个很旧的旋律，没弹完。']));
      fxAt(evt, '🎸');
      setTimeout(() => fxAt(evt, '♪'), 200);
    },
    record(evt) {
      const notes = document.querySelector('#roomScene .notes');
      if (notes) {
        notes.style.opacity = notes.style.opacity === '1' ? '0' : '1';
      }
      say(pick(MUSIC_LINES));
      fxAt(evt, '🎵');
    },
    drawer(evt) {
      const s = Store.state;
      const today = Store.dateKey();
      if (s.flags.drawerDate === today) {
        say('抽屉今天已经被翻过啦，明天再来。');
        return;
      }
      const gain = 1 + Math.floor(Math.random() * 5);
      s.flags.drawerDate = today;
      Store.addPoints(gain);
      say(`抽屉深处有几枚硬币，捡到 ${gain} 积分。`);
      fxAt(evt, `✦ +${gain}`);
    },
    desk() {
      say('桌上有一本翻到一半的笔记本，笔还夹在中间。');
    },
    wallclock(evt) {
      const d = new Date();
      say(`挂钟指着 ${Store.pad(d.getHours())}:${Store.pad(d.getMinutes())}，和你的电脑一样。`);
      fxAt(evt, '🕰️');
    },
    floorlamp(evt, el) {
      const on = el.classList.toggle('fl-on');
      say(on ? '角落亮了起来，光落在墙上。' : '落地灯灭了，房间暗下一角。');
      if (on) fxAt(evt, '💡');
    },
    candle(evt, el) {
      const unlit = el.classList.toggle('unlit');
      say(unlit ? '吹熄了蜡烛，只剩一点焦糖味。' : '火苗跳了一下，慢慢立住了。');
    },
    globe(evt) {
      say(pick(['转了一下地球仪，停在大西洋上。', '指针停在一座没听过的小岛旁边。']));
      fxAt(evt, '🌍');
    },
    cushion(evt) {
      say(pick(['盘腿坐上去，刚好。', '坐垫有点陷下去，很软。']));
      fxAt(evt, '🟤');
    },
    dog(evt) {
      say(pick(['柴犬把头搁在你鞋上，尾巴拍了两下地板。', '它歪了歪头，好像在听懂。', '尾巴摇得整个身子都在晃。']));
      fxAt(evt, '❤️');
      setTimeout(() => fxAt(evt, '🐾'), 180);
    },
    rabbit(evt) {
      say(pick(['兔子的鼻子动了两下，耳朵转了半圈。', '它往前挪了一点，又停住。']));
      fxAt(evt, '🥕');
    },
    cattree(evt) {
      if (Store.isOwned('cat')) {
        say('猫自己跳上了最顶层，居高临下看着你。');
        fxAt(evt, '🐾');
      } else {
        say('猫爬架还空着，等一只猫来。');
      }
    }
  };

  /* ---------- 事件绑定 ---------- */
  function bindDelegation(scene, handlers) {
    scene.addEventListener('click', e => {
      if (Date.now() < suppressClickUntil) return;
      const obj = e.target.closest('.obj');
      if (!obj || obj.classList.contains('locked')) return;
      const id = obj.dataset.item;
      const h = handlers[id];
      if (h) {
        e.stopPropagation();
        h(e, obj);
      }
    });
  }

  /* ---------- 随机的流星 ---------- */
  const NS = 'http://www.w3.org/2000/svg';
  let meteorTimer = null;
  let lastPhase = null;

  function spawnMeteor() {
    if (!gardenSvg) return;
    const x = 90 + Math.random() * 760;
    const y = 14 + Math.random() * 150;
    const angle = 18 + Math.random() * 26;              // 往右下划
    const len = 55 + Math.random() * 80;

    const g = document.createElementNS(NS, 'g');
    g.setAttribute('transform', `translate(${x.toFixed(0)},${y.toFixed(0)})`);

    const rot = document.createElementNS(NS, 'g');
    rot.setAttribute('transform', `rotate(${angle.toFixed(1)})`);

    const mov = document.createElementNS(NS, 'g');
    mov.setAttribute('class', 'meteor');
    mov.style.animationDuration = (0.9 + Math.random() * 0.5).toFixed(2) + 's';

    const tail = document.createElementNS(NS, 'path');
    tail.setAttribute('d', `M0 -1.9 L${(-len).toFixed(0)} 0 L0 1.9 Z`);
    tail.setAttribute('fill', 'url(#meteorGrad)');

    const head = document.createElementNS(NS, 'circle');
    head.setAttribute('r', '2.3');
    head.setAttribute('fill', '#fffdf0');

    mov.appendChild(tail);
    mov.appendChild(head);
    rot.appendChild(mov);
    g.appendChild(rot);
    gardenSvg.appendChild(g);

    setTimeout(() => g.remove(), 1600);
  }

  function scheduleMeteor(first) {
    clearTimeout(meteorTimer);
    const wait = first ? 3000 + Math.random() * 6000 : 6000 + Math.random() * 16000;
    meteorTimer = setTimeout(() => {
      if (Store.state.garden.phase === 'night' && !document.hidden) {
        spawnMeteor();
        // 偶尔来一小阵流星雨
        if (Math.random() < 0.18) {
          const n = 2 + Math.floor(Math.random() * 2);
          for (let i = 1; i <= n; i++) setTimeout(spawnMeteor, i * (260 + Math.random() * 240));
        }
      }
      scheduleMeteor(false);
    }, wait);
  }

  /* ---------- 宠物的自主活动 ----------
     宠物以「你摆放的位置」为窝，在附近自己走动。
     位置用 CSS transform 表达（能过渡、能翻面），
     其他物件继续用 transform 属性。
  ------------------------------------- */

  function petElOf(id) {
    return document.querySelector(`#gardenScene [data-item="${id}"], #roomScene [data-item="${id}"]`);
  }

  function petBase(id, el) {
    if (!el.closest('#roomScene')) return Store.posOf(id);
    const base = roomBase.get(el) || { x: 0, y: 0 };
    const [ox, oy] = Store.roomPosOf(id);
    return [base.x + ox, base.y + oy];
  }

  /* withRoam=false 时用于拖拽，直接跟随指针、不叠加漫游偏移 */
  function placeEl(el, x, y, withRoam) {
    const r = roamState.get(el.dataset.item);
    if (!r) {
      el.setAttribute('transform', `translate(${x},${y})`);
      return;
    }
    const dx = withRoam ? r.dx : 0;
    const dy = withRoam ? r.dy : 0;
    el.style.transform = `translate(${(x + dx).toFixed(1)}px,${(y + dy).toFixed(1)}px) scaleX(${r.face})`;
  }

  function roamSchedule(id, ms) {
    clearTimeout(roamTimers.get(id));
    roamTimers.set(id, setTimeout(() => roamTick(id), ms));
  }

  /* 按"落地点"夹取：比 bbox 中心更可靠，宠物不会半个身子出画面或贴死边缘 */
  function petClamp(id, room, tx, ty) {
    const el = petElOf(id);
    const [bx, by] = petBase(id, el);
    const cfg = PET_ROAM[id] || {};
    const b = cfg.box || (room
      ? { minX: 70,  maxX: 884, minY: 436, maxY: 548 }
      : { minX: 44,  maxX: 912, minY: 408, maxY: 548 });
    const x = Math.min(b.maxX, Math.max(b.minX, bx + tx));
    const y = Math.min(b.maxY, Math.max(b.minY, by + ty));
    return [x - bx, y - by];
  }

  /* 宠物当前站的位置（画布坐标），用于彼此避让 */
  function petPoint(id) {
    const r = roamState.get(id);
    const el = petElOf(id);
    if (!r || !el) return null;
    const [bx, by] = petBase(id, el);
    return [bx + r.dx, by + r.dy];
  }

  /* 以窝为圆心、在活动半径内挑一个新目的地（椭圆，纵向压缩模拟透视） */
  function pickGoal(id, room, cfg) {
    const el = petElOf(id);
    const [bx, by] = petBase(id, el);
    const others = Object.keys(PET_ROAM).filter(o => {
      const r = roamState.get(o);
      return o !== id && r && r.room === room;
    });

    let fallback = null;
    for (let t = 0; t < 5; t++) {
      const ang = Math.random() * Math.PI * 2;
      const rad = cfg.roam * Math.sqrt(0.1 + Math.random() * 0.9);
      const g = petClamp(id, room, Math.cos(ang) * rad, Math.sin(ang) * rad * cfg.flat);
      fallback = g;

      // 别走到同伴身上去
      const ax = bx + g[0], ay = by + g[1];
      const clash = others.some(o => {
        const p = petPoint(o);
        return p && Math.hypot(p[0] - ax, p[1] - ay) < 62;
      });
      if (!clash) return g;
    }
    return fallback;
  }

  function roamTick(id) {
    const cfg = PET_ROAM[id];
    const r = roamState.get(id);
    const el = petElOf(id);
    if (!cfg || !r || !el) return;

    const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (document.hidden || calm || roamMuted.has(id) || el.classList.contains('locked')) {
      roamSchedule(id, 1600);
      return;
    }

    const night = (Store.state.garden.phase || 'day') === 'night';
    const wander = Math.random() < cfg.walk * (night ? 0.35 : 1);

    let tx = r.dx, ty = r.dy;

    if (wander) {
      // 没有目的地、已经走到、或偶尔改主意，就重新挑一个
      const nearGoal = r.goal && Math.hypot(r.goal[0] - r.dx, r.goal[1] - r.dy) < 7;
      if (!r.goal || nearGoal || Math.random() < 0.1) {
        r.goal = pickGoal(id, r.room, cfg);
      }
      const gx = r.goal[0] - r.dx;
      const gy = r.goal[1] - r.dy;
      const gd = Math.hypot(gx, gy);

      if (gd > 3) {
        // 一次只迈一步，而不是直接跳到目的地
        const len = Math.min(gd, cfg.step * (0.5 + Math.random() * 0.6));
        [tx, ty] = petClamp(id, r.room, r.dx + (gx / gd) * len, r.dy + (gy / gd) * len);
      }
    }

    const moveX = tx - r.dx;
    const dist = Math.hypot(moveX, ty - r.dy);

    // 朝行进方向翻面；正面朝向的图形（狗、兔）不翻
    let face = r.face;
    if (cfg.face !== 'front' && Math.abs(moveX) > 1.2) {
      const right = moveX > 0;
      face = cfg.face === 'left' ? (right ? -1 : 1) : (right ? 1 : -1);
    }

    const moving = dist > 1.5;
    const dur = moving ? Math.min(2.6, 0.35 + (dist / cfg.step) * cfg.pace) : 0;
    const [bx, by] = petBase(id, el);

    r.dx = tx;
    r.dy = ty;
    r.face = face;

    el.style.transition = moving ? `transform ${dur.toFixed(2)}s ease-in-out` : 'transform .25s ease';
    placeEl(el, bx, by, true);

    // 到位之后再决定下一步，所以间隔 = 走路时间 + 停顿
    const pause = cfg.pause[0] + Math.random() * (cfg.pause[1] - cfg.pause[0]);
    roamSchedule(id, dur * 1000 + pause * 1000 * (night ? 2.4 : 1));
  }

  function initRoam() {
    Object.keys(PET_ROAM).forEach(id => {
      const el = petElOf(id);
      if (!el) return;
      el.classList.add('pet');
      roamState.set(id, { dx: 0, dy: 0, face: 1, goal: null, room: !!el.closest('#roomScene') });
      roamSchedule(id, 1200 + Math.random() * 3200);   // 打散首动，不要整齐划一
    });
  }

  /* 复位 / 重新摆放时让宠物回到窝里，并安静一会再开始活动 */
  function resetRoam() {
    roamState.forEach((r, id) => {
      r.dx = 0;
      r.dy = 0;
      r.face = 1;
      r.goal = null;
      roamMuted.delete(id);
      const el = petElOf(id);
      if (el) el.style.transition = 'transform .45s ease';
      roamSchedule(id, 2000 + Math.random() * 2200);
    });
  }

  /* ---------- 花园摆放 ---------- */
  function svgCoords(evt, svgRoot) {
    const root = svgRoot || gardenSvg;
    const pt = root.createSVGPoint();
    pt.x = evt.clientX;
    pt.y = evt.clientY;
    const m = root.getScreenCTM();
    return m ? pt.matrixTransform(m.inverse()) : { x: 0, y: 0 };
  }

  function clampPos(id, x, y) {
    const cfg = GARDEN_ITEMS[id] || { bottom: 0 };
    const b = GARDEN_BOUNDS;
    const maxY = b.groundY - (cfg.bottom || 0);
    return [
      Math.min(b.maxX, Math.max(b.minX, x)),
      Math.min(maxY, Math.max(b.topY, y))
    ];
  }

  function itemEls() {
    return Array.from(itemsLayer.children).filter(el => el.dataset && el.dataset.item);
  }

  /* 按"落地点"排序，越靠下越靠前，形成自然的遮挡关系 */
  function depthKey(el) {
    const cfg = GARDEN_ITEMS[el.dataset.item] || { bottom: 0, air: false };
    if (cfg.air) return -9999;
    const [, y] = Store.posOf(el.dataset.item);
    const r = roamState.get(el.dataset.item);
    const lift = (PET_ROAM[el.dataset.item] || {}).lift || 0;   // 站在水面/花丛上的宠物要往前排
    return y + (cfg.bottom || 0) + (r ? r.dy : 0) + lift;
  }

  function applyLayout() {
    if (!itemsLayer) return;
    itemEls().forEach(el => {
      const id = el.dataset.item;
      if (!GARDEN_ITEMS[id]) return;
      const [x, y] = Store.posOf(id);
      placeEl(el, x, y, true);
    });
    itemEls().sort((a, b) => depthKey(a) - depthKey(b)).forEach(el => itemsLayer.appendChild(el));
  }

  /* ---------- 房间摆放 ---------- */
  function initRoomBase() {
    roomSvg = document.getElementById('roomSvg');
    roomSvg.querySelectorAll('.obj[data-item]').forEach(el => {
      if (el.parentElement && el.parentElement.closest('.obj')) return;   // 抽屉等子物件不参与
      const m = /translate\(\s*(-?[\d.]+)[\s,]+(-?[\d.]+)/.exec(el.getAttribute('transform') || '');
      roomBase.set(el, m ? { x: parseFloat(m[1]), y: parseFloat(m[2]) } : { x: 0, y: 0 });
    });
  }

  /* 房间内按"落地线"排序：地毯永远在最下，其他按 bbox 下沿 */
  function sortRoomItems() {
    const anchor = roomSvg.querySelector('.lamp-warm');
    if (!anchor) return;
    const items = Array.from(roomSvg.querySelectorAll('.obj[data-item]'))
      .filter(el => !(el.parentElement && el.parentElement.closest('.obj')));
    items.sort((a, b) => roomDepth(a) - roomDepth(b));
    items.forEach(el => roomSvg.insertBefore(el, anchor));
  }

  function roomDepth(el) {
    if (el.dataset.item === 'rug') return -9999;
    const bb = el.getBBox();
    const base = roomBase.get(el) || { x: 0, y: 0 };
    const [, oy] = Store.roomPosOf(el.dataset.item);
    const r = roamState.get(el.dataset.item);
    return base.y + bb.y + bb.height + oy + (r ? r.dy : 0);
  }

  function applyRoomLayout() {
    if (!roomSvg) return;
    roomBase.forEach((base, el) => {
      const id = el.dataset.item;
      if (!ROOM_ITEMS[id]) return;
      const [ox, oy] = Store.roomPosOf(id);
      placeEl(el, base.x + ox, base.y + oy, true);
      roomSvg.querySelectorAll(`.cs[data-for="${id}"]`).forEach(sh => {
        if (ox || oy) sh.setAttribute('transform', `translate(${ox},${oy})`);
        else sh.removeAttribute('transform');
      });
    });
    sortRoomItems();
  }

  function clampRoom(el, zone, nx, ny, base) {
    const bb = el.getBBox();
    const cx = bb.x + bb.width / 2 + base.x + nx;
    const cy = bb.y + bb.height / 2 + base.y + ny;
    const lim = ROOM_ZONE_Y[zone] || ROOM_ZONE_Y.floor;
    const dx = Math.min(896, Math.max(64, cx)) - cx;
    const dy = Math.min(lim.maxY, Math.max(lim.minY, cy)) - cy;
    return [nx + dx, ny + dy];
  }

  function nearestDraggable(node, table) {
    let obj = node.closest('.obj');
    while (obj && (!obj.dataset.item || !table[obj.dataset.item] || obj.classList.contains('locked'))) {
      obj = obj.parentElement ? obj.parentElement.closest('.obj') : null;
    }
    return obj;
  }

  function onPointerDown(e) {
    if (e.button !== undefined && e.button !== 0) return;
    const isRoom = e.currentTarget === roomScene;
    const table = isRoom ? ROOM_ITEMS : GARDEN_ITEMS;
    const obj = nearestDraggable(e.target, table);
    if (!obj) return;

    const id = obj.dataset.item;
    const p = svgCoords(e, isRoom ? roomSvg : gardenSvg);
    const base = isRoom ? (roomBase.get(obj) || { x: 0, y: 0 }) : { x: 0, y: 0 };
    const [ox, oy] = isRoom ? Store.roomPosOf(id) : Store.posOf(id);

    drag = {
      id, el: obj, isRoom,
      base,
      offX: p.x - (base.x + ox),
      offY: p.y - (base.y + oy),
      sx: e.clientX, sy: e.clientY,
      moved: false, last: null
    };
    obj.classList.add('dragging');

    // 宠物被按住时先停下，否则它会跟手抢位置
    if (roamState.has(id)) {
      roamMuted.add(id);
      clearTimeout(roamTimers.get(id));
      obj.style.transition = 'none';
    }
  }

  function onPointerMove(e) {
    if (!drag) return;
    const dx = e.clientX - drag.sx, dy = e.clientY - drag.sy;
    if (!drag.moved && Math.sqrt(dx * dx + dy * dy) < 6) return;
    drag.moved = true;
    const p = svgCoords(e, drag.isRoom ? roomSvg : gardenSvg);
    let nx = p.x - drag.offX;
    let ny = p.y - drag.offY;

    if (drag.isRoom) {
      nx -= drag.base.x;
      ny -= drag.base.y;
      [nx, ny] = clampRoom(drag.el, (ROOM_ITEMS[drag.id] || {}).zone || 'floor', nx, ny, drag.base);
      placeEl(drag.el, drag.base.x + nx, drag.base.y + ny, false);
      roomSvg.querySelectorAll(`.cs[data-for="${drag.id}"]`).forEach(sh => {
        sh.setAttribute('transform', `translate(${nx},${ny})`);
      });
    } else {
      // 真正开始拖动后再置顶：pointerdown 阶段重排 DOM 会让 click 事件失效
      itemsLayer.appendChild(drag.el);
      [nx, ny] = clampPos(drag.id, nx, ny);
      placeEl(drag.el, nx, ny, false);
    }
    drag.last = [nx, ny];
  }

  function onPointerUp() {
    if (!drag) return;
    const d = drag;
    drag = null;
    d.el.classList.remove('dragging');

    // 刚刚搬过窝就把它归位到新位置，再从那里继续活动
    if (roamState.has(d.id)) {
      roamMuted.delete(d.id);
      if (d.moved) {
        const r = roamState.get(d.id);
        r.dx = 0;
        r.dy = 0;
        r.goal = null;
      } else {
        const [bx, by] = petBase(d.id, d.el);
        placeEl(d.el, bx, by, true);
      }
      d.el.style.transition = 'transform .45s ease';
      roamSchedule(d.id, 1100 + Math.random() * 1600);
    }

    if (d.moved && d.last) {
      if (d.isRoom) {
        Store.setRoomPos(d.id, d.last[0], d.last[1]);
        suppressClickUntil = Date.now() + 220;
        applyRoomLayout();
      } else {
        Store.setPos(d.id, d.last[0], d.last[1]);
        suppressClickUntil = Date.now() + 220;
        applyLayout();
      }
      if (!dragHintShown) {
        dragHintShown = true;
        say('摆好了，位置会记住的。再点一下是互动，按住拖是移动。');
      }
    }
  }

  function resetRoom() {
    Store.resetRoomLayout();
    resetRoam();
    applyRoomLayout();
    say('房间复位了，家具都回到原位。');
  }

  function resetLayout() {
    Store.resetLayout();
    resetRoam();
    applyLayout();
    say('花园复位了，都回到原来的位置。');
  }

  /* ---------- 刷新场景状态 ---------- */
  function refresh() {
    const s = Store.state;
    if (!gardenScene) return;

    const phase = s.garden.phase || 'day';
    if (lastPhase !== phase) {
      lastPhase = phase;
      if (phase === 'night') scheduleMeteor(true);   // 入夜后不久来一颗
    }
    [gardenScene, roomScene].forEach(el => {
      el.classList.toggle('night', phase === 'night');
      el.classList.toggle('dawn', phase === 'dawn');
      el.classList.toggle('dusk', phase === 'dusk');
    });
    roomScene.classList.toggle('lamp-on', !!s.room.lampOn);
    roomScene.classList.toggle('lamp-off', !s.room.lampOn);
    roomScene.classList.toggle('dark', phase === 'night' && !s.room.lampOn);
    roomScene.classList.toggle('curtain-closed', !!s.room.curtainClosed);

    const hasSakura = Store.isOwned('sakura');
    document.querySelectorAll('#gardenScene .tree').forEach(el => {
      if (el.dataset.item === 'tree') el.classList.toggle('locked', hasSakura);
      if (el.dataset.item === 'sakura') el.classList.toggle('locked', !hasSakura);
    });

    document.querySelectorAll('.scene .obj').forEach(el => {
      const id = el.dataset.item;
      if (!id || id === 'tree' || id === 'sakura') return;
      const owned = id === 'drawer' ? Store.isOwned('desk') : Store.isOwned(id);
      el.classList.toggle('locked', !owned);
    });

    // 房间地面阴影跟随家具的拥有状态
    document.querySelectorAll('#roomScene .cs').forEach(el => {
      el.style.display = Store.isOwned(el.dataset.for) ? '' : 'none';
    });

    const dnBtn = document.getElementById('dayNightBtn');
    if (dnBtn) {
      const meta = phaseMeta(phase);
      dnBtn.textContent = meta.icon;
      dnBtn.title = `现在是${meta.name}，点击切到下一时段`;
    }
    const lampBtn = document.getElementById('lampBtn');
    if (lampBtn) {
      lampBtn.textContent = s.room.lampOn ? '💡' : '🔌';
      lampBtn.title = s.room.lampOn ? '关掉台灯' : '打开台灯';
    }

    // 提示语跟随状态
    const gh = document.getElementById('gardenHint');
    if (gh) {
      const lockedCount = ITEMS.filter(i => i.cat === 'garden' && !Store.isOwned(i.id)).length;
      gh.textContent = lockedCount === ITEMS.filter(i => i.cat === 'garden').length
        ? '🌼 花圃还是空的，去商店添点东西吧'
        : '🌼 按住拖动可以摆放 · 点一下它会回应你';
    }

    applyLayout();
    applyRoomLayout();

    if (window.UI && UI.updateTimeChip) UI.updateTimeChip();
  }

  function toggleNight() {
    const nextKey = nextPhase(Store.state.garden.phase || 'day');
    Store.setPhase(nextKey);
    refresh();
    const meta = phaseMeta(nextKey);
    say(`${meta.icon} 切到${meta.name}：手动预览中，点左上角时间可恢复跟随现实`);
  }

  function toggleLamp() {
    roomHandlers.lamp({ clientX: 0, clientY: 0, currentTarget: document.getElementById('lampBtn') });
  }

  function init() {
    gardenScene = document.getElementById('gardenScene');
    roomScene = document.getElementById('roomScene');
    gardenSvg = document.getElementById('gardenSvg');
    itemsLayer = document.getElementById('gardenItems');
    initRoomBase();

    bindDelegation(gardenScene, gardenHandlers);
    bindDelegation(roomScene, roomHandlers);

    gardenScene.addEventListener('pointerdown', onPointerDown);
    roomScene.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerUp);

    const rl = document.getElementById('resetLayoutBtn');
    if (rl) rl.addEventListener('click', resetLayout);
    const rr = document.getElementById('resetRoomBtn');
    if (rr) rr.addEventListener('click', resetRoom);
    initRoam();
    scheduleMeteor(true);
    document.getElementById('dayNightBtn').addEventListener('click', toggleNight);
    document.getElementById('lampBtn').addEventListener('click', toggleLamp);
    refresh();
  }

  /* 供侧栏热点按钮调用：模拟一次场景点击 */
  function trigger(sceneKey, id) {
    const isGarden = sceneKey === 'garden';
    const handlers = isGarden ? gardenHandlers : roomHandlers;
    const scene = isGarden ? gardenScene : roomScene;
    const el = scene ? scene.querySelector(`.obj[data-item="${id}"]`) : null;
    if (!handlers[id]) return;
    const evt = {
      clientX: 0, clientY: 0,
      currentTarget: el || scene,
      target: el || scene,
      preventDefault() {}, stopPropagation() {}
    };
    fxAt(evt, '✦');
    handlers[id](evt, el);
  }

  return { init, refresh, fxAt, toggleNight, trigger, applyLayout, resetLayout, applyRoomLayout, resetRoom, spawnMeteor, roamTick };
})();
