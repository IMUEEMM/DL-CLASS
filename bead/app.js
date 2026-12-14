/*
 * 拼豆图纸生成器 · MARD 221
 * 纯浏览器端：图片重采样 → 颜色量化 → LAB 最近色映射 → 图纸与用量导出。
 * 所有计算在本地完成，图片不会上传服务器。
 */
(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // 色表与全局状态
  // ---------------------------------------------------------------------------
  const PALETTE = window.PALETTE221 || [];
  const LAB = PALETTE.map((p) => rgbToLab(p.r, p.g, p.b));

  const state = {
    image: null,        // 当前图片（HTMLImageElement 或 canvas）
    width: 78,          // 图纸列数（颗）
    height: 78,         // 图纸行数（颗）
    sourceRatio: 1,     // 原图宽高比
    cell: 12,           // 预览格子边长（px）
    grid: [],           // 每格对应的色表索引，-1 表示空白/透明
    editingIndex: -1,   // 正在手动换色的格子索引
    autoSuggested: -1,  // AI 自动识别出的推荐色号数（-1 表示未使用自动模式）
  };

  const el = (id) => document.getElementById(id);
  const canvas = el("patternCanvas");

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  // ---------------------------------------------------------------------------
  // 颜色空间：sRGB → CIE LAB（D65 白点）
  // ---------------------------------------------------------------------------
  function srgbToLinear(v) {
    v = v / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  }

  function rgbToLab(r, g, b) {
    const R = srgbToLinear(r), G = srgbToLinear(g), B = srgbToLinear(b);
    const x = (R * 0.4124564 + G * 0.3575761 + B * 0.1804375) / 0.95047;
    const y = (R * 0.2126729 + G * 0.7151522 + B * 0.0721750) / 1.00000;
    const z = (R * 0.0193339 + G * 0.1191920 + B * 0.9503041) / 1.08883;
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const fx = f(x), fy = f(y), fz = f(z);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
  }

  // 在色表中找最近的色号索引；mode = "lab" | "rgb"
  function nearestIndex(r, g, b, mode) {
    let best = 0, bestD = Infinity;
    if (mode === "rgb") {
      for (let i = 0; i < PALETTE.length; i++) {
        const p = PALETTE[i];
        const d = (p.r - r) ** 2 + (p.g - g) ** 2 + (p.b - b) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
    } else {
      const lab = rgbToLab(r, g, b);
      for (let i = 0; i < LAB.length; i++) {
        const l = LAB[i];
        const d = (l[0] - lab[0]) ** 2 + (l[1] - lab[1]) ** 2 + (l[2] - lab[2]) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
    }
    return best;
  }

  // 亮度/饱和度微调
  function adjustPixel(r, g, b, brightness, saturation) {
    r = clamp(r + brightness, 0, 255);
    g = clamp(g + brightness, 0, 255);
    b = clamp(b + brightness, 0, 255);
    const gray = 0.299 * r + 0.587 * g + 0.114 * b;
    return [
      clamp(gray + (r - gray) * saturation, 0, 255),
      clamp(gray + (g - gray) * saturation, 0, 255),
      clamp(gray + (b - gray) * saturation, 0, 255),
    ];
  }

  // 依据亮度决定色号文字用黑还是白
  function textColor(index) {
    const p = PALETTE[index];
    const lum = 0.299 * p.r + 0.587 * p.g + 0.114 * p.b;
    return lum > 150 ? "#222222" : "#ffffff";
  }

  // ---------------------------------------------------------------------------
  // 图像处理
  // ---------------------------------------------------------------------------
  // 把图片重采样到 w×h，返回 ImageData
  function resample(image, w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = "high";
    g.drawImage(image, 0, 0, w, h);
    return g.getImageData(0, 0, w, h);
  }

  // 限制图纸用到的色号数量：按用量保留前 N 种，其余格子在 LAB 空间归入最近色号。
  // n <= 0 表示不限；返回新数组，不修改入参。
  function limitColors(grid, n) {
    n = parseInt(n, 10) || 0;
    if (n <= 0) return grid;
    const counts = new Map();
    for (const idx of grid) {
      if (idx >= 0) counts.set(idx, (counts.get(idx) || 0) + 1);
    }
    if (counts.size <= n) return grid;
    const keep = [...counts.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, n)
      .map(([idx]) => idx);
    const keepLab = keep.map((i) => LAB[i]);
    const keepSet = new Set(keep);
    return grid.map((idx) => {
      if (idx < 0 || keepSet.has(idx)) return idx;
      const t = LAB[idx];
      let best = keep[0], bestD = Infinity;
      for (let i = 0; i < keep.length; i++) {
        const c = keepLab[i];
        const d = (t[0] - c[0]) ** 2 + (t[1] - c[1]) ** 2 + (t[2] - c[2]) ** 2;
        if (d < bestD) { bestD = d; best = keep[i]; }
      }
      return best;
    });
  }

  // 量化：每个像素映射到最近色号
  function quantize(pixels, mode) {
    const out = new Int32Array(pixels.length);
    for (let i = 0; i < pixels.length; i++) {
      out[i] = nearestIndex(pixels[i][0], pixels[i][1], pixels[i][2], mode);
    }
    return out;
  }

  // AI 自动识别需要的色号数量：在 LAB 空间对像素采样做 Kmeans，
  // 用「肘部法」找簇内误差下降由快转慢的拐点，作为推荐色号数。
  function detectColorCount(pixels, mode) {
    const maxK = 24;
    if (pixels.length < 2) return 1;
    // 均匀采样，最多 2000 点，避免大图计算过慢
    const step = Math.max(1, Math.floor(pixels.length / 2000));
    const rgbPts = [];
    const pts = [];
    for (let i = 0; i < pixels.length; i += step) {
      const p = pixels[i];
      rgbPts.push(p);
      pts.push(mode === "rgb" ? [p[0], p[1], p[2]] : rgbToLab(p[0], p[1], p[2]));
    }
    const n = pts.length;

    // 纯色 / 少色图案的 SSE 曲线几乎平坦，肘部法会误判（例如单色图推荐 5 色）。
    // 这类图直接返回占比 >= 2% 的显著色号数，其余情况仍走肘部法。
    const sigCounts = new Map();
    for (const p of rgbPts) {
      const idx = nearestIndex(p[0], p[1], p[2], mode);
      sigCounts.set(idx, (sigCounts.get(idx) || 0) + 1);
    }
    let significant = 0;
    for (const c of sigCounts.values()) if (c >= n * 0.02) significant++;
    if (significant >= 1 && significant <= 3) return significant;

    const kMax = Math.min(maxK, Math.max(2, Math.floor(n / 12)));

    // 返回 k 类时的簇内平方和（SSE）；kmeans 用分位初始化 + 若干轮迭代
    function sseForK(k) {
      const centers = [];
      for (let i = 0; i < k; i++) centers.push(pts[Math.floor((i + 0.5) * n / k)].slice());
      const assign = new Int32Array(n);
      for (let it = 0; it < 10; it++) {
        const sums = Array.from({ length: k }, () => [0, 0, 0, 0]);
        for (let i = 0; i < n; i++) {
          const p = pts[i];
          let best = 0, bestD = Infinity;
          for (let c = 0; c < k; c++) {
            const q = centers[c];
            const d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
            if (d < bestD) { bestD = d; best = c; }
          }
          assign[i] = best;
          const s = sums[best];
          s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; s[3]++;
        }
        let moved = false;
        for (let c = 0; c < k; c++) {
          const s = sums[c];
          if (s[3] > 0) {
            const nc = [s[0] / s[3], s[1] / s[3], s[2] / s[3]];
            if (nc.some((v, j) => Math.abs(v - centers[c][j]) > 0.01)) moved = true;
            centers[c] = nc;
          }
        }
        if (!moved) break;
      }
      let sse = 0;
      for (let i = 0; i < n; i++) {
        const p = pts[i], q = centers[assign[i]];
        sse += (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
      }
      return sse;
    }

    const sse = [];
    for (let k = 1; k <= kMax; k++) sse.push(sseForK(k));

    // 肘部：曲线上到首尾连线距离最大的点；SSE 曲线单调下降，拐点即推荐 K
    const x1 = 1, y1 = sse[0], x2 = kMax, y2 = sse[kMax - 1];
    let bestK = Math.min(6, kMax), bestDist = -1;
    for (let k = 2; k < kMax; k++) {
      const y = sse[k - 1];
      const dist = Math.abs((x2 - x1) * (y1 - y) - (x1 - k) * (y2 - y1)) /
        Math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 || 1);
      if (dist > bestDist) { bestDist = dist; bestK = k; }
    }
    return clamp(bestK, 1, 221);
  }

  // 用四角像素估计背景色
  function detectBackgroundColor(imageData) {
    const d = imageData.data, w = imageData.width, h = imageData.height;
    const corners = [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]];
    let r = 0, g = 0, b = 0, n = 0;
    corners.forEach(([cx, cy]) => {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = clamp(cx + dx, 0, w - 1);
          const ny = clamp(cy + dy, 0, h - 1);
          const i = (ny * w + nx) * 4;
          r += d[i]; g += d[i + 1]; b += d[i + 2]; n++;
        }
      }
    });
    return [r / n, g / n, b / n];
  }

  // 从四边做泛洪填充，只把与边缘连通的背景格标记为空；
  // 图案内部被轮廓围住的浅色（如熊猫的脸）会保留。
  function buildEmptyMask(imageData, w, h, bg, tolerance) {
    const d = imageData.data;
    const empty = new Array(w * h).fill(false);

    // 先找出「候选背景」：透明像素，或颜色接近四角背景的像素
    const candidate = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      if (d[o + 3] < 128) { candidate[i] = 1; continue; }
      if (!bg) continue;
      const dr = d[o] - bg[0], dg = d[o + 1] - bg[1], db = d[o + 2] - bg[2];
      candidate[i] = Math.sqrt(dr * dr + dg * dg + db * db) <= tolerance ? 1 : 0;
    }

    // 从四条边的候选格出发做 BFS，标记连通区域为空
    const visited = new Uint8Array(w * h);
    const queue = [];
    const push = (i) => {
      if (candidate[i] && !visited[i]) { visited[i] = 1; queue.push(i); }
    };
    for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
    for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
    for (let qi = 0; qi < queue.length; qi++) {
      const i = queue[qi];
      empty[i] = true;
      const x = i % w, y = Math.floor(i / w);
      if (x > 0) push(i - 1);
      if (x < w - 1) push(i + 1);
      if (y > 0) push(i - w);
      if (y < h - 1) push(i + w);
    }
    return empty;
  }

  // ---------------------------------------------------------------------------
  // 图纸生成
  // ---------------------------------------------------------------------------
  function generate() {
    if (!state.image) {
      alert("请先上传一张图片，或点击「加载示例图」。");
      return;
    }

    const w = clamp(parseInt(el("widthInput").value, 10) || 78, 4, 200);
    const h = clamp(parseInt(el("heightInput").value, 10) || 78, 4, 200);
    state.width = w;
    state.height = h;
    el("widthInput").value = w;
    el("heightInput").value = h;

    const imageData = resample(state.image, w, h);
    const removeBg = el("removeBg").checked;
    const tolerance = parseInt(el("tolerance").value, 10);
    const bg = removeBg ? detectBackgroundColor(imageData) : null;
    const empty = buildEmptyMask(imageData, w, h, bg, tolerance);

    const brightness = parseInt(el("brightness").value, 10);
    const saturation = parseInt(el("saturation").value, 10) / 100;
    let pixels = [];
    for (let i = 0; i < imageData.data.length; i += 4) {
      pixels.push(adjustPixel(
        imageData.data[i], imageData.data[i + 1], imageData.data[i + 2],
        brightness, saturation
      ));
    }

    const quantized = quantize(pixels, el("matchMode").value);
    const masked = Array.from(quantized, (idx, i) => (empty[i] ? -1 : idx));

    // -1 = AI 自动识别色号数；肘部法分析（若去背景则排除背景像素）
    let limitN = parseInt(el("colorLimit").value, 10);
    if (isNaN(limitN)) limitN = 0;
    state.autoSuggested = -1;
    if (limitN === -1) {
      const samples = empty.some(Boolean) ? pixels.filter((_, i) => !empty[i]) : pixels;
      limitN = detectColorCount(samples.length ? samples : pixels, el("matchMode").value);
      state.autoSuggested = limitN;
    }
    state.grid = limitColors(masked, limitN);

    renderPattern();
    renderStats();
    el("emptyState").hidden = true;
    canvas.hidden = false;
    ["btnCsv", "btnPng", "btnPrint"].forEach((id) => { el(id).disabled = false; });
  }

  // 按用量降序统计色号
  function colorCounts() {
    const counts = new Map();
    state.grid.forEach((idx) => {
      if (idx >= 0) counts.set(idx, (counts.get(idx) || 0) + 1);
    });
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }

  /*
   * 把图纸绘制到 target canvas。
   * transparentEmpty = true 时空格画成真实透明（用于导出/打印），
   * 否则画成无数字的白色小方格（用于预览）。
   * showLegend = true 时在网格下方绘制色号-豆数清单。
   */
  function drawPattern(target, cell, showGrid, showCodes, transparentEmpty, showLegend) {
    const w = state.width, h = state.height;
    const showAxis = el("showAxis").checked;
    const offset = showAxis ? 1 : 0;                 // 坐标轴占一格
    const gridW = (w + offset * 2) * cell;
    const gridH = (h + offset * 2) * cell;

    // 预排色号清单，计算所需高度（自动换行）
    const rows = showLegend ? colorCounts() : [];
    const labelW = Math.max(52, Math.floor(cell * 3));
    const labelH = Math.max(26, Math.floor(cell * 1.3));
    const labelGap = 4;
    const legendPad = 6;
    const perRow = Math.max(1, Math.floor((gridW - legendPad * 2 + labelGap) / (labelW + labelGap)));
    const legendRows = rows.length ? Math.ceil(rows.length / perRow) : 0;
    const legendH = legendRows ? legendPad + legendRows * (labelH + labelGap) : 0;

    target.width = gridW;
    target.height = gridH + legendH;
    const g = target.getContext("2d");

    // 底色与网格区
    g.fillStyle = "#f1f3f6";
    g.fillRect(0, 0, target.width, target.height);
    if (!transparentEmpty) {
      g.fillStyle = "#ffffff";
      g.fillRect(offset * cell, offset * cell, w * cell, h * cell);
    }
    if (legendH) {
      g.fillStyle = "#ffffff";
      g.fillRect(0, gridH, target.width, legendH);
    }

    // 四周行列坐标
    if (showAxis) {
      const axisFont = Math.max(8, Math.min(11, Math.floor(cell * 0.4)));
      g.fillStyle = "#5b6570";
      g.font = `${axisFont}px ui-monospace, Menlo, Consolas, monospace`;
      g.textAlign = "center";
      g.textBaseline = "middle";
      for (let x = 1; x <= w; x++) {
        const cx = (x - 1 + offset) * cell + cell / 2;
        g.fillText(String(x), cx, cell / 2);
        g.fillText(String(x), cx, gridH - cell / 2);
      }
      for (let y = 1; y <= h; y++) {
        const cy = (y - 1 + offset) * cell + cell / 2;
        g.fillText(String(y), cell / 2, cy);
        g.fillText(String(y), target.width - cell / 2, cy);
      }
      g.strokeStyle = "rgba(0,0,0,0.22)";
      g.lineWidth = 1;
      g.strokeRect(offset * cell + 0.5, offset * cell + 0.5, w * cell - 1, h * cell - 1);
    }

    // 逐格绘制
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = state.grid[y * w + x];
        const px = (x + offset) * cell;
        const py = (y + offset) * cell;

        if (idx === -1) {
          if (transparentEmpty) {
            g.clearRect(px, py, cell, cell);
          } else {
            // 空白格：纯白小方格，不写色号
            g.fillStyle = "#ffffff";
            g.fillRect(px, py, cell, cell);
            if (showGrid) {
              g.strokeStyle = "rgba(0,0,0,0.14)";
              g.lineWidth = 1;
              g.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
            }
          }
          continue;
        }

        const p = PALETTE[idx];
        g.fillStyle = p.hex;
        g.fillRect(px, py, cell, cell);
        if (showGrid) {
          g.strokeStyle = "rgba(0,0,0,0.14)";
          g.lineWidth = 1;
          g.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
        }
        if (showCodes && cell >= 18) {
          const fontSize = Math.max(7, Math.min(11, Math.floor(cell * 0.42)));
          g.fillStyle = textColor(idx);
          g.font = `${fontSize}px ui-monospace, Menlo, Consolas, monospace`;
          g.textAlign = "center";
          g.textBaseline = "middle";
          g.fillText(p.code, px + cell / 2, py + cell / 2);
        }
      }
    }

    // 图纸下方的色号-豆数清单
    if (legendH) {
      const codeFont = Math.max(9, Math.min(12, Math.floor(cell * 0.48)));
      const numFont = Math.max(8, Math.min(11, Math.floor(cell * 0.42)));
      rows.forEach(([idx, count], i) => {
        const col = i % perRow;
        const row = Math.floor(i / perRow);
        const x = legendPad + col * (labelW + labelGap);
        const y = gridH + legendPad + row * (labelH + labelGap);
        const p = PALETTE[idx];
        g.fillStyle = p.hex;
        g.fillRect(x, y, labelW, labelH);
        g.strokeStyle = "rgba(0,0,0,0.28)";
        g.lineWidth = 1;
        g.strokeRect(x + 0.5, y + 0.5, labelW - 1, labelH - 1);
        g.fillStyle = textColor(idx);
        g.textAlign = "center";
        g.textBaseline = "middle";
        g.font = `bold ${codeFont}px ui-monospace, Menlo, Consolas, monospace`;
        g.fillText(p.code, x + labelW / 2, y + labelH * 0.36);
        g.font = `${numFont}px ui-monospace, Menlo, Consolas, monospace`;
        g.fillText(`(${count})`, x + labelW / 2, y + labelH * 0.72);
      });
    }
  }

  function renderPattern() {
    drawPattern(canvas, state.cell, el("showGrid").checked, el("showCodes").checked, false, true);
  }

  // 侧栏色号用量统计（带 HEX 与占比条）
  function renderStats() {
    const rows = colorCounts();
    const total = rows.reduce((sum, [, count]) => sum + count, 0);
    const max = rows.length ? rows[0][1] : 1;
    const box = el("stats");
    box.innerHTML = "";

    const head = document.createElement("p");
    head.className = "hint";
    const aiTag = state.autoSuggested > 0 ? ` · AI 推荐 ${state.autoSuggested} 色` : "";
    head.textContent = `共 ${total} 颗豆 · ${rows.length} 种颜色 · ${state.width}×${state.height} 格${aiTag}`;
    box.appendChild(head);

    rows.forEach(([idx, count]) => {
      const p = PALETTE[idx];
      const row = document.createElement("div");
      row.className = "stat-row";
      row.innerHTML =
        `<span class="swatch" style="background:${p.hex}"></span>` +
        `<span class="stat-code">${p.code}</span>` +
        `<span class="hint">${p.hex}</span>` +
        `<span class="stat-bar"><span style="width:${(count / max) * 100}%"></span></span>` +
        `<span class="stat-count">${count} 颗</span>` +
        `<button class="stat-replace" type="button" title="把整张图的 ${p.code} 换成别的色号">替换</button>`;
      row.querySelector(".stat-replace").addEventListener("click", () => openReplaceModal(idx));
      box.appendChild(row);
    });
  }

  // ---------------------------------------------------------------------------
  // 尺寸估算与比例联动
  // ---------------------------------------------------------------------------
  function updateSizeEstimate() {
    const size = parseFloat(el("beadSize").value);
    const w = parseInt(el("widthInput").value, 10) || 0;
    const h = parseInt(el("heightInput").value, 10) || 0;
    el("sizeEstimate").textContent = `${(w * size / 10).toFixed(1)} × ${(h * size / 10).toFixed(1)} cm`;
  }

  // 仅在用户主动勾选「锁定原图比例」时才按图片比例联动
  function syncHeightFromWidth() {
    if (!el("lockRatio").checked || !state.sourceRatio) return;
    const w = parseInt(el("widthInput").value, 10) || 78;
    el("heightInput").value = clamp(Math.round(w / state.sourceRatio), 4, 200);
    updateSizeEstimate();
  }

  function syncWidthFromHeight() {
    if (!el("lockRatio").checked || !state.sourceRatio) return;
    const h = parseInt(el("heightInput").value, 10) || 78;
    el("widthInput").value = clamp(Math.round(h * state.sourceRatio), 4, 200);
    updateSizeEstimate();
  }

  // ---------------------------------------------------------------------------
  // 手动换色弹窗
  // ---------------------------------------------------------------------------
  // 单格换色：index 为格子索引
  function openColorModal(index) {
    state.replaceMode = "cell";
    state.editingIndex = index;
    const current = state.grid[index];
    const label = current < 0 ? "空白" : PALETTE[current].code;
    el("modalTitle").textContent =
      `第 ${Math.floor(index / state.width) + 1} 行 / ${index % state.width + 1} 列 · 当前 ${label} · 点色号${current < 0 ? "添加" : "替换"}`;
    el("colorModal").hidden = false;
    renderColorGrid("");
    el("colorSearch").focus();
  }

  // 全局替换：把整张图里所有「旧色号」换成新色号
  function openReplaceModal(oldIndex) {
    state.replaceMode = "global";
    state.editingIndex = oldIndex;
    const count = state.grid.filter((v) => v === oldIndex).length;
    el("modalTitle").textContent =
      `全局替换 ${PALETTE[oldIndex].code} · 共 ${count} 颗 · 点新色号一键全部替换`;
    el("colorModal").hidden = false;
    renderColorGrid("");
    el("colorSearch").focus();
  }

  function renderColorGrid(query) {
    const box = el("colorGrid");
    box.innerHTML = "";
    const q = query.trim().toUpperCase();
    PALETTE.forEach((p, idx) => {
      if (q && !p.code.includes(q) && !p.hex.toUpperCase().includes(q)) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "color-item";
      btn.innerHTML =
        `<span class="color-chip" style="background:${p.hex};color:${textColor(idx)}">${p.code}</span>` +
        `<span class="color-hex">${p.hex}</span>`;
      btn.addEventListener("click", () => {
        if (state.replaceMode === "global" && state.editingIndex !== idx) {
          const old = state.editingIndex;
          state.grid = state.grid.map((v) => (v === old ? idx : v));
        } else if (state.replaceMode === "cell") {
          state.grid[state.editingIndex] = idx;
        }
        el("colorModal").hidden = true;
        renderPattern();
        renderStats();
      });
      box.appendChild(btn);
    });
  }

  // ---------------------------------------------------------------------------
  // 导出
  // ---------------------------------------------------------------------------
  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportCsv() {
    const rows = colorCounts();
    let csv = "色号,HEX,R,G,B,数量\n";
    rows.forEach(([idx, count]) => {
      const p = PALETTE[idx];
      csv += `${p.code},${p.hex},${p.r},${p.g},${p.b},${count}\n`;
    });
    downloadBlob(new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" }), "bead-colors.csv");
  }

  function exportPng() {
    const cell = 28;
    const out = document.createElement("canvas");
    drawPattern(out, cell, true, true, true, true);

    const footer = 42;
    const final = document.createElement("canvas");
    final.width = out.width;
    final.height = out.height + footer;
    const fg = final.getContext("2d");
    fg.fillStyle = "#ffffff";
    fg.fillRect(0, 0, final.width, final.height);
    fg.drawImage(out, 0, 0);
    fg.fillStyle = "#222222";
    fg.font = "14px sans-serif";
    fg.textAlign = "left";
    const beadCount = state.grid.filter((idx) => idx >= 0).length;
    fg.fillText(
      `MARD 221  ·  ${state.width}×${state.height} 格  ·  ${beadCount} 颗豆  ·  ${new Date().toLocaleDateString()}`,
      12, out.height + 26
    );
    final.toBlob((blob) => downloadBlob(blob, "bead-pattern.png"), "image/png");
  }

  function printPattern() {
    const cell = 24;
    const out = document.createElement("canvas");
    drawPattern(out, cell, true, true, true, true);
    const img = out.toDataURL("image/png");
    const w = window.open("", "_blank");
    if (!w) { alert("浏览器阻止了打印窗口，请允许弹出窗口后重试。"); return; }

    const rows = colorCounts().map(([idx, count]) => {
      const p = PALETTE[idx];
      return `<tr><td style="width:18px;height:18px;background:${p.hex};border:1px solid #ccc"></td><td>${p.code}</td><td>${p.hex}</td><td>${count}</td></tr>`;
    }).join("");

    w.document.write(
      `<!DOCTYPE html><html><head><meta charset="utf-8"><title>拼豆图纸</title>` +
      `<style>body{font-family:sans-serif;padding:20px}table{border-collapse:collapse;margin-top:20px}` +
      `td{padding:4px 10px;border-bottom:1px solid #ddd;font-size:12px}img{max-width:100%}</style>` +
      `</head><body><h2>拼豆图纸 · ${state.width}×${state.height}</h2>` +
      `<img src="${img}"><h3>色号用量</h3><table>${rows}</table></body></html>`
    );
    w.document.close();
    w.focus();
    setTimeout(() => w.print(), 300);
  }

  // ---------------------------------------------------------------------------
  // 图片载入
  // ---------------------------------------------------------------------------
  function setImage(img, name) {
    state.image = img;
    state.sourceRatio = img.width / img.height;
    el("sourceThumb").src = img.src || img.toDataURL();
    el("sourceName").textContent = name;
    el("sourceSize").textContent = `${img.width} × ${img.height} px`;
    el("sourceInfo").hidden = false;
    // 注意：上传图片不再自动改动用户设定的宽高。
  }

  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => setImage(img, file.name);
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  // 内置示例图（山丘日落），便于无素材时体验
  function loadDemo() {
    const c = document.createElement("canvas");
    c.width = 480;
    c.height = 360;
    const g = c.getContext("2d");
    const sky = g.createLinearGradient(0, 0, 0, 360);
    sky.addColorStop(0, "#7ec8e3");
    sky.addColorStop(1, "#d7eef5");
    g.fillStyle = sky;
    g.fillRect(0, 0, 480, 360);
    g.fillStyle = "#ffd75e";
    g.beginPath(); g.arc(380, 80, 42, 0, Math.PI * 2); g.fill();
    g.fillStyle = "#ffffff";
    g.beginPath();
    g.arc(100, 80, 26, 0, Math.PI * 2);
    g.arc(135, 72, 34, 0, Math.PI * 2);
    g.arc(175, 84, 24, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = "#79a86b";
    g.beginPath(); g.moveTo(0, 260); g.lineTo(140, 130); g.lineTo(280, 260); g.closePath(); g.fill();
    g.fillStyle = "#4f8a5b";
    g.beginPath(); g.moveTo(180, 280); g.lineTo(330, 150); g.lineTo(480, 280); g.lineTo(480, 360); g.lineTo(180, 360); g.closePath(); g.fill();
    g.fillStyle = "#3d6b48";
    g.fillRect(0, 300, 480, 60);
    setImage(c, "示例图 · 山丘日落");
  }

  // ---------------------------------------------------------------------------
  // 事件绑定
  // ---------------------------------------------------------------------------
  // 让色号数量输入框与快捷档位高亮保持一致
  function syncColorLimitChips() {
    const value = String(parseInt(el("colorLimit").value, 10) || 0);
    document.querySelectorAll("#colorLimitRow .chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.n === value);
    });
  }

  function cellFromEvent(e) {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const py = (e.clientY - rect.top) * (canvas.height / rect.height);
    const offset = el("showAxis").checked ? 1 : 0;
    return {
      x: Math.floor(px / state.cell) - offset,
      y: Math.floor(py / state.cell) - offset,
    };
  }

  function bindEvents() {
    const dropzone = el("dropzone");
    dropzone.addEventListener("click", () => el("fileInput").click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el("fileInput").click(); }
    });
    ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (e) => {
      e.preventDefault(); dropzone.classList.add("dragover");
    }));
    ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, (e) => {
      e.preventDefault(); dropzone.classList.remove("dragover");
    }));
    dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
    el("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));

    // 尺寸预设：方形板，点击时取消比例锁定
    el("presetRow").addEventListener("click", (e) => {
      const chip = e.target.closest(".chip");
      if (!chip) return;
      document.querySelectorAll("#presetRow .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      el("lockRatio").checked = false;
      el("widthInput").value = chip.dataset.w;
      el("heightInput").value = chip.dataset.h;
      updateSizeEstimate();
    });

    // 色号数量快捷档位：点击后写入输入框并高亮
    el("colorLimitRow").addEventListener("click", (e) => {
      const chip = e.target.closest(".chip");
      if (!chip) return;
      el("colorLimit").value = chip.dataset.n;
      syncColorLimitChips();
    });
    el("colorLimit").addEventListener("input", syncColorLimitChips);

    el("widthInput").addEventListener("change", syncHeightFromWidth);
    el("heightInput").addEventListener("change", syncWidthFromHeight);
    el("lockRatio").addEventListener("change", () => { if (el("lockRatio").checked) syncHeightFromWidth(); });
    el("beadSize").addEventListener("change", updateSizeEstimate);
    el("brightness").addEventListener("input", () => { el("brightnessVal").textContent = el("brightness").value; });
    el("saturation").addEventListener("input", () => { el("saturationVal").textContent = el("saturation").value; });
    el("tolerance").addEventListener("input", () => { el("toleranceVal").textContent = el("tolerance").value; });

    el("btnGenerate").addEventListener("click", generate);
    el("btnDemo").addEventListener("click", loadDemo);
    el("btnReset").addEventListener("click", () => {
      el("matchMode").value = "lab";
      el("colorLimit").value = -1;
      syncColorLimitChips();
      el("removeBg").checked = false;
      el("tolerance").value = 40;
      el("toleranceVal").textContent = "40";
      el("brightness").value = 0;
      el("saturation").value = 100;
      el("brightnessVal").textContent = "0";
      el("saturationVal").textContent = "100";
      updateSizeEstimate();
    });

    // 星露谷像素风主题（纯视觉，不影响图纸参数）
    el("btnTheme").addEventListener("click", () => {
      const on = document.body.classList.toggle("stardew");
      el("btnTheme").textContent = on ? "切换回普通主题" : "星露谷像素风";
    });

    el("zoom").addEventListener("input", () => {
      state.cell = parseInt(el("zoom").value, 10);
      if (state.grid.length) renderPattern();
    });
    el("showGrid").addEventListener("change", () => { if (state.grid.length) renderPattern(); });
    el("showAxis").addEventListener("change", () => { if (state.grid.length) renderPattern(); });
    el("showCodes").addEventListener("change", () => {
      if (el("showCodes").checked && state.cell < 22) el("zoom").value = 22;
      state.cell = parseInt(el("zoom").value, 10);
      if (state.grid.length) renderPattern();
    });

    canvas.addEventListener("mousemove", (e) => {
      if (!state.grid.length) return;
      const { x, y } = cellFromEvent(e);
      if (x < 0 || y < 0 || x >= state.width || y >= state.height) return;
      const idx = state.grid[y * state.width + x];
      const detail = idx < 0 ? "空白 / 透明（点击可添加）" : `${PALETTE[idx].code} · ${PALETTE[idx].hex}（点击可换色）`;
      el("hoverInfo").hidden = false;
      el("hoverInfo").textContent = `第 ${y + 1} 行 · 第 ${x + 1} 列 · ${detail}`;
    });
    canvas.addEventListener("mouseleave", () => { el("hoverInfo").hidden = true; });
    canvas.addEventListener("click", (e) => {
      if (!state.grid.length) return;
      const { x, y } = cellFromEvent(e);
      if (x >= 0 && y >= 0 && x < state.width && y < state.height) {
        openColorModal(y * state.width + x);
      }
    });

    el("modalClose").addEventListener("click", () => { el("colorModal").hidden = true; });
    el("colorModal").addEventListener("click", (e) => {
      if (e.target === el("colorModal")) el("colorModal").hidden = true;
    });
    el("colorSearch").addEventListener("input", (e) => renderColorGrid(e.target.value));

    el("btnCsv").addEventListener("click", exportCsv);
    el("btnPng").addEventListener("click", exportPng);
    el("btnPrint").addEventListener("click", printPattern);
  }

  // ---------------------------------------------------------------------------
  // 初始化
  // ---------------------------------------------------------------------------
  bindEvents();
  el("lockRatio").checked = false; // 默认不锁定比例，防止浏览器记住旧状态
  syncColorLimitChips();
  if (el("showCodes").checked && state.cell < 22) {
    el("zoom").value = 22;
    state.cell = 22;
  }
  updateSizeEstimate();
})();
