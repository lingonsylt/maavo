"use strict";
// Small layer over uPlot (uplot.js, vendored): the dashboard's three kinds of graph, one shared tooltip, colours from the style sheet.
const Charts = (() => {
  const css = name => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();
  const tip = document.getElementById("tip");
  const all = new Set();
  const node = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

  function showTip(u, rows, note) {
    const c = u.cursor;
    if (!rows || c.left < 0) { tip.hidden = true; return; }
    tip.replaceChildren(...rows.map(([color, value, name]) => {
      const p = node("p"), key = node("i");
      key.style.background = css(color);
      p.append(key, node("b", "", value), " " + name);
      return p;
    }), node("p", "muted", note));
    tip.hidden = false;
    const r = u.over.getBoundingClientRect(), w = tip.offsetWidth, x = r.left + c.left;
    tip.style.left = Math.max(8, x + 14 + w > innerWidth - 8 ? x - 14 - w : x + 14) + "px";
    tip.style.top = Math.max(8, r.top + Math.min(c.top, r.height - tip.offsetHeight / 2) - tip.offsetHeight / 2) + "px";
  }

  const stamp = (t, withDay) => new Date(t * 1000).toLocaleString([], withDay ? { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false } : { hour: "2-digit", minute: "2-digit", hour12: false });
  const compact = v => Math.abs(v) >= 1e6 ? +(v / 1e6).toFixed(1) + "M" : Math.abs(v) >= 1e4 ? +(v / 1e3).toFixed(1) + "K" : v.toLocaleString("en-US");
  // Time axis in 24-hour local time, the day under the first tick of each day.
  function timeTicks(u, ticks) {
    let day = "";
    const long = ticks.length > 1 && ticks[1] - ticks[0] >= 86400;
    return ticks.map(t => {
      const d = new Date(t * 1000), name = d.toLocaleDateString([], { day: "numeric", month: "short" });
      if (long) return name;
      const first = name !== day;
      day = name;
      return stamp(t, false) + (first ? "\n" + name : "");
    });
  }

  // o: { height?, x: "time" | "number" | "day", xRange?, xNote?(v), y: { min?, max?, none? (top of an empty graph) }, series: [{ color, kind: "line"|"area"|"dots"|"bars", name, format?, gap? }],
  //      nearest: true for clouds of dots, marks: [{ x, label }], tip(i): [rows, note] }
  function make(el, o) {
    let u = null, data = null, opts = o;
    const observer = new ResizeObserver(() => { if (u && el.clientWidth) u.setSize({ width: el.clientWidth, height: el.clientHeight }); });
    observer.observe(el);

    function build() {
      if (u) { u.destroy(); u = null; }
      el.replaceChildren();
      if (!data || !el.clientWidth) return;
      const muted = css("muted"), line = css("line"), panel = css("panel");
      const axis = { stroke: muted, font: "12px system-ui, sans-serif", ticks: { show: false }, border: { show: false } };
      const dots = opts.nearest ? (u, si) => {   // the dot closest to the pointer, not only the closest in x
        const { left, top } = u.cursor;
        if (left < 0) return null;
        let best = null, dist = 40 * 40;
        const xs = u.data[0], ys = u.data[opts.nearestSeries || 1];
        for (let i = 0; i < xs.length; i++) {
          if (ys[i] == null) continue;
          const dx = u.valToPos(xs[i], "x") - left, dy = u.valToPos(ys[i], "y") - top, d = dx * dx + dy * dy;
          if (d < dist) { dist = d; best = i; }
        }
        return best;
      } : null;
      let hit = null;
      u = new uPlot({
        width: el.clientWidth, height: el.clientHeight,
        padding: [8, 22, 0, 0],
        legend: { show: false },
        cursor: {
          y: false, x: !opts.nearest && opts.x !== "day", drag: { x: false, y: false },
          points: { size: 9, width: 2, stroke: () => panel, fill: (u, i) => css(opts.series[i - 1].color) },
          ...(dots ? { dataIdx: (u, si, idx) => { if (si === 1 || hit === undefined) hit = dots(u, si); return si === (opts.nearestSeries || 1) ? hit : null; } } : {}),
        },
        scales: {
          x: { time: false, range: opts.xRange || ((u, a, b) => opts.x === "day" ? [-0.5, u.data[0].length - 0.5] : a === b ? [a - 1, b + 1] : opts.x === "number" ? [0, b * 1.03] : [a, b]) },
          y: { range: (u, a, b) => { const top = opts.y.max !== undefined ? opts.y.max : b ? b * 1.08 : opts.y.none || 1, low = opts.y.min !== undefined ? opts.y.min : 0; return [low, Math.max(top, low + 1)]; } },
        },
        axes: [
          { ...axis, grid: { show: false }, space: opts.x === "day" ? 60 : 70, size: opts.x === "time" ? 40 : 28, gap: 6,
            incrs: opts.x === "time" ? [60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 345600, 604800, 1209600, 2592000, 7776000, 31536000] : opts.x === "day" ? [1, 2, 5, 7, 14, 30, 60, 90, 180, 365] : undefined,
            splits: opts.x === "time" ? (u, ai, min, max, incr) => {   // on round local times
              const off = new Date(min * 1000).getTimezoneOffset() * 60, out = [];
              for (let t = Math.ceil((min - off) / incr) * incr + off; t <= max; t += incr) out.push(t);
              return out;
            } : undefined,
            values: opts.x === "time" ? timeTicks : (u, t) => t.map(v => opts.x === "day" ? (Number.isInteger(v) && opts.days[v] ? opts.days[v] : "") : compact(v)) },
          { ...axis, grid: { stroke: line, width: 1 }, size: 46, space: 40, values: (u, t) => t.map(compact) },
        ],
        series: [{}, ...opts.series.map(s => {
          const c = css(s.color);
          if (s.kind === "dots") return { stroke: c, paths: () => null, points: { show: true, size: 7, width: 0, fill: c + (s.faint ? "70" : "a0") } };
          if (s.kind === "bars") return { stroke: panel, width: 2, fill: c, points: { show: false }, paths: uPlot.paths.bars({ size: [0.6, 26], radius: [0.12, 0] }) };
          return { stroke: c, width: 2, fill: s.kind === "area" ? c + "24" : undefined, spanGaps: !!s.span, points: { show: s.lone ? (u, si, i0, i1) => i1 - i0 < 3 : false } };
        })],
        hooks: {
          setCursor: [u => { const i = opts.nearest ? hit : u.cursor.idx; const r = i == null || u.cursor.left < 0 ? null : opts.tip(i); showTip(u, r && r[0], r && r[1]); }],
          drawClear: [u => {   // under the data: the marks
            if (!opts.marks || !opts.marks.length) return;
            const { ctx, bbox } = u, px = devicePixelRatio;
            let free = -Infinity;
            ctx.save();
            ctx.strokeStyle = muted; ctx.fillStyle = muted; ctx.globalAlpha = .8;
            ctx.font = 11 * px + "px system-ui, sans-serif"; ctx.textBaseline = "top"; ctx.lineWidth = px; ctx.setLineDash([4 * px, 4 * px]);
            for (const m of opts.marks) {
              const x = Math.round(u.valToPos(m.x, "x", true));
              if (x < bbox.left || x > bbox.left + bbox.width) continue;
              ctx.beginPath(); ctx.moveTo(x, bbox.top); ctx.lineTo(x, bbox.top + bbox.height); ctx.stroke();
              const w = ctx.measureText(m.label).width, right = x + w + 6 * px > bbox.left + bbox.width, at = right ? x - w - 4 * px : x + 4 * px;
              if (at > free) { ctx.fillText(m.label, at, bbox.top); free = at + w + 8 * px; }
            }
            ctx.restore();
          }],
        },
      }, data, el);
      u.over.addEventListener("mouseleave", () => { tip.hidden = true; });
    }

    const chart = {
      set(d, change) {   // d: uPlot columns, or null for "nothing yet"
        if (change) opts = { ...opts, ...change };
        const empty = !d || !d[0].length;
        if (empty) { data = null; build(); el.replaceChildren(node("p", "empty muted", opts.empty || "No data in this time range")); return; }
        const rebuild = !u || change;
        data = d;
        if (rebuild) build(); else u.setData(data);
      },
      redraw: () => { if (data) build(); },
    };
    all.add(chart);
    return chart;
  }
  // The colours are painted on a canvas: paint again when the device switches between dark and light, or the page gets visible at another size.
  matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => all.forEach(c => c.redraw()));
  addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });
  return { make, stamp, compact, node };
})();
