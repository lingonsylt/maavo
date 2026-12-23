"use strict";
// Building blocks of the page: numbers as text, elements, one shared tooltip and the graphs, which are plain SVG coloured by the style sheet.
// The page's security policy forbids style attributes, so h() sets styles through the element's style object.
const $ = (q, r = document) => r.querySelector(q), $$ = (q, r = document) => [...r.querySelectorAll(q)];
const has = v => v !== null && v !== undefined;
const int = v => Math.round(v).toLocaleString("en-US");
const one = v => v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const gib = mib => one(mib / 1024);
const many = (n, word) => int(n) + " " + word + (n === 1 ? "" : "s");
const dur = ms => ms < 1000 ? int(ms) + " ms" : ms < 60000 ? one(ms / 1000) + " s" : Math.floor(ms / 60000) + " min " + Math.floor(ms / 1000) % 60 + " s";
const span = s => s < 60 ? "less than a minute" : s < 3600 ? Math.floor(s / 60) + " min" : s < 86400 ? Math.floor(s / 3600) + " h " + Math.floor(s / 60) % 60 + " min" : Math.floor(s / 86400) + " d " + Math.floor(s / 3600) % 24 + " h";
const p2 = v => String(v).padStart(2, "0"), MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const hm = t => { const d = new Date(t * 1000); return p2(d.getHours()) + ":" + p2(d.getMinutes()); };
const dm = t => { const d = new Date(t * 1000); return d.getDate() + " " + MON[d.getMonth()]; };
const today = t => new Date(t * 1000).toDateString() === new Date().toDateString();
const when = t => (today(t) ? "" : dm(t) + ", ") + hm(t);
const sum = a => a.reduce((x, y) => x + y, 0);
const most = a => a.reduce((x, y) => Math.max(x, y), -Infinity), least = a => a.reduce((x, y) => Math.min(x, y), Infinity);
const median = a => { const b = a.filter(has).sort((x, y) => x - y), m = b.length >> 1; return !b.length ? null : b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };

function build(e, props, kids) {
  for (const k in props || {}) {
    const v = props[k];
    if (!has(v) || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "text") e.textContent = v;
    else if (k === "style") Object.assign(e.style, v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(9).filter(k => has(k) && k !== false));
  return e;
}
const h = (tag, props, ...kids) => build(document.createElement(tag), props, kids);
const s = (tag, props, ...kids) => build(document.createElementNS("http://www.w3.org/2000/svg", tag), props, kids);
const put = (q, text) => { const e = $(q); if (e.textContent !== String(text)) e.textContent = text; };

const tipBox = $("#tip");
// The mark of a request: its colour is the model, its shape the profile (filled: monitors, ring: headless, cross: neither, or not known).
function mark(cx, cy, r, cls, profile) {
  if (profile === "monitors") return s("circle", { class: "dot " + cls, cx, cy, r });
  if (profile === "headless") return s("circle", { class: "dot open " + cls, cx, cy, r: r - .2 });
  const a = r * .8;
  return s("path", { class: "dot cross " + cls, d: `M${cx - a} ${cy - a}L${cx + a} ${cy + a}M${cx - a} ${cy + a}L${cx + a} ${cy - a}` });
}
const markKey = (cls, profile) => s("svg", { class: "mark", width: 11, height: 11, "aria-hidden": "true" }, mark(5.5, 5.5, 4.5, cls, profile));

function tip(ev, rows, note) {   // rows: [class of the colour or a mark, value, what it is]; without rows: hide
  if (!rows) { tipBox.hidden = true; return; }
  tipBox.replaceChildren(...rows.map(([cls, value, name]) => h("p", null, typeof cls === "string" ? h("i", { class: "key " + cls }) : cls, h("b", { text: value }), " " + name)), note ? h("p", { class: "dim", text: note }) : "");
  tipBox.hidden = false;
  const w = tipBox.offsetWidth, x = ev.clientX, y = ev.clientY;
  tipBox.style.left = Math.max(8, x + 16 + w > innerWidth - 8 ? x - 16 - w : x + 16) + "px";
  tipBox.style.top = Math.max(8, Math.min(innerHeight - tipBox.offsetHeight - 8, y - tipBox.offsetHeight / 2)) + "px";
}
addEventListener("scroll", () => tip(), { passive: true });

// Draws again when the width changes; the returned function draws again now.
function plot(el, draw) {
  let w = 0;
  const go = () => { w = el.clientWidth; if (w) { tip(); el.replaceChildren(draw(w)); } };
  new ResizeObserver(() => { if (el.clientWidth !== w) go(); }).observe(el);
  return go;
}
const nothing = text => h("p", { class: "dim", text });
const lin = (a, b, c, d) => v => c + (v - a) / (b - a || 1) * (d - c);
const niceStep = (range, n) => { const raw = range / n, m = 10 ** Math.floor(Math.log10(raw)), k = raw / m; return (k <= 1 ? 1 : k <= 2 ? 2 : k <= 2.5 ? 2.5 : k <= 5 ? 5 : 10) * m; };
const ticks = (a, b, n) => { const st = niceStep(b - a || 1, n), out = []; for (let v = Math.ceil(a / st) * st; v <= b + st / 1e6; v += st) out.push(+v.toFixed(6)); return out; };
const kilo = v => v >= 1e6 ? +(v / 1e6).toFixed(1) + "M" : v >= 1e4 ? +(v / 1e3).toFixed(1) + "K" : v.toLocaleString("en-US");
const across = (x1, x2, y) => s("line", { class: "grid", x1, x2, y1: Math.round(y) + .5, y2: Math.round(y) + .5 });
const label = (x, y, text, cls, anchor) => s("text", { class: cls || "tick", x, y, text, "text-anchor": anchor });

// The dot closest to the pointer gets a ring and a tooltip; a click hands its request to `pick`. spots: [x, y, item]
function hover(svg, spots, say, pick) {
  const ring = s("circle", { class: "ring", r: 7, visibility: "hidden" });
  svg.append(ring);
  const near = e => {
    const b = svg.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
    let best = null, d = 900;
    for (const p of spots) { const q = (p[0] - px) ** 2 + (p[1] - py) ** 2; if (q < d) { d = q; best = p; } }
    return best;
  };
  svg.addEventListener("pointermove", e => {
    const p = near(e);
    ring.setAttribute("visibility", p ? "visible" : "hidden");
    if (!p) return tip();
    ring.setAttribute("cx", p[0]); ring.setAttribute("cy", p[1]);
    tip(e, ...say(p[2]));
  });
  svg.addEventListener("pointerleave", () => { tip(); ring.setAttribute("visibility", "hidden"); });
  svg.addEventListener("click", e => { const p = near(e); if (p) pick(p[2]); });
}

// Writing speed with one slot per request: a run of work is a group, and idle hours take no room.
// o: { rows(): [{ dt, run, start (of its run), cls, profile, newBuild }], say(row), pick(row) }
function speedByRun(el, o) {
  return plot(el, W => {
    const rows = o.rows();
    if (!rows) return nothing("Loading…");
    if (!rows.length) return nothing("No requests in this time range.");
    const H = 270, L = 34, B = 48, svg = s("svg", { width: W, height: H, role: "img", "aria-label": "Writing speed of each request, grouped by run, coloured by model and marked by profile" });
    const runs = [];
    for (const r of rows) { if (!runs.length || runs[runs.length - 1][0].run !== r.run) runs.push([]); runs[runs.length - 1].push(r); }
    const GAP = Math.min(26, (W - L) * .25 / runs.length), room = W - L - GAP * (runs.length - 1), low = Math.min(66, room * .6 / runs.length), extra = room - low * runs.length, weight = sum(runs.map(r => Math.sqrt(r.length)));
    const v = rows.map(r => r.dt), lo = Math.floor(least(v) / 20) * 20, hi = Math.max(lo + 20, Math.ceil(most(v) / 20) * 20), y = lin(lo, hi, H - B - 8, 12), levels = ticks(lo, hi, 4), spots = [];
    levels.forEach(t => svg.append(label(L - 8, y(t) + 4, int(t), "tick", "end")));
    let x = L, free = -Infinity;
    for (const run of runs) {
      const w = low + extra * Math.sqrt(run.length) / weight, at = lin(-.5, run.length - .5, x, x + w), m = median(run.map(r => r.dt)), first = run[0];
      levels.forEach(t => svg.append(across(x, x + w, y(t))));
      if (first.newBuild && x > L) svg.append(s("line", { class: "build-line", x1: x - GAP / 2, x2: x - GAP / 2, y1: 0, y2: H - B }));
      if (run.length > 1) svg.append(s("line", { class: "med", x1: x + 2, x2: x + w - 2, y1: y(m), y2: y(m) }));
      run.forEach((r, i) => { const cx = at(i), cy = y(r.dt); svg.append(mark(cx, cy, w / run.length < 4 ? 2.6 : 3.6, "write " + r.cls, r.profile)); spots.push([cx, cy, r]); });
      if (x > free) {   // with many runs only every few of them fit a label
        const roomy = w > 96, day = today(first.start) ? "" : dm(first.start);
        svg.append(label(x, H - B + 20, !day ? hm(first.start) : roomy ? day + ", " + hm(first.start) : day, "lab"), label(x, H - B + 37, (roomy ? "median " : "") + one(m)));
        free = x + (roomy ? 92 : day ? 46 : 38);
      }
      x += w + GAP;
    }
    hover(svg, spots, o.say, o.pick);
    return svg;
  });
}

// o: { rows(), x(r), y(r), label, say(row), pick(row) }; a row has cls and profile
function scatter(el, o) {
  return plot(el, W => {
    const rows = o.rows();
    if (!rows) return nothing("Loading…");
    if (!rows.length) return nothing("No such requests in this time range.");
    const H = 180, L = 42, B = 24, svg = s("svg", { width: W, height: H, role: "img", "aria-label": o.label });
    const right = most(rows.map(o.x)) * 1.02, top = most(rows.map(o.y)) * 1.06, x = lin(0, right, L, W - 6), y = lin(0, top, H - B, 6);
    ticks(0, top, 4).forEach(v => svg.append(across(L, W, y(v)), label(L - 8, y(v) + 4, kilo(v), "tick", "end")));
    ticks(0, right, W < 420 ? 3 : 5).forEach(v => svg.append(label(x(v), H - 5, kilo(v), "tick", v ? "middle" : "start")));
    const spots = rows.map(r => [x(o.x(r)), y(o.y(r)), r]);
    spots.forEach(([cx, cy, r]) => svg.append(mark(cx, cy, 3, "write " + r.cls, r.profile)));
    hover(svg, spots, o.say, o.pick);
    return svg;
  });
}

const periodClass = profile => profile === "monitors" ? "full" : profile === "headless" ? "open" : "";

// The graphics card: readings under one another on one time axis, read with one line.
// get(): { t, step, from, to, panes: [{ name, unit, top, format, v, high, only }], periods: [{ start, end, profile }], profileName(profile) } or null
// only: the heading gives the highest value alone. periods: when the engine ran, drawn as a bar per period under the panes.
function hardware(el, get) {
  return plot(el, W => {
    const d = get();
    if (!d) return nothing("Loading…");
    if (!d.t.length) return nothing("Nothing recorded in the last 24 hours.");
    const PANE = 66, R = W - 34, BAR = d.panes.length * (PANE + 30) + 24, H = BAR + 34, x = lin(d.from, d.to, 0, R), heads = [];
    const svg = s("svg", { width: W, height: H, role: "img", "aria-label": "Graphics card memory, hotspot, power and the engine’s profile over the last 24 hours" });
    d.panes.forEach((p, k) => {
      const top = k * (PANE + 30) + 22, y = lin(0, p.top, top + PANE, top), known = p.v.filter(has);
      let path = "", pen = false;
      d.t.forEach((t, i) => {   // a hole where nothing was recorded (the PC was off)
        if (!has(p.v[i]) || (i && t - d.t[i - 1] > 2.5 * d.step)) pen = false;
        if (has(p.v[i])) { path += (pen ? "L" : "M") + x(t).toFixed(1) + " " + y(p.v[i]).toFixed(1) + (pen ? "" : "h.1"); pen = true; }
      });
      const text = known.length ? (p.only ? "" : "average " + p.format(sum(known) / known.length) + ", ") + "highest " + p.format(most(p.high.filter(has))) + " " + p.unit : "unavailable", head = label(R, top - 8, text, "tick", "end");
      heads.push([head, text]);
      svg.append(across(0, R, top + PANE), across(0, R, top), label(R + 6, top + 4, p.format(p.top).replace(".0", "")), label(R + 6, top + PANE + 4, "0"), label(0, top - 8, p.name, "lab"), head, s("path", { class: "line", d: path }));
    });
    const ran = label(R, BAR - 8, "", "tick", "end");
    svg.append(label(0, BAR - 8, "Engine profile", "lab"), ran, across(0, R, BAR + 4));
    for (const p of d.periods) { const a = Math.max(0, x(p.start)); svg.append(s("rect", { class: "period " + periodClass(p.profile), x: a + .5, y: BAR + .5, width: Math.max(2, x(p.end) - a - 1), height: 7, rx: 2 })); }
    const st = W < 520 ? 21600 : 10800, off = new Date(d.from * 1000).getTimezoneOffset() * 60;
    for (let t = Math.ceil((d.from - off) / st) * st + off; t < d.to; t += st) if (x(t) > 14 && x(t) < W - 50) svg.append(label(x(t), H - 4, hm(t), "tick", "middle"));
    const cur = s("line", { class: "cursor", y1: 20, y2: BAR + 10, visibility: "hidden" });
    svg.append(cur);
    svg.addEventListener("pointermove", e => {
      const px = Math.max(0, Math.min(R, e.clientX - svg.getBoundingClientRect().left)), t = lin(0, R, d.from, d.to)(px);
      let b = 0;
      d.t.forEach((q, i) => { if (Math.abs(q - t) < Math.abs(d.t[b] - t)) b = i; });
      const ok = Math.abs(d.t[b] - t) < d.step * 1.5;
      cur.setAttribute("visibility", "visible"); cur.setAttribute("x1", px); cur.setAttribute("x2", px);
      heads.forEach(([n], k) => { const p = d.panes[k]; n.textContent = hm(t) + "  " + (ok && has(p.v[b]) ? p.format(p.v[b]) + " " + p.unit : "not recorded"); });
      const run = d.periods.find(p => t >= p.start - d.step / 2 && t <= p.end + d.step / 2);
      ran.textContent = hm(t) + "  " + (run ? d.profileName(run.profile) : "engine off");
    });
    svg.addEventListener("pointerleave", () => { cur.setAttribute("visibility", "hidden"); ran.textContent = ""; heads.forEach(([n, text]) => { n.textContent = text; }); });
    return svg;
  });
}

// The last minutes: a block per request as high as its speed, and a line under it for the reading of its prompt.
// d: { now, clock (times instead of "minutes ago"), jobs: [{ read, write, end, tps, cls }] } in seconds; write: null while it reads
function traceSvg(W, d) {
  const H = 128, SEC = W < 500 ? 120 : 300, x = lin(d.now - SEC, d.now, 0, W), X = t => Math.max(0, x(t)), jobs = d.jobs.filter(j => j.end > d.now - SEC);
  const y = lin(0, Math.max(130, most(jobs.map(j => j.tps || 0)) * 1.1), H - 28, 14), svg = s("svg", { width: W, height: H, role: "img", "aria-label": "Writing speed in the last minutes with work" });
  svg.append(across(0, W, y(100)), label(0, y(100) - 6, "100 tok/s"));
  for (const j of jobs) {
    const g = s("g", { class: j.cls }), readEnd = has(j.write) ? j.write : j.end;
    if (has(j.write) && j.tps) { const a = X(j.write), w = Math.max(3, x(j.end) - a - 1), top = y(j.tps); g.append(s("rect", { class: "fill write", x: a, y: top, width: w, height: Math.max(0, H - 30 - top), rx: 1.5 }), s("line", { class: "top", x1: a, x2: a + w, y1: top, y2: top })); }
    if (readEnd > d.now - SEC) g.append(s("rect", { class: "fill read", x: X(j.read), y: H - 26, width: Math.max(4, x(readEnd) - X(j.read)), height: 4, rx: 2 }));
    svg.append(g);
  }
  for (let m = 0; m * 60 < SEC; m++) svg.append(label(x(d.now - m * 60), H - 4, d.clock ? hm(d.now - m * 60) : m ? "−" + m + " min" : "now", "tick", m ? "middle" : "end"));
  return svg;
}
