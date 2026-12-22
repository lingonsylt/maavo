"use strict";
const $ = id => document.getElementById(id);
const el = Charts.node;
const int = v => Math.round(v).toLocaleString("en-US");
const requests = n => int(n) + (n === 1 ? " request" : " requests");
const one = v => v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const gib = mib => one(mib / 1024) + " GiB";
const has = v => v !== null && v !== undefined;
const put = (id, text) => { const e = $(id); if (e.textContent !== text) e.textContent = text; };
const speed = (id, v, digits = one) => { put(id, has(v) ? digits(v) : "–"); $(id).title = has(v) ? v + " tok/s" : ""; };
const time = ms => ms < 1000 ? int(ms) + " ms" : ms < 60000 ? one(ms / 1000) + " s" : Math.floor(ms / 60000) + " min " + Math.floor(ms / 1000) % 60 + " s";
const span = s => s < 3600 ? Math.floor(s / 60) + " min" : s < 86400 ? Math.floor(s / 3600) + " h " + Math.floor(s / 60) % 60 + " min" : Math.floor(s / 86400) + " d " + Math.floor(s / 3600) % 24 + " h";
const bar = (id, part, warn) => { $(id).style.width = Math.min(100, Math.max(0, part * 100)) + "%"; $(id).className = warn ? "warn" : ""; };
const when = t => {
  const d = new Date(t * 1000), clock = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  return d.toDateString() === new Date().toDateString() ? clock : d.toLocaleDateString([], { day: "numeric", month: "short" }) + " " + clock;
};
const SHORT_PROMPT = 512;   // every prefill has a fixed cost, so the speed of a few tokens says little
const encodeMs = r => r.timing.pf_encode_ms || 0;   // the image encoder works inside the prefill time
const shortPrompt = r => r.prompt - r.reused < SHORT_PROMPT;
const endings = { stop: "finished", length: "hit the token limit", tool_calls: "tool call", cancelled: "cancelled", error: "failed" };

function facts(dl, list) {
  dl.replaceChildren(...list.map(([name, value, wide]) => {
    const d = el("div", wide ? "wide" : "");
    d.append(el("dt", "", name), el("dd", "", has(value) && value !== "" ? value : "unavailable"));
    return d;
  }));
}
const ratio = (t, part, whole) => has(t[part]) && t[whole] > 0 ? one(100 * t[part] / t[whole]) + " %" : null;

let localNotice = "";   // about this page's own request to the dashboard
function showStatus(s) {
  const e = s.engine, busy = s.active.length > 0, c = s.control, starting = c && c.job && c.job.running;
  const off = !c || c.note ? "Engine not answering: it is off or still loading"
    : c.unit === "waiting" ? "Waiting for the graphics card: another job is using it"
    : c.unit === "running" ? "Loading the model…" : c.unit === "stopping" ? "Stopping…" : starting ? "Starting…" : "Engine is off";
  const words = {
    on: (busy ? "Working" : "Ready") + " · " + e.model,
    off,
    no_metrics: "Engine is running, but without live numbers",
    error: "Engine answered with a problem: " + e.detail,
  };
  put("status-text", words[e.status] || "Unknown");
  $("status").dataset.s = e.status === "on" ? (busy ? "busy" : "on") : e.status === "off" && !(c && (c.unit === "waiting" || c.unit === "running" || starting)) ? "off" : "warn";
  put("uptime", e.status === "on" ? "up " + span(s.t - e.started) : "");
  const notes = [];
  if (e.status === "no_metrics") notes.push("The running engine is an older build. Live numbers start after it is updated and restarted.");
  if (s.history_error) notes.push("History cannot be saved: " + s.history_error);
  if (e.queued > 0) notes.push(int(e.queued) + (e.queued === 1 ? " request is" : " requests are") + " waiting.");
  if (c && c.mode === "headless" && c.monitors) notes.push("A monitor is connected but the engine runs in headless mode. Restart it in automatic mode.");
  if (c && c.job && c.job.action !== "stop" && !c.job.running && !c.job.ok && c.unit === "stopped" && s.engine.status === "off") notes.push("The last start did not work. Open Engine to see why.");
  if (localNotice) notes.push(localNotice);
  $("notice").hidden = notes.length === 0;
  put("notice", notes.join(" "));
}

function showSpeeds(s) {
  speed("live", s.live_tps);
  if (!has(s.live_tps) && !s.active.length) put("live", "Idle");
  $("live").nextElementSibling.hidden = !has(s.live_tps);
  $("live").className = has(s.live_tps) ? "" : "idle";
  put("live-note", has(s.live_tps) ? "over the last 2 seconds" : !s.active.length ? "no request running" : s.active.some(a => a.phase === "decode") ? "measuring…" : "processing the prompt");
  const l = s.last;
  speed("last-tps", l && l.decode_tps);
  speed("pre-tps", l && l.prefill_tps, int);
  if (l) {
    put("last-note", int(l.generated) + " tokens, " + when(l.t) + (l.in_averages ? "" : " (short reply)"));
    put("pre-note", l.generated < 1 ? "ended before the reply" : int(l.prompt - l.reused) + " tokens in " + time(l.prefill_ms - encodeMs(l)) + (shortPrompt(l) ? " (few tokens)" : ""));
    $("pre-tps").className = shortPrompt(l) ? "idle" : "";
    $("last-tps").className = l.in_averages ? "" : "idle";
  } else put("last-note", "no requests yet");
  speed("day-tps", s.day.decode_tps);
  put("day-note", int(s.day.counted) + " of " + requests(s.day.requests));
  $("day-note").title = "Replies under " + s.min_tokens + " tokens are left out";
}

const jobs = new Map();   // request id -> its elements: kept between updates, so that the button can be clicked and keeps the focus
function newJob(id) {
  const d = el("div", "job"), j = { box: d, what: el("p"), cancel: el("button"), meter: el("div", "meter"), fill: el("i"), note: el("p", "muted") };
  j.cancel.type = "button";
  j.cancel.dataset.cancel = id;
  j.cancel.setAttribute("aria-label", "Cancel this request");
  j.meter.append(j.fill);
  d.append(j.what, j.cancel, j.meter, j.note);
  return j;
}
const text = (e, t) => { if (e.textContent !== t) e.textContent = t; };
function showActive(s) {
  if (s.engine.started !== askedOf) { askedOf = s.engine.started; asked.clear(); }
  $("active").hidden = s.active.length === 0;
  for (const [id, j] of jobs) if (!s.active.some(a => a.id === id)) { j.box.remove(); jobs.delete(id); asked.delete(id); }
  for (const a of s.active) {
    if (!jobs.has(a.id)) { jobs.set(a.id, newJob(a.id)); $("active").append(jobs.get(a.id).box); }
    const j = jobs.get(a.id), reading = a.phase === "prefill";
    text(j.what, reading ? "Reading the prompt: " + (has(a.prefilled) ? int(a.prefilled) + " of " : "") + int(a.prompt) + " tokens" : "Writing: " + int(a.generated) + " tokens so far");
    text(j.cancel, asked.has(a.id) ? "Cancelling…" : "Cancel");
    j.cancel.disabled = asked.has(a.id);
    j.meter.hidden = !(reading && has(a.prefilled));
    j.fill.style.width = has(a.prefilled) ? 100 * a.prefilled / a.prompt + "%" : "0";
    text(j.note, ["prompt " + int(a.prompt), has(a.reused) ? int(a.reused) + " reused" : "reuse unknown", time(a.elapsed_ms) + " so far"].join(" · "));
  }
}

function showMeters(s) {
  const cur = s.active[0], l = s.last && s.last.generated > 0 ? s.last : null, ctx = s.engine.context;
  const used = cur ? (cur.phase === "prefill" && has(cur.prefilled) ? cur.prefilled : cur.prompt + cur.generated) : l ? l.prompt + l.generated : null;
  put("ctx-title", cur ? "Context used" : "Context, last request");
  put("ctx-text", has(used) ? int(used) + " tokens" : "–");
  bar("ctx-bar", has(used) && ctx > 0 ? used / ctx : 0, ctx > 0 && used / ctx > 0.9);
  put("ctx-note", ctx > 0 ? "of " + int(ctx) : "limit unknown while the engine is off");
  const g = s.gpu, why = g.note || "–";
  const free = has(g.vram_used_mib) ? g.vram_total_mib - g.vram_used_mib : null;
  put("vram-text", has(free) ? gib(free) : "–");
  bar("vram-bar", has(free) ? g.vram_used_mib / g.vram_total_mib : 0, has(free) && free < 512);
  put("vram-note", has(free) ? gib(g.vram_used_mib) + " of " + gib(g.vram_total_mib) + " used" : why);
  put("temp-text", has(g.temp_junction) ? int(g.temp_junction) + " °C" : "–");
  bar("temp-bar", has(g.temp_junction) ? g.temp_junction / 110 : 0, g.temp_junction >= 100);
  put("temp-note", has(g.temp_junction) ? "memory " + (has(g.temp_mem) ? int(g.temp_mem) + " °C" : "unavailable") : why);
  put("power-text", has(g.power_w) ? int(g.power_w) + " W" : "–");
  bar("power-bar", has(g.power_w) && g.power_cap_w ? g.power_w / g.power_cap_w : 0);
  put("power-note", has(g.power_w) ? (has(g.power_cap_w) ? "of " + int(g.power_cap_w) + " W, " : "") + "load " + (has(g.busy) ? int(g.busy) + " %" : "unavailable") : why);
}

function showFacts(s) {
  const g = s.gpu, t = s.last ? s.last.timing : {}, unit = (v, u, f = int) => has(v) ? f(v) + " " + u : null;
  facts($("facts"), [
    ["GPU temperature", unit(g.temp_edge, "°C")],
    ["GPU clock", unit(g.sclk_mhz, "MHz")],
    ["Memory clock", unit(g.mclk_mhz, "MHz")],
    ["System memory free", has(s.ram.available_mib) ? gib(s.ram.available_mib) + " of " + gib(s.ram.total_mib) : null],
    ["Draft tokens accepted, last request", ratio(t, "dec_accepted", "dec_drafted")],
    ["Expert cache hits, last request", ratio(t, "dec_expert_hits", "dec_expert_selections")],
    ["Sessions kept, last request", has(t.sessions) ? int(t.sessions) : null],
    ["Engine mode", s.control && s.control.mode ? s.control.mode : null],
    ["Engine build", s.engine.build],
    ["Engine setup", s.engine.backend, true],
  ]);
}

function requestRow(r) {
  const d = el("details"), sum = el("summary", "row");
  const tps = el("span", r.in_averages ? "" : "short", has(r.decode_tps) ? one(r.decode_tps) : "–");
  if (!r.in_averages) tps.title = "Short reply: left out of averages";
  sum.append(el("span", "", when(r.t)), el("span", "", int(r.prompt)), el("span", "", int(r.reused)), el("span", "", int(r.generated)),
    el("span", shortPrompt(r) ? "short" : "", has(r.prefill_tps) ? int(r.prefill_tps) : "–"), tps);
  d.append(sum);
  d.addEventListener("toggle", () => {
    if (!d.open || d.childElementCount > 1) return;
    const dl = el("dl"), stages = el("div", "stages");
    // where the time went, in the colours of the legend below it
    const parts = [["Waited in queue", r.queue_ms, "muted"], ["Preparation", r.setup_ms, "yellow"], ["Images", encodeMs(r), "violet"], ["Prefill", r.prefill_ms - encodeMs(r), "aqua"], ["Generation", r.decode_ms, "blue"]].filter(p => p[1] > 0);
    stages.append(...parts.map(([, ms, color]) => { const i = el("i"); i.style.flex = ms + " 1 0"; i.style.background = "var(--" + color + ")"; return i; }));
    d.append(stages, legend(parts.map(([name, , color]) => [color, name, "box"])));
    facts(dl, [
      ["Ended", endings[r.finish] || r.finish], ["Reused from earlier", int(r.reused) + " tokens"],
      ["Waited in queue", time(r.queue_ms)], ["Preparation", time(r.setup_ms)], ...(r.timing.images ? [["Images", int(r.timing.images) + " (" + int(r.timing.image_tokens) + " tokens)"], ["Reading new images", time(encodeMs(r))]] : []),
      ["Prefill", time(r.prefill_ms - encodeMs(r))], ["Generation", time(r.decode_ms)], ["Total", time(r.total_ms)],
      ["Prefill speed", has(r.prefill_tps) ? int(r.prefill_tps) + " tok/s" : "–"],
      ["Draft tokens accepted", ratio(r.timing, "dec_accepted", "dec_drafted")], ["Expert cache hits", ratio(r.timing, "dec_expert_hits", "dec_expert_selections")],
      ["Session", r.session], ["Model", modelName(r.model)], ["Engine build", r.source === "import" ? "unknown (imported from the log)" : r.build],
    ]);
    d.append(dl);
  });
  return d;
}

let newest = null, oldest = 0, listed = new Set(), round = 0;
const PAGE = 20;
async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}
async function loadRequests(before) {
  const mine = before ? round : ++round;
  const list = await getJson("/api/requests?limit=" + PAGE + "&before=" + before);
  if (mine !== round) return;   // the list was started anew meanwhile
  const fresh = list.filter(r => !listed.has(r.id)), box = $("requests");
  if (before) box.append(...fresh.map(requestRow));
  else if (fresh.length < list.length) box.prepend(...fresh.map(requestRow));   // new ones on top: opened rows and older pages stay
  else {
    listed.clear();
    box.replaceChildren(...(list.length ? list.map(requestRow) : [el("p", "muted", "No requests recorded yet")]));
  }
  const reset = listed.size === 0;
  fresh.forEach(r => listed.add(r.id));
  if ((before || reset) && list.length) { oldest = list[list.length - 1].id; $("older").hidden = list.length < PAGE; }
}
$("older").addEventListener("click", () => loadRequests(oldest).catch(e => { localNotice = "Cannot load older requests: " + e.message; if (state) showStatus(state); }));

// ---- graphs ----
function legend(items) {
  const p = el("p", "legend");
  p.append(...items.map(([color, name, kind]) => { const s = el("span"), i = el("i", kind || ""); if (kind !== "dash") i.style.background = "var(--" + color + ")"; s.append(i, name); return s; }));
  return p;
}
function card(title, options) {   // a graph with its title, one line of numbers and, for more than one series, a legend
  const c = el("div", "card chart" + (options.full ? " full" : "")), note = el("p", "muted"), plot = el("div", "plot");
  c.append(el("h3", "", title), note);
  if (options.legend) c.append(legend(options.legend));
  c.append(plot);
  $("charts").append(c);
  const chart = Charts.make(plot, options);
  return { set: (data, change, text) => { chart.set(data, change); if (note.textContent !== text) note.textContent = text; } };
}
const extent = a => { let lo = Infinity, hi = -Infinity, sum = 0, n = 0; for (const v of a) if (has(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); sum += v; n++; } return n ? { lo, hi, mean: sum / n, n } : null; };
const median = a => { const b = [...a].sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
const AROUND = 4;   // the trend line: median of the request, the 4 before it and the 4 after it
const views = {
  speed: card("Generation speed", { full: true, x: "time", y: {}, nearest: true, series: [{ color: "blue", kind: "dots", faint: true }, { color: "blue", kind: "line" }],
    legend: [["blue", "One request", "box"], ["blue", "Median of 9 neighbouring requests"], ["muted", "Engine build or model changed", "dash"]] }),
  context: card("Generation speed by context size", { x: "number", y: {}, nearest: true, series: [{ color: "blue", kind: "dots" }] }),
  prefill: card("Prefill speed by prompt size", { x: "number", y: {}, nearest: true, series: [{ color: "aqua", kind: "dots" }] }),
  hits: card("Drafts accepted and expert cache hits", { x: "time", y: { min: 0, max: 100 }, series: [{ color: "orange", kind: "line", span: true, lone: true }, { color: "aqua", kind: "line", span: true, lone: true }],
    legend: [["orange", "Draft tokens accepted, %"], ["aqua", "Expert cache hits, %"]], empty: "Requests in this time range have no such numbers" }),
  generated: card("Tokens written per day", { x: "day", y: {}, series: [{ color: "blue", kind: "bars" }] }),
  prompts: card("Prompt tokens per day", { x: "day", y: {}, series: [{ color: "violet", kind: "bars" }, { color: "aqua", kind: "bars" }], legend: [["aqua", "Processed", "box"], ["violet", "Reused from earlier", "box"]] }),
  memory: card("Graphics memory used", { x: "time", y: {}, series: [{ color: "violet", kind: "area" }] }),
  heat: card("Graphics card temperature", { x: "time", y: {}, series: [{ color: "orange", kind: "line" }, { color: "aqua", kind: "line" }], legend: [["orange", "Hotspot, °C"], ["aqua", "Memory, °C"]] }),
  power: card("Graphics card power", { x: "time", y: {}, series: [{ color: "yellow", kind: "area" }] }),
};

function everyDay(d) {   // days without requests get a zero, so that neighbours on the graph are neighbours
  const out = { day: [], requests: [], processed: [], reused: [], generated: [], decode_ms: [] }, pad = v => String(v).padStart(2, "0");
  for (let i = 0; i < d.day.length; i++) {
    for (const x = new Date((i ? d.day[i - 1] : d.day[0]) + "T12:00"); i;) {
      x.setDate(x.getDate() + 1);
      const name = x.getFullYear() + "-" + pad(x.getMonth() + 1) + "-" + pad(x.getDate());
      if (name >= d.day[i]) break;
      for (const k in out) out[k].push(k === "day" ? name : 0);
    }
    for (const k in out) out[k].push(d[k][i]);
  }
  return out;
}

function drawGraphs(g) {
  const r = g.requests, n = r.t.length, all = r.t.map((_, i) => i), size = i => r.prompt[i] + r.generated[i];
  const about = i => when(r.t[i]) + " · prompt " + int(r.prompt[i]) + ", wrote " + int(r.generated[i]) + " tokens" + (r.model[i] ? " · " + modelName(r.model[i]) : "") + (r.build[i] ? " · build " + r.build[i].slice(0, 7) : "");
  const e = extent(r.decode_tps), marks = [];
  let build = "", model = "";   // "": imported from the log, not known
  for (let i = 0; i < n; i++) {
    const changes = [];
    if (model && r.model[i] && r.model[i] !== model) changes.push(modelName(r.model[i]));
    if (build && r.build[i] && r.build[i] !== build) changes.push(r.build[i].replace(/^([0-9a-f]{7})[0-9a-f]*/, "$1"));
    if (changes.length) marks.push({ x: r.t[i], label: changes.join(" · ") });
    build = r.build[i] || build;
    model = r.model[i] || model;
  }
  const trend = all.map(i => median(r.decode_tps.slice(Math.max(0, i - AROUND), i + AROUND + 1).filter(has)));
  views.speed.set([r.t, r.decode_tps, trend], { marks, tip: i => [[["blue", one(r.decode_tps[i]) + " tok/s", "this request"], ["blue", one(trend[i]) + " tok/s", "median nearby"]], about(i)] },
    e ? "tok/s · " + (r.total > n ? "newest " + int(e.n) + " of " + requests(r.total) : requests(e.n)) + ", from " + one(e.lo) + " to " + one(e.hi) + ", median " + one(median(r.decode_tps.filter(has))) + " · replies under 32 tokens are left out" : "tok/s");
  const bySize = all.filter(i => has(r.decode_tps[i])).sort((a, b) => size(a) - size(b));
  views.context.set([bySize.map(size), bySize.map(i => r.decode_tps[i])], { tip: k => [[["blue", one(r.decode_tps[bySize[k]]) + " tok/s", "at " + int(size(bySize[k])) + " tokens"]], about(bySize[k])] },
    "tok/s · context at the end of the reply, in tokens");
  const done = i => r.prompt[i] - r.reused[i], byPrompt = all.filter(i => has(r.prefill_tps[i]) && done(i) >= SHORT_PROMPT).sort((a, b) => done(a) - done(b));
  views.prefill.set([byPrompt.map(done), byPrompt.map(i => r.prefill_tps[i])], { tip: k => [[["aqua", int(r.prefill_tps[byPrompt[k]]) + " tok/s", "for " + int(done(byPrompt[k])) + " tokens"]], about(byPrompt[k])] },
    "tok/s · prompt tokens processed, without reused ones · from " + SHORT_PROMPT + " tokens");
  const known = all.filter(i => has(r.accepted[i]) || has(r.cache_hits[i])), pct = v => has(v) ? one(v) + " %" : "–";
  const a = extent(known.map(i => r.accepted[i])), h = extent(known.map(i => r.cache_hits[i]));
  views.hits.set([known.map(i => r.t[i]), known.map(i => r.accepted[i]), known.map(i => r.cache_hits[i])],
    { tip: k => [[["orange", pct(r.accepted[known[k]]), "drafts accepted"], ["aqua", pct(r.cache_hits[known[k]]), "cache hits"]], about(known[k])] },
    a || h ? "Mean per request: " + pct(a && a.mean) + " accepted, " + pct(h && h.mean) + " hits" : "per request");

  const d = everyDay(g.days), names = d.day.map(x => new Date(x + "T12:00").toLocaleDateString([], { day: "numeric", month: "short" })), xs = d.day.map((_, i) => i);
  const sum = c => c.reduce((x, y) => x + y, 0);
  views.generated.set([xs, d.generated], { days: names, tip: i => [[["blue", int(d.generated[i]), "tokens written"]], names[i] + " · " + requests(d.requests[i]) + " · " + time(d.decode_ms[i]) + " of writing"] },
    int(sum(d.generated)) + " tokens in " + requests(sum(d.requests)) + " · whole days, the last one so far");
  views.prompts.set([xs, d.processed.map((v, i) => v + d.reused[i]), d.processed], { days: names, tip: i => [[["aqua", int(d.processed[i]), "processed"], ["violet", int(d.reused[i]), "reused"]], names[i]] },
    sum(d.reused) + sum(d.processed) > 0 ? one(100 * sum(d.reused) / (sum(d.reused) + sum(d.processed))) + " % did not need processing again" : "tokens");

  const s = g.samples, t = [], from = [];
  s.t.forEach((x, i) => {   // a hole where nothing was recorded (the PC was off)
    if (i && x - s.t[i - 1] > 2.5 * s.step) { t.push(s.t[i - 1] + s.step); from.push(-1); }
    t.push(x); from.push(i);
  });
  const col = c => from.map(i => i < 0 ? null : c[i]), at = i => when(t[i]) + (s.step > 10 ? " · average of " + time(s.step * 1000) : "");
  const v = (c, i, unit, f = int) => from[i] < 0 || !has(c[from[i]]) ? "–" : f(c[from[i]]) + unit;
  const vram = extent(s.vram_used), vramTop = extent(s.vram_used_max), power = extent(s.power), powerTop = extent(s.power_max), hot = extent(s.junction), hotTop = extent(s.junction_max), memTop = extent(s.mem_max);
  const week = " · kept for 7 days";
  views.memory.set([t, col(s.vram_used).map(x => has(x) ? x / 1024 : null)], { tip: i => [[["violet", v(s.vram_used, i, "", gib), "used"]], at(i)] }, vram ? "GiB · average " + one(vram.mean / 1024) + ", highest " + one(vramTop.hi / 1024) + week : "GiB" + week);
  views.heat.set([t, col(s.junction), col(s.mem)], { tip: i => [[["orange", v(s.junction, i, " °C"), "hotspot"], ["aqua", v(s.mem, i, " °C"), "memory"]], at(i)] },
    hot ? "Highest: hotspot " + int(hotTop.hi) + " °C" + (memTop ? ", memory " + int(memTop.hi) + " °C" : "") + week : "°C" + week);
  views.power.set([t, col(s.power)], { tip: i => [[["yellow", v(s.power, i, " W"), "average"], ["yellow", v(s.power_max, i, " W"), "highest"]], at(i) + " · load " + v(s.busy, i, " %")] }, power ? "W · average " + int(power.mean) + ", highest " + int(powerTop.hi) + week : "W" + week);
}

let hours = 24, graphsAt = 0, graphRound = 0;
try { hours = Number(localStorage.getItem("hours") ?? 168); } catch { hours = 168; }
async function loadGraphs() {
  graphsAt = Date.now();
  const mine = ++graphRound;
  document.querySelectorAll("#ranges button").forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.hours) === hours)));
  $("charts").classList.add("loading");
  try {
    const g = await getJson("/api/graphs?hours=" + hours);
    if (mine === graphRound) drawGraphs(g);
  } catch (e) {
    graphsAt = Date.now() - 50000;   // again in 10 s
    localNotice = "Cannot load the graphs: " + e.message;
    return;
  } finally { if (mine === graphRound) $("charts").classList.remove("loading"); }
  if (localNotice.startsWith("Cannot load the graphs")) localNotice = "";
}
$("ranges").addEventListener("click", e => {
  if (!e.target.dataset.hours) return;
  hours = Number(e.target.dataset.hours);
  try { localStorage.setItem("hours", hours); } catch { /* private window: not remembered */ }
  loadGraphs();
});

// The live graph: the last 5 minutes, from the dashboard's memory first and then from every update.
const LIVE = 300, live = { t: [], v: [] };
const liveChart = Charts.make($("chart-live"), { x: "time", y: { none: 100 }, series: [{ color: "blue", kind: "area", lone: true }], xRange: () => [live.now - LIVE, live.now],
  tip: i => [[["blue", has(live.v[i]) ? one(live.v[i]) + " tok/s" : "idle", ""]], new Date(live.t[i] * 1000).toLocaleTimeString([], { hour12: false })] });
let liveLoaded = false;
async function loadLive() {
  try {
    const h = await getJson("/api/live");
    const last = h.t.length ? h.t[h.t.length - 1] : 0, later = live.t.findIndex(t => t > last);
    live.t = h.t.concat(later < 0 ? [] : live.t.slice(later));
    live.v = h.tps.concat(later < 0 ? [] : live.v.slice(later));
  } catch { /* the updates fill it */ }
  liveLoaded = true;
  if (state) showLive(state);
}
function showLive(s) {
  if (!live.t.length || s.t > live.t[live.t.length - 1]) { live.t.push(s.t); live.v.push(has(s.live_tps) ? s.live_tps : null); }
  while (live.t.length > 2 && live.t[0] < s.t - LIVE - 10) { live.t.shift(); live.v.shift(); }
  live.now = s.t;
  if (liveLoaded) liveChart.set([live.t, live.v]);
}

// ---- controls ----
const asked = new Set();   // requests with a cancel under way
let askedOf = 0;           // the engine process they belong to: another one counts from 1 again
async function control(body) {
  const r = await fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let message = "HTTP " + r.status;
  try { message = (await r.json()).message; } catch { /* keep the status */ }
  return { status: r.status, message };
}
$("active").addEventListener("click", async e => {
  const id = Number(e.target.dataset.cancel);
  if (!id || asked.has(id) || !confirm("Cancel this request? The program that sent it gets the text written so far.")) return;
  asked.add(id);
  if (state) showActive(state);
  let r;
  try { r = await control({ action: "cancel", id }); } catch (x) { r = { status: 0, message: x.message }; }
  localNotice = r.status === 200 ? "" : "Not cancelled: " + r.message;
  if (r.status !== 200) asked.delete(id);
  if (state) showStatus(state);
});

let sure = null, unsure = false, sending = false, answer = "";   // sure: the action that waits for a second click because a request is running
const running = s => s.engine.status !== "off" || (s.control && (s.control.unit === "running" || s.control.unit === "waiting"));
const modelName = id => { const m = state && state.control && (state.control.models || []).find(m => m.id === id); return m ? m.label : id; };
const picked = name => { const e = document.querySelector("input[name=" + name + "]:checked"); return e ? e.value : ""; };
let offered = "";   // the models the choice was built from
function showModels(c) {   // only worth asking when there are two tested models on the disk
  const box = $("engine-models"), list = c.models || [], now = JSON.stringify([list, c.model]);
  box.hidden = list.length < 2;
  if (now === offered) return;
  offered = now;
  box.querySelectorAll("label").forEach(e => e.remove());
  const chosen = list.some(m => m.name === c.model) ? c.model : list.length ? list[0].name : "";
  for (const m of list) {
    const label = el("label"), radio = el("input"), text = el("span", "", m.label);
    radio.type = "radio"; radio.name = "model"; radio.value = m.name; radio.checked = m.name === chosen;
    if (m.name === c.model) text.append(el("small", "", "Loaded now"));
    label.append(radio, text);
    box.append(label);
  }
}
function showEngine(s) {
  const c = s.control;
  $("engine-open").hidden = !c;
  if (!c || !$("engine").open) return;
  const on = running(s), job = c.job, starting = !!(job && job.running), mode = picked("mode");
  put("engine-state", $("status-text").textContent + (on && c.mode ? " · " + c.mode + " mode" : ""));
  showModels(c);
  const known = c.unit && !c.note;
  put("mode-auto", !known ? "Picks the mode from the connected monitors" : c.monitors ? "Now: monitors, because " + c.monitors.split(" ").join(" and ") + (c.monitors.includes(" ") ? " are" : " is") + " connected" : "Now: headless, because no monitor is connected");
  put("mode-headless", !known ? "Fastest. Connected monitors: unavailable" : c.monitors ? "Fastest. Not possible while a monitor is connected" : "Fastest. Only without a monitor connected");
  const headless = document.querySelector("input[value=headless]");
  headless.disabled = !known || !!c.monitors;
  if (headless.disabled && mode === "headless") document.querySelector("input[value=auto]").checked = true;
  $("engine-modes").disabled = $("engine-models").disabled = starting || sending;
  put("engine-start", sure === "restart" ? "Restart anyway" : on ? "Restart" : "Start");
  put("engine-stop", sure === "stop" ? "Stop anyway" : "Stop");
  $("engine-start").disabled = starting || sending;
  $("engine-stop").disabled = sending || !(on || starting);
  $("engine-warning").hidden = !sure;
  put("engine-warning", unsure ? "A request may be running: the engine does not say. It would be cut off." : "A request is running. It will be cut off.");
  const text = [answer, c.note, job && !starting ? (job.ok ? "" : "Did not work: ") + job.message : ""].filter(Boolean).join("\n");
  $("engine-message").hidden = !text;
  put("engine-message", text);
}
async function act(action) {
  const body = { action, confirm: sure === action };
  if (action !== "stop") { body.mode = picked("mode"); if (!$("engine-models").hidden) body.model = picked("model"); }
  sending = true; answer = "";
  if (state) showEngine(state);
  try {
    const r = await control(body);
    if (r.status === 409) { sure = action; unsure = r.message === "unknown"; }
    else { sure = null; if (r.status !== 200) answer = r.message; }
  } catch (e) { answer = "Dashboard not reachable: " + e.message; }
  sending = false;
  if (state) showEngine(state);
}
$("engine-open").addEventListener("click", () => { sure = null; answer = ""; $("engine").showModal(); if (state) showEngine(state); });
$("engine-close").addEventListener("click", () => $("engine").close());
$("engine-start").addEventListener("click", () => act(state && running(state) ? "restart" : "start"));
$("engine-stop").addEventListener("click", () => act("stop"));
for (const id of ["engine-modes", "engine-models"]) $(id).addEventListener("change", () => { sure = null; if (state) showEngine(state); });

function show(s) {
  showStatus(s); showSpeeds(s); showActive(s); showMeters(s); showLive(s); showEngine(s);
  if ($("more").open) showFacts(s);
  const id = s.last ? s.last.id : 0;
  if (id !== newest) { newest = id; graphsAt = 0; loadRequests(0).catch(() => { newest = null; }); }
  if (Date.now() - graphsAt > 60000) loadGraphs();
}

let state = null, source = null, retry = 0, heard = 0;
function stale(yes) {   // the numbers on the page are from before the connection was lost
  document.body.classList.toggle("stale", yes);
  if (!yes) return;
  put("status-text", "Dashboard not reachable, trying again…");
  $("status").dataset.s = "warn";
  put("live", "–");
}
setInterval(() => { if (source && Date.now() - heard > 15000) { stale(true); connect(); } }, 5000);   // a connection that died without a word
$("more").addEventListener("toggle", () => { if (state) showFacts(state); });
function disconnect() { clearTimeout(retry); if (source) source.close(); source = null; }
function connect() {
  disconnect();
  loadLive();
  source = new EventSource("/api/stream");
  heard = Date.now();
  source.addEventListener("ping", () => { heard = Date.now(); });
  source.onmessage = m => { heard = Date.now(); stale(false); state = JSON.parse(m.data); show(state); };
  source.onerror = () => {
    stale(true);
    if (source && source.readyState === EventSource.CLOSED) retry = setTimeout(connect, 3000);
  };
}
// A hidden page lets go of the connection, so that the dashboard goes back to quiet recording.
document.addEventListener("visibilitychange", () => { if (document.hidden) disconnect(); else if (!source) connect(); });
if (!document.hidden) connect();
