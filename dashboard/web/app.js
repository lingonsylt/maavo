"use strict";
let state = null;          // the newest numbers from the dashboard program
const SHORT_PROMPT = 512;  // every prefill has a fixed cost, so the speed of a few tokens says little
const ENDS = { stop: "Finished", length: "Token limit", tool_calls: "Tool call", cancelled: "Cancelled", error: "Failed" };
const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch { /* private window: not remembered */ } } };

const problems = new Map();   // what this page itself could not do, by subject
function problem(subject, text) { if (text) problems.set(subject, text); else problems.delete(subject); if (state) showNotice(state); }
async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

// ---- models: the tested setups, in the order of config/setups.tsv, which also gives each its colour ----
const models = () => state && state.control ? state.control.models || [] : [];
const modelOf = id => models().find(m => m.id === id);
const modelName = id => !id ? "Model not recorded" : (modelOf(id) || { label: id }).label;
const colour = id => { const i = models().findIndex(m => m.id === id); return "m" + (i === 0 || i === 1 ? i + 1 : 0); };
const labelOf = name => (models().find(m => m.name === name) || { label: name || "the engine" }).label;
// Speeds are kept apart by model and profile: one average over both says nothing about either.
const PROFILES = { monitors: "Monitors", headless: "Headless" };
const profileName = p => PROFILES[p] || (p ? "Other settings" : "Profile not recorded");
const setupName = r => r.model || r.profile ? modelName(r.model) + ", " + (PROFILES[r.profile] || profileName(r.profile).toLowerCase()) : "Model and profile not recorded";
// "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" -> "UD-IQ4_XS"
const quant = file => { const m = /((?:[A-Z]{2}-)?(?:I?Q\d\w*|BF16|F16|F32))(?:-\d+-of-\d+)?\.gguf$/.exec(file || ""); return m ? m[1] : (file || "").replace(/\.gguf$/, ""); };

// One number per model and profile. Profiles are the rows on a wide screen and the columns on a phone. Both profiles and the tested models always have their place;
// others only when there is something to show. cells: [{ model, profile, value, note, key (show the mark the graphs use) }]
const phone = matchMedia("(max-width: 620px)");
phone.addEventListener("change", () => { if (state) showReadings(state); showHistory(); });
function setupTable(cells, corner) {
  const order = (known, found) => [...new Set([...known, ...found.filter(Boolean), ...found])];   // what was not recorded comes last
  const ids = order(models().map(m => m.id), cells.map(c => c.model)), profiles = order(Object.keys(PROFILES), cells.map(c => c.profile));
  const head = scope => ({ model: id => h("th", { scope }, modelName(id), modelOf(id) ? h("small", { text: quant(modelOf(id).file) }) : null), profile: p => h("th", { scope, text: p ? profileName(p) : "Not recorded" }) });
  const cell = (id, p) => { const c = cells.find(c => c.model === id && c.profile === p); return h("td", null, !c ? h("b", { class: "dim", text: "–" }) : [h("b", { text: has(c.value) ? one(c.value) : "–" }), h("small", null, c.key ? markKey("write " + colour(id), p) : null, c.note)]); };
  const [cols, rows, colHead, rowHead, at] = phone.matches ? [profiles, ids, head("col").profile, head("row").model, (r, c) => cell(r, c)] : [ids, profiles, head("col").model, head("row").profile, (r, c) => cell(c, r)];
  return h("table", { class: "setups" }, h("thead", null, h("tr", null, h("td", { class: "dim", text: corner }), cols.map(colHead))), h("tbody", null, rows.map(r => h("tr", null, rowHead(r), cols.map(c => at(r, c))))));
}

// ---- the engine: what it does now, and what is chosen for it ----
// "maavo: the server stopped while starting (log above)" -> "The server stopped while starting."
const sentence = text => { const t = text.replace(/^maavo: /, "").replace(/ \(log above\)$/, ""); return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? "" : "."); };
const want = { model: null, prof: null };   // null: not touched
let lastRun = null, runStarted = null;      // of the engine this page saw running
let asking = null, unsure = false;          // "stop" | "restart": waits for a second click
let sending = "", answer = "", restartOf = 0, dismissed = "";
const running = s => s.engine.status !== "off" || !!(s.control && (s.control.unit === "running" || s.control.unit === "waiting"));

function engineView(s) {
  const c = s.control, job = c && c.job, starting = !!(job && job.running), up = s.engine.status !== "off", known = !!c && !c.note, unit = known ? c.unit : "";
  // During a restart the old engine still answers for a while; the new one has another start time.
  if (!starting) restartOf = 0; else if (up && !restartOf) restartOf = s.engine.started || -1;
  const old = starting && up && restartOf === (s.engine.started || -1) && job.action === "restart";
  const phase = sending === "stop" || unit === "stopping" && !up || old ? "stopping" : up ? "on" : unit === "waiting" ? "waiting" : unit === "running" ? "loading" : starting || sending ? "starting"
    : !c || c.note ? "silent" : job && !job.ok && job.action !== "stop" ? "failed" : "off";
  const byId = modelOf(s.engine.model), now = up || phase === "stopping" ? { model: byId ? byId.name : known ? c.model : "", prof: known ? c.mode : "" } : null;
  if (phase === "on") {
    if (runStarted !== s.engine.started) { if (runStarted !== null) { want.model = want.prof = null; asking = null; } runStarted = s.engine.started; }
    if (now.model) lastRun = now.model;
  }
  const list = models(), names = list.map(m => m.name);
  const fallback = [now && now.model, phase === "loading" || phase === "waiting" ? c.model : "", lastRun].find(n => names.includes(n)) || names[0] || "";
  const monitors = known ? c.monitors : null, forced = monitors && now && now.prof === "headless";   // headless, and then a monitor was plugged in: a restart leaves it
  if (monitors && want.prof === "headless") want.prof = null;
  const pick = { model: names.includes(want.model) ? want.model : fallback, prof: want.prof || (now && PROFILES[now.prof] ? now.prof : monitors === null ? "" : monitors ? "monitors" : "headless") };
  return { c, job, phase, now, pick, list, monitors, forced, on: phase === "on", changed: phase === "on" && !!now && ((!!want.model && want.model !== now.model) || (!!want.prof && want.prof !== now.prof)) };
}

const button = (text, cls, onclick, more) => h("button", { type: "button", class: cls, text, "data-k": text, onclick, ...more });
// Rebuilds a part only when its content changed, so that a click or the focus is not lost between two updates.
const drawn = new Map();
function redraw(box, key, make) {
  key = JSON.stringify(key);
  if (drawn.get(box) === key) return;
  drawn.set(box, key);
  const had = box.contains(document.activeElement) ? document.activeElement.dataset.k : null;
  box.replaceChildren(...make().filter(Boolean));
  if (had) { const e = $$("[data-k]", box).find(e => e.dataset.k === had); if (e) e.focus(); }
}
function segment(box, name, chosen, disabled, options) {
  redraw(box, [chosen, disabled, options], () => options.map(o => h("label", { class: o.cls, title: o.title },
    h("input", { type: "radio", name, value: o.v, "data-k": o.v, checked: o.v === chosen, disabled: disabled || o.off, onchange: () => { want[name] = o.v; asking = null; answer = ""; showEngine(state); } }), o.dot ? h("i") : null, o.text)));
}

function stateWords(s, v) {
  const e = s.engine;
  if (v.phase === "on") return e.status !== "on" ? "Running" : !s.active.length ? "Ready" : s.active.some(a => a.phase === "decode") ? "Writing" : s.active.some(a => has(a.prefilled)) ? "Reading" : "Preparing";
  return { stopping: "Stopping", waiting: "Waiting", loading: "Loading " + labelOf(v.pick.model), starting: "Starting", silent: "Not answering", failed: "Did not start", off: "Off" }[v.phase];
}
function stateNote(s, v) {
  const e = s.engine;
  if (v.phase === "on") return e.status === "on" ? "Up " + span(s.t - e.started) : "Without live numbers";
  return { stopping: v.job && v.job.running ? "Then it loads " + labelOf(v.pick.model) : "Frees the graphics memory", waiting: "Another job uses the graphics card", loading: "Usually takes 10 s or more", starting: "Usually takes 10 s or more",
    silent: "It is off or still loading", failed: "No model is loaded", off: "No model is loaded" }[v.phase];
}

function showEngine(s) {
  const v = engineView(s), { c, now, pick } = v, busy = !v.on && !["off", "failed", "silent"].includes(v.phase), locked = busy || !!sending || !!(v.job && v.job.running);
  const work = s.active.length > 0, writing = s.active.some(a => a.phase === "decode"), monitors = (v.monitors || "").split(" ").join(" and ");
  put("#st", stateWords(s, v));
  put("#up", stateNote(s, v));
  $("#lamp").className = "lamp " + (v.phase === "failed" ? "bad" : v.phase === "off" || v.phase === "silent" ? "off" : busy ? "busy" : s.engine.status !== "on" ? "warn" : writing ? "write" : work ? "read" : "");
  $("#page").className = "page " + colour(s.engine.model || (models().find(m => m.name === pick.model) || {}).id);

  $("#pick-model").hidden = !v.list.length;
  $("#pick-prof").hidden = !c;
  const mark = (name, current) => now && now[name] === current ? "run" : pick[name] === current && (!now || v.changed || busy) ? "next" : "";
  segment($("#model"), "model", pick.model, locked, v.list.map(m => ({ v: m.name, text: m.label, dot: true, cls: colour(m.id) + " " + mark("model", m.name) })));
  segment($("#prof"), "prof", pick.prof, locked, Object.keys(PROFILES).map(p => ({ v: p, text: PROFILES[p], cls: mark("prof", p), off: p === "headless" && (v.monitors === null || !!v.monitors) })));
  const m = v.list.find(m => m.name === pick.model);
  if (m) {
    put("#c-model", (quant(m.file) || m.id) + (v.on ? now.model === m.name ? ", loaded now" : ", not loaded" : v.phase === "loading" ? ", loading" : busy ? "" : ", loads at start"));
    $("#c-model").title = m.file || "";
  }
  put("#c-prof", v.monitors === null ? "Connected monitors: unavailable" : v.monitors ? "Leaves memory for the desktop. Headless needs " + monitors + " unplugged."
    : pick.prof === "headless" ? "Fastest. Leaves almost no graphics memory for a desktop." : "Leaves memory for the desktop. Headless is faster.");

  // A click must not wait for the next update to be answered, hence `sending`.
  const press = action => { if (!state.active.length) return act(action, false); asking = action; unsure = false; answer = ""; showEngine(state); };
  const isUp = v.on || busy;
  redraw($("#acts"), [!!c, v.phase, isUp, locked, sending, v.changed, work, pick.model], () => !c ? [] : isUp
    ? [button("Restart", "", () => press("restart"), { disabled: locked || v.changed }), button("Stop", "danger", () => press("stop"), { disabled: !!sending || v.phase === "stopping" })]
    : [button(m ? "Start " + m.label : "Start", "main", () => act("start", false), { disabled: !!sending })]);

  const back = () => { want.model = want.prof = asking = null; answer = ""; showEngine(state); }, cut = unsure ? " A request may be running: the engine does not say. It would be cut off." : work || asking ? " The request that is running will be cut off." : "";
  const job = v.job, message = job && !job.running && !job.ok && job.message !== dismissed && !(v.on && /not ready after/.test(job.message)) ? job.message : "";
  let box = null;   // [title, text, buttons, log]
  if (v.on && asking === "stop") box = ["Stop the engine?", cut.trim(), [["Stop anyway", () => act("stop", true)], ["Keep running", back]]];
  else if (v.on && v.changed) {
    const parts = [want.model && want.model !== now.model ? labelOf(want.model) : "", want.prof && want.prof !== now.prof ? PROFILES[want.prof] : ""].filter(Boolean);
    box = ["Switch to " + parts.join(" and ") + "?", "The engine restarts, which takes 10 s or more, and kept sessions are lost." + cut, [["Restart and switch", () => act("restart", !!cut)], ["Keep " + (parts.length > 1 ? "both" : parts[0] === PROFILES[want.prof] ? PROFILES[now.prof] || "the profile" : labelOf(now.model)), back]]];
  } else if (v.on && asking === "restart") box = ["Restart the engine?", cut.trim() + " Kept sessions are lost.", [["Restart anyway", () => act("restart", true)], ["Keep running", back]]];
  else if (answer) box = ["Not done.", sentence(answer), [["OK", back]], "", true];
  else if (message && !busy) {
    const lines = message.split("\n").filter(x => x.trim()), last = (lines[lines.length - 1] || "");
    box = [job.action === "stop" ? "The engine did not stop." : v.on ? "The restart did not work." : "The engine did not start.", sentence(last), [["OK", () => { dismissed = message; showEngine(state); }]], lines.length > 1 ? message : "", true];
  }
  $("#ask").hidden = !box;
  $("#ask").classList.toggle("bad", !!box && !!box[4]);
  if (box) redraw($("#ask"), [box[0], box[1], box[2].map(b => b[0]), box[3], !!sending, unsure], () => [h("p", null, h("b", { text: box[0] }), " " + box[1]),
    h("div", { class: "b" }, box[2].map(([text, f], i) => button(text, i === 0 && !box[4] ? "main" : "", f, { disabled: !!sending }))), box[3] ? h("details", null, h("summary", { text: "Show what it printed" }), h("pre", { text: box[3] })) : null]);
  else drawn.delete($("#ask"));
}

async function control(body) {
  const r = await fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let message = "HTTP " + r.status;
  try { message = (await r.json()).message; } catch { /* keep the status */ }
  return { status: r.status, message };
}
async function act(action, confirm) {
  const v = engineView(state), body = { action, confirm };
  if (action === "start") { body.mode = want.prof || "auto"; if (v.pick.model) body.model = v.pick.model; }
  // Untouched means "as it runs now", except for headless with a monitor connected, which the launcher would refuse.
  if (action === "restart") { body.mode = want.prof || (v.forced ? "auto" : ""); body.model = want.model || ""; }
  if (action === "start" || action === "restart") want.model = v.pick.model || null;
  sending = action; answer = "";
  showEngine(state);
  try {
    const r = await control(body);
    if (r.status === 409) { asking = action; unsure = r.message === "unknown"; }
    else { asking = null; if (action === "stop") want.model = want.prof = null; if (r.status !== 200) answer = r.message; }
  } catch (e) { answer = "The dashboard is not reachable: " + e.message; }
  sending = "";
  showEngine(state);
}

function showNotice(s) {
  const e = s.engine, c = s.control, notes = [];
  if (e.status === "no_metrics") notes.push("The running engine is an older build. Live numbers start after it is updated and restarted.");
  if (e.status === "error") notes.push("The engine answered with a problem: " + e.detail);
  if (c && c.note) notes.push("The engine’s controls: " + c.note);
  if (s.history_error) notes.push("The history cannot be saved: " + s.history_error);
  if (c && c.mode === "headless" && c.monitors) notes.push("A monitor is connected, but the engine runs with the Headless profile. Restart switches it to Monitors.");
  notes.push(...problems.values());
  $("#notice").hidden = !notes.length;
  put("#notice", notes.join(" "));
}

// ---- now ----
const cancels = new Map();   // request id -> "sure?" | "asked"
let cancelsOf = 0;           // the engine process they belong to: another one counts from 1 again
async function cancel(id) {
  cancels.set(id, "asked");
  showJobs(state);
  let r;
  try { r = await control({ action: "cancel", id }); } catch (e) { r = { status: 0, message: e.message }; }
  if (r.status !== 200) cancels.delete(id);
  problem("cancel", r.status === 200 ? "" : "Not cancelled: " + r.message);
}
const isReading = a => a.phase !== "decode" && has(a.prefilled);
const progress = a => a.phase === "decode" ? int(a.generated) + " tokens written so far" : has(a.prefilled) ? int(a.prefilled) + " of " + int(a.prompt) + " prompt tokens read" : "Prompt of " + int(a.prompt) + " tokens";
function showJobs(s) {
  if (s.engine.started !== cancelsOf) { cancelsOf = s.engine.started; cancels.clear(); }
  for (const id of cancels.keys()) if (!s.active.some(a => a.id === id)) cancels.delete(id);
  const box = $("#jobs"), set = (id, v) => { if (v) cancels.set(id, v); else cancels.delete(id); showJobs(state); };
  box.classList.toggle("many", s.active.length > 1);
  redraw(box, s.active.map(a => [a.id, cancels.get(a.id)]), () => s.active.map(a => {
    const how = cancels.get(a.id), b = (text, cls, f, more) => button(text, cls, f, { "data-k": a.id + text, ...more });
    return h("div", { class: "job" }, h("p", { class: "dim", "data-job": a.id }), how === "sure?" ? [h("p", { class: "dim", text: "The program that sent it gets the text written so far." }), h("div", null, b("Cancel it", "main", () => cancel(a.id)), b("Keep it", "", () => set(a.id)))]
      : b(how ? "Cancelling…" : "Cancel request", "", () => set(a.id, "sure?"), { disabled: !!how }));
  }));
  for (const a of s.active) { const e = $(`[data-job="${a.id}"]`, box), t = progress(a); if (e.textContent !== t) e.textContent = t; }
}

function showSpeed(s) {
  const l = s.last, on = s.engine.status !== "off", writing = has(s.live_tps), reading = !writing && s.active.some(isReading), e = $("#speed");
  e.className = "speed " + (writing ? "write" : reading ? "quiet read" : "quiet");
  const text = writing ? one(s.live_tps) : !on ? "Not running" : s.active.some(a => a.phase === "decode") ? "Writing" : reading ? "Reading" : s.active.length ? "Preparing" : l ? "Idle since " + when(l.t) : "Idle";
  redraw(e, [text, writing], () => [text, writing ? h("small", { text: "tok/s" }) : ""]);
  e.title = writing ? "Over the last 2 seconds" + (s.active.length > 1 ? ", all requests together" : "") : "";
  const queued = s.engine.queued || 0;
  put("#note", [queued ? many(queued, "request") + (queued === 1 ? " is" : " are") + " waiting." : "", s.active.length ? "" : !l ? "No requests yet" : l.generated < 1 ? "The last request ended before its reply"
    : "Last reply: " + many(l.generated, "token") + (has(l.decode_tps) ? " at " + one(l.decode_tps) + " tok/s" : "") + ", first token after " + dur(l.total_ms - l.decode_ms)].filter(Boolean).join(" "));
}

const seen = new Map();   // running requests -> when their reading and writing began
function showTrace(s) {
  const el = $("#trace"), W = el.clientWidth;
  if (!W) return;
  const jobs = [];
  for (const r of list) { const write = r.t - r.decode_ms / 1000; jobs.push({ read: write - r.prefill_ms / 1000, write: r.generated > 0 ? write : null, end: r.t, tps: r.decode_tps, cls: colour(r.model) }); }
  for (const id of seen.keys()) if (!s.active.some(a => s.engine.started + "/" + a.id === id)) seen.delete(id);
  for (const a of s.active) {
    const id = s.engine.started + "/" + a.id, j = seen.get(id) || { read: s.t - a.elapsed_ms / 1000, write: null };
    if (a.phase === "decode" && j.write === null) j.write = Math.max(j.read, s.t - (a.live_tps > 0 ? a.generated / a.live_tps : 0));
    seen.set(id, j);
    jobs.push({ ...j, end: s.t, tps: a.live_tps, cls: colour(s.engine.model) });
  }
  // Without recent work the graph shows the last minutes that had some.
  const quiet = !s.active.length, newest = list.length ? list[0].t : s.t, now = quiet && s.t - newest > 240 ? newest + 5 : s.t;
  el.replaceChildren(traceSvg(W, { now, clock: quiet, jobs }));
}

const reading = (name, value, unit, sub, part, high) => h("div", { class: high ? "high" : "" }, h("dt", { text: name }), h("dd", { class: "v" }, value, " ", h("small", { text: unit })), has(part) ? h("div", { class: "scale" }, h("i", { style: { width: Math.min(100, Math.max(0, 100 * part)) + "%" } })) : null, h("dd", { class: "s", text: sub }));
function contextOf(s) {   // reused + read + written tokens of the running request, or of the last one
  const a = s.active[0], l = s.last && s.last.generated > 0 ? s.last : null;
  if (!a && !l) return reading("Context", "–", "", "no requests yet");
  const reused = a ? a.reused || 0 : l.reused, wrote = a ? a.generated : l.generated;
  const read = a ? Math.max(0, (a.phase === "decode" ? a.prompt : a.prefilled || 0) - reused) : l.prompt - l.reused, used = reused + read + wrote;
  // The limit belongs to the engine, which may be off: then the one it had during the last request, if this browser saw it.
  if (s.engine.context > 0 && l) store.set("context", l.id + "/" + s.engine.context);
  const saved = (store.get("context") || "").split("/"), limit = s.engine.context || (l && Number(saved[0]) === l.id ? Number(saved[1]) : 0), whole = limit || used;
  const part = (cls, v) => v > 0 && whole > 0 ? h("i", { class: cls, style: { width: 100 * v / whole + "%" } }) : null, key = (cls, v, t) => h("span", null, h("i", { class: "key " + cls }), int(v) + " " + t);
  return h("div", { class: "wide " + colour(a ? s.engine.model : l.model) + (limit && used / limit > .9 ? " high" : "") }, h("dt", { text: a ? "Context" : "Context of the last request" }), h("dd", { class: "v" }, int(used), " ", h("small", { text: limit ? "of " + int(limit) + " tokens" : "tokens" })),
    h("div", { class: "scale" }, part("again", reused), part("read", read), part("write", wrote)), h("dd", { class: "keys" }, key("again", reused, "reused"), key("read", read, "read"), key("write", wrote, "written")));
}
function showReadings(s) {
  const g = s.gpu, why = g.note || "unavailable", free = has(g.vram_used_mib) && has(g.vram_total_mib) ? g.vram_total_mib - g.vram_used_mib : null;
  const average = h("div", { class: "avg" }, h("dt", { text: "24-hour averages, tok/s" }), h("dd", null, setupTable(s.day.map(d => ({ ...d, value: d.decode_tps, note: int(d.counted) + " of " + int(d.requests) })), "")));
  average.title = "Replies under " + s.min_tokens + " tokens are left out";
  $("#readings").replaceChildren(average, contextOf(s),
    has(free) ? reading("Graphics memory", gib(g.vram_used_mib), "of " + gib(g.vram_total_mib) + " GiB", gib(free) + " GiB free", g.vram_used_mib / g.vram_total_mib, free < 512) : reading("Graphics memory", "–", "", why),
    has(g.temp_junction) ? reading("Hotspot", int(g.temp_junction), "°C", "memory " + (has(g.temp_mem) ? int(g.temp_mem) + " °C" : "unavailable"), g.temp_junction / 110, g.temp_junction >= 100) : reading("Hotspot", "–", "", why),
    has(g.power_w) ? reading("Power", int(g.power_w), has(g.power_cap_w) ? "of " + int(g.power_cap_w) + " W" : "W", "load " + (has(g.busy) ? int(g.busy) + " %" : "unavailable"), g.power_cap_w ? g.power_w / g.power_cap_w : null) : reading("Power", "–", "", why));
}

const fact = (name, value, wide) => h("div", { class: wide ? "wide" : "" }, h("dt", { text: name }), h("dd", { text: has(value) && value !== "" ? value : "unavailable" }));
const ratio = (t, part, whole) => has(t[part]) && t[whole] > 0 ? one(100 * t[part] / t[whole]) + " %" : null;
function showFacts(s) {
  const g = s.gpu, unit = (v, u) => has(v) ? int(v) + " " + u : null, e = s.engine, off = e.status === "off" ? "the engine is off" : null;
  const facts = [["GPU temperature", unit(g.temp_edge, "°C")], ["GPU clock", unit(g.sclk_mhz, "MHz")], ["Memory clock", unit(g.mclk_mhz, "MHz")], ["System memory free", has(s.ram.available_mib) ? gib(s.ram.available_mib) + " of " + gib(s.ram.total_mib) + " GiB" : null],
    ["Engine build", e.build || off], ["Sessions kept, last request", s.last && has(s.last.timing.sessions) ? int(s.last.timing.sessions) : null], ["Engine setup", e.backend || off, true]];
  redraw($("#facts"), facts, () => facts.map(f => fact(...f)));
}

// ---- requests ----
const FIRST = 60;   // rows asked for at once: enough for the last minutes of the graph at the top
let list = [], runs = new Map(), shown = 12, more = false, opened = new Set(), round = 0;
async function loadRequests() {   // the newest ones; older pages that are already here stay
  const mine = ++round, got = await getJson("/api/requests?limit=" + FIRST + "&before=0");
  if (mine !== round) return;
  got.forEach(r => runs.set(r.run.start, r.run));
  const ids = new Set(got.map(r => r.id)), joined = list.some(r => ids.has(r.id));
  if (joined) list = got.concat(list.filter(r => !ids.has(r.id)));
  else { list = got; more = got.length === FIRST; }
  showRequests();
  if (state) showTrace(state);
}
async function loadOlder(limit) {
  const before = list[list.length - 1].id, got = await getJson("/api/requests?limit=" + limit + "&before=" + before);
  if (list[list.length - 1].id !== before) return;
  got.forEach(r => { if (!runs.has(r.run.start)) runs.set(r.run.start, r.run); });
  list = list.concat(got);
  more = got.length === limit;
}

const stagesOf = r => {
  const encode = r.timing.pf_encode_ms || 0;   // the image encoder works inside the prefill time
  return [["Queue", r.queue_ms, "wait"], ["Preparation", r.total_ms - r.decode_ms - r.prefill_ms - r.queue_ms, "wait"], ["Images", encode, "image"], ["Reading the prompt", r.prefill_ms - encode, "read"], ["Writing", r.decode_ms, "write"]].filter(p => p[1] >= .5);
};
const timeBar = (r, whole) => h("span", { class: "tbar" + (r.total_ms > whole ? " over" : ""), title: r.total_ms > whole ? "Longer than this scale" : null, style: { width: Math.min(100, Math.max(.6, 100 * r.total_ms / whole)) + "%" } }, stagesOf(r).map(([, ms, cls]) => h("i", { class: "fill " + cls, style: { flexGrow: ms } })));
const details = r => h("tr", { class: "more " + colour(r.model) }, h("td", { colspan: 8 }, timeBar(r, r.total_ms), h("p", { class: "keys" }, stagesOf(r).map(([name, ms, cls]) => h("span", null, h("i", { class: "key " + cls }), name + " " + dur(ms)))),
  h("dl", null, fact("Ended with", ENDS[r.finish] || r.finish), fact("Reused from earlier", many(r.reused, "token")), fact("Reading speed", has(r.prefill_tps) ? int(r.prefill_tps) + " tok/s" + (r.prompt - r.reused < SHORT_PROMPT ? ", few tokens" : "") : null),
    r.timing.images ? fact("Images", int(r.timing.images) + (has(r.timing.image_tokens) ? ", " + many(r.timing.image_tokens, "token") : "")) : null, fact("Drafts accepted", ratio(r.timing, "dec_accepted", "dec_drafted")), fact("Expert cache hits", ratio(r.timing, "dec_expert_hits", "dec_expert_selections")),
    fact("Session", r.session), fact("Engine build", r.source === "import" ? "unknown, imported from the log" : r.build))));

function showRequests() {
  const rows = list.slice(0, shown), times = rows.map(r => r.total_ms).sort((a, b) => a - b), whole = times[Math.floor(.9 * (times.length - 1))] || 1, out = [];
  const box = $("#rows"), had = box.contains(document.activeElement) ? document.activeElement.closest("tr").dataset.id : null;
  let run = null;
  for (const r of rows) {
    const cls = colour(r.model);
    if (r.run.start !== run) {
      run = r.run.start;
      const g = runs.get(run), day = dm(g.start) === dm(g.end) ? hm(g.end) : when(g.end);
      out.push(h("tr", { class: "grp " + cls }, h("td", { colspan: 8 }, h("b", { text: when(g.start) + (day !== hm(g.start) ? " to " + day : "") }), h("span", { class: "name" }, markKey("write", r.profile), setupName(r)), h("span", { class: "dim", text: many(g.requests, "request") + (has(g.median) ? ", median " + one(g.median) + " tok/s" : "") }))));
    }
    const open = opened.has(r.id), began = r.generated > 0;
    out.push(h("tr", { class: "r " + cls + (open ? " open" : ""), "data-id": r.id, onclick: () => { if (!opened.delete(r.id)) opened.add(r.id); showRequests(); } },
      h("td", null, h("button", { type: "button", "aria-expanded": String(open), text: when(r.t) })), h("td", { class: "n", text: int(r.prompt) }), h("td", { class: "n opt", text: int(r.prompt - r.reused) }), h("td", { class: "n", text: int(r.generated) }), h("td", { class: "n opt", text: began ? dur(r.total_ms - r.decode_ms) : "–" }),
      h("td", { class: "tb" }, timeBar(r, whole)), h("td", { class: "opt", text: dur(r.total_ms) }), h("td", { class: "n" + (r.in_averages ? "" : " soft"), title: r.in_averages ? null : "Short reply: left out of averages", text: has(r.decode_tps) ? one(r.decode_tps) : "–" })));
    if (open) out.push(details(r));
  }
  box.replaceChildren(...(out.length ? out : [h("tr", null, h("td", { colspan: 8, class: "dim", text: "No requests recorded yet" }))]));
  if (had) { const b = $(`tr[data-id="${had}"] button`, box); if (b) b.focus({ preventScroll: true }); }
  $("#older").hidden = shown >= list.length && !more;
}
$("#older").addEventListener("click", async () => {
  try { if (list.length < shown + 20 && more) await loadOlder(100); problem("older", ""); } catch (e) { return problem("older", "Cannot load older requests: " + e.message + "."); }
  shown += 20;
  showRequests();
});
async function reveal(id) {   // from a dot in a graph to its request in the table
  tip();
  try { while (!list.some(r => r.id === id) && more) await loadOlder(500); problem("older", ""); } catch (e) { return problem("older", "Cannot load older requests: " + e.message + "."); }
  const at = list.findIndex(r => r.id === id);
  if (at < 0) return;
  if (at >= shown) shown = Math.ceil((at + 5) / 20) * 20;
  opened = new Set([id]);
  showRequests();
  const tr = $(`#rows tr[data-id="${id}"]`);
  tr.scrollIntoView({ block: "center" });
  $("button", tr).focus({ preventScroll: true });
}

// ---- history ----
const RANGES = [[24, "24 hours"], [168, "7 days"], [720, "30 days"], [0, "All"]];
let hours = Number(store.get("range") || 24), points = null, card = null, days = null, allDays = false, graphRound = 0, graphsAt = 0;
const about = r => [when(r.t) + ", " + int(r.prompt) + " token prompt, " + int(r.generated) + " written", setupName(r), r.build ? "build " + r.build.slice(0, 7) : ""].filter(Boolean).join(", ");
const pick = r => reveal(r.id), dot = r => markKey("write " + r.cls, r.profile), written = r => [[[dot(r), one(r.dt) + " tok/s", "writing"]], about(r)];
const graphs = [
  speedByRun($("#byrun"), { rows: () => points, say: written, pick }),
  scatter($("#byctx"), { rows: () => points, x: r => r.prompt + r.generated, y: r => r.dt, label: "Writing speed by context size", say: r => [[[dot(r), one(r.dt) + " tok/s", "at " + int(r.prompt + r.generated) + " tokens"]], about(r)], pick }),
  scatter($("#bypre"), { rows: () => points && points.filter(r => r.fresh >= SHORT_PROMPT && has(r.pt)), x: r => r.fresh, y: r => r.pt, label: "Reading speed by prompt size", say: r => [[[dot(r), int(r.pt) + " tok/s", "for " + int(r.fresh) + " tokens"]], about(r)], pick }),
];
const drawCard = hardware($("#hw"), () => card);

function readPoints(q) {   // columns -> one object per request, with the run it belongs to
  const out = [];
  let run = 0, build = "", builds = false;
  q.t.forEach((t, i) => {
    while (run < q.runs.end.length - 1 && q.runs.end[run] < t) ++run;
    const known = q.build[i], newBuild = !!known && !!build && known !== build;
    if (known) build = known;
    if (newBuild) builds = true;
    if (has(q.decode_tps[i])) out.push({ id: q.id[i], t, prompt: q.prompt[i], fresh: q.prompt[i] - q.reused[i], generated: q.generated[i], dt: q.decode_tps[i], pt: q.prefill_tps[i], model: q.model[i], profile: q.profile[i], build: known, cls: colour(q.model[i]), run, start: q.runs.start[run], newBuild });
  });
  out.total = q.total;
  out.builds = builds;
  return out;
}
function showHistory() {
  if (!points) return;
  const n = points.length;
  put("#sum", n ? "Replies of at least " + (state ? state.min_tokens : 32) + " tokens" + (points.total > n ? ", the newest " + int(n) + " of " + int(points.total) : "") : "");
  const groups = new Map();
  for (const r of points) { const k = r.model + "\n" + r.profile; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
  $("#medians").replaceChildren(n ? setupTable([...groups.values()].map(g => ({ model: g[0].model, profile: g[0].profile, value: median(g.map(r => r.dt)), note: int(g.length), key: true })), "Median tok/s, replies") : "");
  $("#legend").replaceChildren(n ? h("span", null, h("i", { class: "key median" }), "Median of the run") : "", points.builds ? h("span", null, h("i", { class: "key build" }), "New engine build") : "");
  graphs.forEach(draw => draw());
}
function showDays() {
  if (!days) return;
  const all = days.day.map((day, i) => ({ day, n: days.requests[i], wrote: days.generated[i], read: days.processed[i], again: days.reused[i] })).reverse(), rows = allDays ? all : all.slice(0, 7);
  if (!all.length) return $("#days").replaceChildren(nothing("No requests in the last 30 days."));
  const top = Math.max(1, most(rows.map(r => r.read + r.again))), topW = Math.max(1, most(rows.map(r => r.wrote)));
  const cell = (v, cls, whole) => h("td", { class: "n" }, int(v), h("span", { class: "bar" }, h("i", { class: "fill " + cls, style: { width: 100 * v / whole + "%" } })));
  $("#days").replaceChildren(h("table", { class: "days m0" }, h("thead", null, h("tr", null, ["Day", "Requests", "Written", "Prompt tokens read", "Reused"].map((t, i) => h("th", { class: i ? "n" : "", text: t })))),
    h("tbody", null, rows.map(r => h("tr", null, h("td", { text: Number(r.day.slice(8)) + " " + MON[Number(r.day.slice(5, 7)) - 1] }), h("td", { class: "n", text: int(r.n) }), cell(r.wrote, "write", topW), cell(r.read, "read", top), cell(r.again, "again", top))))),
    all.length > rows.length ? button("Show all " + all.length + " days", "", () => { allDays = true; showDays(); }) : "");
}
function readCard(q) {
  const g = state ? state.gpu : {}, to = Date.now() / 1000, high = v => most(v.filter(has).concat(0));
  card = { t: q.t, step: q.step, from: to - 86400, to, panes: [
    { name: "Memory used", unit: "GiB", top: Math.max(1024, g.vram_total_mib || high(q.vram_used_max)), format: gib, v: q.vram_used, high: q.vram_used_max, only: true },
    { name: "Hotspot", unit: "°C", top: Math.max(100, high(q.junction_max)), format: int, v: q.junction, high: q.junction_max },
    { name: "Power", unit: "W", top: Math.max(g.power_cap_w || 1, high(q.power)), format: int, v: q.power, high: q.power_max }] };
  card.periods = q.periods.start.map((start, i) => ({ start, end: q.periods.end[i], profile: q.periods.profile[i] }));
  card.profileName = profileName;
  $("#hw-memory").replaceChildren(...q.memory.profile.map((p, i) => h("span", null, h("i", { class: "key period " + periodClass(p) }), profileName(p) + ": " + gib(q.memory.average[i]) + " GiB used on average")));
  drawCard();
}
async function loadPoints() {
  const mine = ++graphRound, q = (await getJson("/api/graphs?part=requests&hours=" + hours)).requests;
  if (mine !== graphRound) return;
  points = readPoints(q);
  showHistory();
}
async function loadGraphs() {
  graphsAt = Date.now();
  try {
    await Promise.all([loadPoints(), getJson("/api/graphs?part=samples&hours=24").then(g => readCard(g.samples)), getJson("/api/graphs?part=days&hours=720").then(g => { days = g.days; showDays(); })]);
    problem("graphs", "");
  } catch (e) {
    graphsAt = Date.now() - 50000;   // again in 10 s
    problem("graphs", "Cannot load the history: " + e.message + ".");
  }
}
function showRanges() {
  $("#range").replaceChildren(...RANGES.map(([v, text]) => h("button", { type: "button", "aria-pressed": String(v === hours), text, onclick: () => {
    hours = v;
    store.set("range", v);
    showRanges();
    $("#range [aria-pressed=true]").focus();
    loadPoints().then(() => problem("graphs", ""), e => problem("graphs", "Cannot load the history: " + e.message + "."));
  } })));
}

// ---- updates ----
let newest = null, knownModels = "";
function show(s) {
  const names = JSON.stringify(models());
  if (names !== knownModels) {   // the list decides names and colours
    knownModels = names;
    if (points) { points.forEach(r => { r.cls = colour(r.model); }); showHistory(); }
    if (list.length) showRequests();
  }
  showEngine(s); showNotice(s); showSpeed(s); showJobs(s); showTrace(s); showReadings(s); showFacts(s);
  const id = s.last ? s.last.id : 0;
  if (id !== newest) { newest = id; graphsAt = 0; loadRequests().then(() => problem("list", ""), e => { newest = null; problem("list", "Cannot load the requests: " + e.message + "."); }); }
  if (Date.now() - graphsAt > 60000) loadGraphs();
}

let source = null, retry = 0, heard = 0;
function stale(yes) {   // the numbers on the page are from before the connection was lost
  document.body.classList.toggle("stale", yes);
  if (!yes) return;
  put("#st", "No connection");
  put("#up", "The dashboard is not reachable, trying again");
  $("#lamp").className = "lamp warn";
  $$("#acts button, #ask button, #jobs button, .dock input").forEach(b => { b.disabled = true; });
  drawn.clear();
}
function disconnect() { clearTimeout(retry); if (source) source.close(); source = null; }
function connect() {
  disconnect();
  source = new EventSource("/api/stream");
  heard = Date.now();
  source.addEventListener("ping", () => { heard = Date.now(); });
  source.onmessage = m => { heard = Date.now(); stale(false); state = JSON.parse(m.data); show(state); };
  source.onerror = () => {
    stale(true);
    if (source && source.readyState === EventSource.CLOSED) retry = setTimeout(connect, 3000);
  };
}
setInterval(() => { if (source && Date.now() - heard > 15000) { stale(true); connect(); } }, 5000);   // a connection that died without a word
// A hidden page lets go of the connection, so that the dashboard goes back to quiet recording.
document.addEventListener("visibilitychange", () => { if (document.hidden) disconnect(); else if (!source) connect(); });
new ResizeObserver(() => { if (state) showTrace(state); }).observe($("#trace"));
showRanges();
if (!document.hidden) connect();
