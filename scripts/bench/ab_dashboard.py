#!/usr/bin/env python3
"""M13 text-speed check: does /metrics or maavo-dashboard cost anything? (plan M13, exit criterion 4)

  ab_dashboard.py OUT.jsonl ROUNDS OLD_BUILD NEW_BUILD DASHBOARD_BINARY     measure (server stopped; stops and starts the unit maavo-server)
  ab_dashboard.py OUT.jsonl                                                 summarize

Each round starts a fresh server of either build (order alternates). A server runs the same greedy requests three times. With the new build the three sets run with the
dashboard off, running without a page, and with one page open (order rotates); with the old build the dashboard is off throughout. Times come from the server's timing line.
"""
import hashlib, json, math, os, re, statistics as st, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATES = ("off", "running", "open")
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 17: 2.110, 23: 2.069}


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True)


def ask(prompt, n):
    body = dict(messages=[{"role": "user", "content": prompt}], max_tokens=n, temperature=0)
    q = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode())
    m = json.load(urllib.request.urlopen(q, timeout=180))["choices"][0]["message"]
    return hashlib.sha256(((m.get("reasoning_content") or "") + "|" + (m.get("content") or "")).encode()).hexdigest()[:12]


def session(build, sets, dash, rnd):
    sh("systemctl", "--user", "stop", "maavo-server")
    time.sleep(1.5)
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    r = sh("systemd-run", "--user", "--unit=maavo-server", "--collect", f"--working-directory={ROOT}", f"{ROOT}/scripts/serve.sh", build,
           "--cache-reserve", "5120", "--wgs", "52", "--park-mib", "2048")
    if r.returncode:
        raise SystemExit(r.stderr)
    for _ in range(240):
        try:
            urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=1)
            break
        except Exception:
            time.sleep(.5)
    else:
        raise SystemExit("server did not start")
    prompts = {k: open(f"{ROOT}/bench/prompts/{k}.txt").read() for k in ("chat_1", "code_1", "math_1")}
    long = open(f"{ROOT}/bench/long/long_corpus.txt").read()[:70000]
    tags, hashes = [("warm", "warm")], [ask(prompts["chat_1"], 128)]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(sys.argv[1]))) as tmp:
        for i, state in enumerate(sets):
            procs = []
            if state != "off":
                procs.append(subprocess.Popen([dash, "--db", f"{tmp}/{i}.db", "--port", "18090"], stderr=subprocess.DEVNULL))
                time.sleep(1)
            if state == "open":
                procs.append(subprocess.Popen(["curl", "-sN", "http://127.0.0.1:18090/api/stream"], stdout=subprocess.DEVNULL))
                time.sleep(.5)
            if any(p.poll() is not None for p in procs):
                raise SystemExit("the dashboard or its page did not start")
            for k, p in prompts.items():
                hashes.append(ask(p, 256)); tags.append((state, k))
            # its own first line, so that every set prefills the whole prompt
            hashes.append(ask(f"Part {i}.\n{long}\n\nSummarize the text above.", 256)); tags.append((state, "long"))
            for p in reversed(procs):
                p.terminate(); p.wait()
    time.sleep(.5)
    log = sh("journalctl", "--user", "-u", "maavo-server", "--since", since, "--no-pager", "-o", "cat").stdout
    done = re.findall(r"\] POST \S+ stream=0 prompt=(\d+) \(reused (\d+)\) gen=(\d+)", log)
    timing = re.findall(r"\] timing .*?\(setup=\S+ prefill=([\d.]+) decode=([\d.]+)", log)
    if not len(done) == len(timing) == len(tags):
        raise SystemExit(f"expected {len(tags)} requests in the log, found {len(done)} and {len(timing)}")
    avail = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) >> 10
    return dict(round=rnd, build=build, load=os.getloadavg()[0], avail_mib=avail, req=[
        dict(set=n, state=t[0], what=t[1], hash=h, prompt=int(d[0]), reused=int(d[1]), gen=int(d[2]), prefill_ms=float(m[0]), decode_ms=float(m[1]))
        for n, (t, h, d, m) in enumerate(zip(tags, hashes, done, timing))])


def interval(name, base, diffs):
    n, mean = len(diffs), st.mean(diffs)
    half = T95[min(T95, key=lambda k: (abs(k - (n - 1)), k))] * st.stdev(diffs) / math.sqrt(n)
    print(f"  {name}: {mean:+.4f} ms ({100 * mean / base:+.2f} %), 95% t interval [{mean - half:+.4f}, {mean + half:+.4f}] ms, n={n}, base {base:.4f} ms")


def summarize(path):
    runs = [json.loads(l) for l in open(path)]
    old = runs[0]["old"]
    print("load averages", [round(r["load"], 2) for r in runs], "MemAvailable MiB", min(r["avail_mib"] for r in runs), "to", max(r["avail_mib"] for r in runs))
    outputs = {}
    for r in runs:
        for q in r["req"]:
            if q["what"] != "long":
                outputs.setdefault(q["what"], set()).add(q["hash"])
    print("distinct outputs per prompt:", {k: len(v) for k, v in outputs.items()})
    for title, pick, val in (("decode, short prompts, per token", lambda q: q["what"] in ("chat_1", "code_1", "math_1"), lambda q: (q["decode_ms"], q["gen"] - 1)),
                             ("decode after the long prompt, per token", lambda q: q["what"] == "long", lambda q: (q["decode_ms"], q["gen"] - 1)),
                             ("prefill of the long prompt, per 1000 tokens", lambda q: q["what"] == "long", lambda q: (q["prefill_ms"], (q["prompt"] - q["reused"]) / 1000))):
        def cost(run, state=None):
            v = [val(q) for q in run["req"] if pick(q) and (state is None or q["state"] == state)]
            return sum(a for a, _ in v) / sum(b for _, b in v)
        print(title)
        pairs = {}
        for r in runs:
            pairs.setdefault(r["round"], {})[r["build"] == old] = r
        pairs = [p for p in pairs.values() if len(p) == 2]
        interval("new build - old build", st.mean(cost(p[True]) for p in pairs), [cost(p[False]) - cost(p[True]) for p in pairs])
        new = [p[False] for p in pairs]
        base = st.mean(cost(r, "off") for r in new)
        interval("dashboard running - off", base, [cost(r, "running") - cost(r, "off") for r in new])
        interval("page open - off", base, [cost(r, "open") - cost(r, "off") for r in new])


def main():
    if len(sys.argv) == 2:
        return summarize(sys.argv[1])
    out, rounds, old, new, dash = sys.argv[1], int(sys.argv[2]), *sys.argv[3:6]
    for i in range(rounds):
        rot = STATES[i % 3:] + STATES[:i % 3]
        for b in ((old, new) if i % 2 == 0 else (new, old)):
            r = session(b, rot if b == new else ("off",) * 3, dash, i)
            r["old"] = old
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(i, b, "load", r["load"], [round((q["gen"] - 1) * 1000 / q["decode_ms"], 1) for q in r["req"]], flush=True)
    sh("systemctl", "--user", "stop", "maavo-server")
    summarize(out)


main()
