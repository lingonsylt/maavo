#!/usr/bin/env python3
"""M11.3b: images through the real maavo-server, on a port of its own. Run it under scripts/gpu_run.sh from the repository root, after m11_3b_images.py.

  m11_3b_server.py behaviour BUILD_DIR IMAGE_DIR OUT_DIR        questions with and without speculation, follow-ups, park, spill, refusals
  m11_3b_server.py control BUILD_DIR IMAGE_DIR OUT_DIR          text only: how often does a follow-up in the same session differ from a fresh one
  m11_3b_server.py time BUILD_DIR IMAGE_DIR OUT_DIR             first and later images by size, effect on the next text request
  m11_3b_server.py first BUILD_DIR IMAGE_DIR OUT_DIR            the first image after a start, by size, with the vision file in the page cache and not
  m11_3b_server.py ab BUILD_A BUILD_B OUT_DIR [--mmproj-b]      text only: decode and prefill of two builds, interleaved (three starts of each server)
Environment: MODEL, MMPROJ, PROFILE (paths). Everything printed is also written to OUT_DIR.
"""
import base64, json, math, os, re, statistics, subprocess, sys, time, urllib.error, urllib.request

PORT = 18113
VRAM = "/sys/class/drm/card1/device/mem_info_vram_used"
log = None


def say(*a):
    print(*a, flush=True)
    print(*a, file=log, flush=True)


def vram():
    with open(VRAM) as f:
        return int(f.read())


def machine():
    with open("/proc/meminfo") as f:
        avail = [l for l in f if l.startswith("MemAvailable")][0].split()[1]
    with open("/proc/loadavg") as f:
        return f"load {f.read().split()[0]}, MemAvailable {int(avail) // 1024} MiB"


class Server:
    def __init__(self, build, out, name, *extra, spec=True):
        cmd = [f"{build}/maavo-server", "--model", os.environ["MODEL"], "--exec", "window", "--coop", "--experts", "cache", "--cache-profile", os.environ["PROFILE"], "--ctx", "131344",
               "--mtp-vocab", "32768", "--mtp-list", "config/draft_vocab_corpus.i32", "--prefix-reuse", "--port", str(PORT), "--thinking", "off"]
        cmd += ["--spec", "3", "--spec-adaptive"] if spec else ["--no-spec"]
        cmd += ["--sessions", "4"] if "--sessions" not in extra else []
        self.path = f"{out}/{name}.log"
        self.f = open(self.path, "w")
        self.p = subprocess.Popen(cmd + list(extra), stdout=self.f, stderr=self.f)
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.p.poll() is not None:
                raise RuntimeError(f"server stopped: {open(self.path).read()[-600:]}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                break
            except OSError:
                time.sleep(0.3)
        self.slots = re.search(r"(\d+) slots per layer", open(self.path).read()).group(1)
        time.sleep(1)
        self.vram0 = vram()

    def ask(self, messages, n=200, session=None):
        body = {"temperature": 0, "max_tokens": n, "messages": messages}
        h = {"Content-Type": "application/json"}
        if session:
            h["X-Maavo-Session"] = session
        t = time.time()
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), h), timeout=600) as r:
            d = json.load(r)
        m = d["maavo"]
        return {"text": d["choices"][0]["message"]["content"], "prompt": d["usage"]["prompt_tokens"], "gen": d["usage"]["completion_tokens"], "reused": m["prompt_tokens_reused"],
                "prefill_ms": m["prefill_ms"], "decode_ms": m["decode_ms"], "t": m["timing"], "wall_ms": (time.time() - t) * 1000}

    def close(self):
        self.p.terminate()
        self.p.wait(60)
        self.f.close()
        time.sleep(2)


def image(name):
    with open(f"{IMG}/{name}.png", "rb") as f:
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.read()).decode()}}


def user(*parts):
    return {"role": "user", "content": [image(p[1:]) if p.startswith("@") else {"type": "text", "text": p} for p in parts]}


def bot(text):
    return {"role": "assistant", "content": text}


FOLLOW = {"sign": "What is the number on the sign plus 100?", "shapes": "Is the triangle on the left or on the right side, and what is above it?",
          "count": "Which shape is there only once, and what is to the left of it?", "chart": "Which day had the most visitors, and how many more than the lowest day?",
          "chart_large": "Which two days together had 12 visitors?", "two": "Which of the two signs would you find at an airport?", "flipped": "In which of the two pictures is the triangle upside down?"}


def conversation(q, answer, follow):
    return [q, bot(answer), user(follow)]


def behaviour(build, _img, out):
    QUESTIONS = {
        "sign": user("@sign576", "What does the sign say? Give the exact text, line by line."),
        "shapes": user("@shapes256", "How many circles, squares and triangles are in this picture, which colour do they have, and where are they?"),
        "count": user("@count256", "How many circles, squares and triangles are in this picture, which colour do they have, and where are they?"),
        "chart": user("@chart300", "Read the title and the value of every bar of this chart."),
        "chart_large": user("@chart2072", "Read the title and the value of every bar of this chart."),
        "two": user("The first sign:", "@sign140", "The second sign:", "@sign117", "What do the two signs say?"),
        "flipped": user("@shapes256", "@shapes256b", "What is different between the first and the second picture?"),
    }

    def show(r):
        t = r["t"]
        return f"{r['prompt']} prompt tokens, {r['reused']} reused, {t.get('pf_images_encoded', 0):.0f} encoded"

    def bad(s, messages, extra=None):
        try:
            s.ask(messages)
            return "ACCEPTED"
        except urllib.error.HTTPError as e:
            return f"{e.code} {json.load(e)['error']['message']}"

    first, follow = {}, {}
    s = Server(build, out, "spec", "--mmproj", os.environ["MMPROJ"])
    for k, q in QUESTIONS.items():
        first[k] = s.ask([q], session="q-" + k)
        say(f"--- {k} ({show(first[k])})\n{first[k]['text']}")
    s.close()

    # every session is live, parked or spilled when its follow-up comes: compared with a server that sees the whole conversation at once
    talk = {k: conversation(QUESTIONS[k], first[k]["text"], FOLLOW[k]) for k in FOLLOW}
    s = Server(build, out, "nospec", "--mmproj", os.environ["MMPROJ"], spec=False)
    for k, q in QUESTIONS.items():
        r = s.ask([q], session="q-" + k)
        say(f"without speculation, {k}: {'same text' if r['text'] == first[k]['text'] else 'DIFFERENT: ' + r['text']}")
    for k in FOLLOW:
        follow[k] = s.ask(talk[k], session="fresh-" + k)
        say(f"--- follow-up {k}, fresh session ({show(follow[k])})\n{FOLLOW[k]}\n{follow[k]['text']}")
    s.close()

    live = {}
    for name, extra in {"live": [], "parked": ["--sessions", "16"], "spilled": ["--sessions", "16", "--park-mib", "256", "--park-spill-gib", "4", "--park-spill-dir", os.path.abspath(f"{out}/spill")]}.items():
        s = Server(build, out, name, "--mmproj", os.environ["MMPROJ"], *extra)
        for k in FOLLOW:
            a = s.ask([QUESTIONS[k]], session="s-" + k)
            if name == "live":
                r = s.ask(talk[k], session="s-" + k)
                live[k] = r["text"]
                say(f"{name}, {k}: first answer {'same' if a['text'] == first[k]['text'] else 'DIFFERENT'}, follow-up {'same text' if r['text'] == follow[k]['text'] else 'DIFFERENT: ' + r['text']} ({show(r)})")
        if name != "live":
            for k in FOLLOW:
                r = s.ask(talk[k], session="s-" + k)
                how = {x: v for x, v in r["t"].items() if x in ("unpark_ms", "spill_restore_n", "spill_restore_ms", "session", "route")}
                say(f"{name}, {k}: follow-up {'same text as live' if r['text'] == live[k] else 'DIFFERENT from live: ' + r['text']} ({show(r)}) {how}")
        s.close()

    s = Server(build, out, "refuse")
    say("without --mmproj:", bad(s, [QUESTIONS["shapes"]]))
    say("text still works:", repr(s.ask([user("Say hello.")], 20)["text"]))
    s.close()


CONTROL = [("Describe a triangle, a square and a circle.", "Which of them has the most corners, and how many?"), ("What does an airport gate sign look like?", "And a sign on a shop door?"),
           ("List four weekdays with a number of visitors for each.", "Which day had the most visitors, and how many more than the lowest?"), ("Explain how a bicycle stays upright.", "Does this also work at walking speed?"),
           ("What is a hash table?", "What happens when two keys collide?"), ("Name three rivers in Europe and their length.", "Which one is the longest, and where does it end?"),
           ("Write a short poem about rain.", "Now make it about snow."), ("How do I boil an egg?", "How much longer does a hard one take?")]


def control(build, _img, out):
    s = Server(build, out, "control")
    same = 0
    for i, (q, f) in enumerate(CONTROL):
        a = s.ask([user(q)], session=f"c{i}")
        r = s.ask(conversation(user(q), a["text"], f), session=f"c{i}")
        CONTROL[i] = (q, f, a["text"], r["text"], r["reused"])
    s.close()
    s = Server(build, out, "control_fresh")
    for i, (q, f, a, t, reused) in enumerate(CONTROL):
        r = s.ask(conversation(user(q), a, f), session=f"d{i}")
        same += r["text"] == t
        say(f"text {i}: {'same text' if r['text'] == t else 'DIFFERENT'} (reused {reused} against {r['reused']} of {r['prompt']} prompt tokens)")
    say(f"same text in {same} of {len(CONTROL)}")
    s.close()


def timing(build, _img, out):
    s = Server(build, out, "time", "--mmproj", os.environ["MMPROJ"])
    say(machine())
    say(f"slots per layer {s.slots}, VRAM at start {s.vram0}")
    text = [user("Write the numbers from one to eighty as words.")]
    row = lambda r: (f"encode {r['t'].get('pf_encode_ms', 0):7.1f}  prefill {r['prefill_ms']:7.1f} ms  first token {r['t']['req_to_first_ms'] if 'req_to_first_ms' in r['t'] else r['t']['setup_ms'] + r['prefill_ms']:7.1f}  "
                     f"decode {1000 * (r['gen'] - 1) / r['decode_ms']:6.2f} tok/s ({r['gen']})  prompt {r['prompt']}  slots {r['t'].get('cache_slots', 0):.0f}")
    for i in range(3):
        say(f"text before {i}:  ", row(s.ask(text, 200, f"t{i}")))
    say(f"VRAM before the first image {vram()}")
    n = 0
    for rep in range(6):
        for name in ("shapes256", "sign576", "chart2072"):
            # another picture every time (a question alone would find the rows in host memory): one changed corner
            from PIL import Image
            im = Image.open(f"{IMG}/{name}.png").convert("RGB")
            im.paste((n % 256, 40 + n, 90), (0, 0, 24, 24))
            n += 1
            im.save(f"{out}/tmp.png")
            with open(f"{out}/tmp.png", "rb") as f:
                part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.read()).decode()}}
            r = s.ask([{"role": "user", "content": [part, {"type": "text", "text": "What is this?"}]}], 60, f"i{n}")
            say(f"{name:10s} {rep} {'(first image)' if n == 1 else '             '}", row(r))
            if n == 1:
                say(f"VRAM after the first image {vram()}")
            say(f"  text after it:              ", row(s.ask(text, 200, f"a{n}")))
    say(f"VRAM at the end {vram()}")
    say(machine())
    s.close()


def first(build, _img, out):
    mm = os.environ["MMPROJ"]
    say(machine())
    for rep in range(3):
        for name in ("shapes256", "sign576", "chart2072"):
            for cold in (False, True):
                s = Server(build, out, "first", "--mmproj", mm)
                s.ask([user("Say hello.")], 20, "w")
                before = vram()
                with open(mm, "rb") as f:
                    if cold:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    else:
                        while f.read(1 << 24):
                            pass
                a = s.ask([user("@" + name, "What is this?")], 20, "i")
                say(f"{name:10s} {rep} {'file not cached' if cold else 'file cached    '}  encode {a['t']['pf_encode_ms']:7.1f}  prefill {a['prefill_ms']:7.1f} ms  prompt {a['prompt']}  VRAM + {vram() - before}")
                s.close()
    say(machine())


T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086]


def ab(a, b, out, *opt):
    """Text only. Every start of a server runs all prompts; the starts alternate A B B A A B. Per prompt the mean of its runs, then the relative difference B - A over the prompts."""
    corpus = {n: open(f"bench/corpus/{n}.txt").read() for n in ("prose_en", "code_py", "code_cpp", "text_de", "text_sv", "text_zh")}
    prompts = ["Explain how a bicycle stays upright.", "Write a Python function that parses a CSV file without the csv module, with tests.", "Tell a short story about a lighthouse keeper.",
               "List the planets of the solar system with one fact about each.", "Explain the difference between TCP and UDP to a beginner.", "Write a poem about rain in four stanzas.",
               "Describe how to bake bread, step by step.", "What are the advantages and disadvantages of electric cars?"]
    prompts += [f"Summarise this text in detail:\n{corpus['prose_en'][i * 16000:(i + 1) * 16000]}" for i in range(3)]
    prompts += [f"Explain this in detail:\n{corpus[n][:16000]}" for n in ("code_py", "code_cpp", "text_de", "text_sv", "text_zh")]
    data = {"A": {}, "B": {}}
    say(machine())
    for start, w in enumerate("ABBAAB"):
        extra = ["--mmproj", os.environ["MMPROJ"]] if w == "B" and "--mmproj-b" in opt else []
        s = Server(a if w == "A" else b, out, f"ab{start}{w}", *extra)
        say(f"start {start} {w}: slots {s.slots}, VRAM {s.vram0}, {machine()}")
        s.ask([user("Warm up: count to fifty.")], 100, "w")
        for i, p in enumerate(prompts):
            r = s.ask([user(p)], 200, f"p{i}")
            data[w].setdefault(i, []).append((1000 * (r["gen"] - 1) / r["decode_ms"], r["prompt"] / r["prefill_ms"] * 1000, r["t"]["generated_hash"], r["prompt"]))
        s.close()
    say(machine())
    same = all(len({x[2] for w in "AB" for x in data[w][i]}) == 1 for i in data["A"])
    say("greedy output of all runs:", "identical" if same else "DIFFERENT")
    for what, k in (("decode tok/s", 0), ("prefill tok/s", 1)):
        d = []
        for i in data["A"]:
            ma, mb = (statistics.mean(x[k] for x in data[w][i]) for w in "AB")
            d.append(100 * (mb / ma - 1))
            say(f"  {what} prompt {i:2d} ({data['A'][i][0][3]} tokens): A {ma:8.2f}  B {mb:8.2f}  {d[-1]:+.2f} %")
        for name, v in (("all prompts", d), ("short prompts", d[:8]), ("long prompts", d[8:])):
            h = T95[len(v) - 1] * statistics.stdev(v) / math.sqrt(len(v))
            say(f"{what}, {name}: B - A {statistics.mean(v):+.3f} % (95 % interval {statistics.mean(v) - h:+.3f} .. {statistics.mean(v) + h:+.3f})")


if __name__ == "__main__":
    cmd, x, y, OUT = sys.argv[1:5]
    os.makedirs(OUT, exist_ok=True)
    log = open(f"{OUT}/{cmd}.txt", "w")
    IMG = y
    {"behaviour": behaviour, "control": control, "first": first, "time": timing, "ab": ab}[cmd](x, y, OUT, *sys.argv[5:])
