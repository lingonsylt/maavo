#!/usr/bin/env python3
"""Measure a RUNNING model server through its streaming OpenAI-compatible API (stdlib only): Strata by default, any other with --url.

usage: server_bench.py <outdir> [--dry-run] [--reps 5] [--warmup 1] [--label TEXT]
                          [--url http://127.0.0.1:8080] [--launch-config FILE | --key-env NAME]
                          [--thinking off|on] [--max-tokens 256] [--long-max-tokens 128]
                          [--long-sizes 4096,16384,32768] [--only chat,code,math,long]
                          [--timeout 1800] [--chars-per-token X]

What it does (all requests sequential, greedy: temperature 0, top_k 1, seed 1):
  * short sets: bench/prompts/{chat,code,math}_{1,2,3}.txt, max_tokens=--max-tokens
  * long prompts of about 4K, 16K and 32K tokens, built deterministically from bench/corpus/prose_en.txt;
    the real length is whatever the server reports as prompt_tokens (a calibration request sizes them)
  * every request starts with a unique tag line so the server's prefix/conversation cache cannot serve it;
    cached tokens reported by the server are still subtracted for the prefill rate
  * per request: TTFT, prefill rate = (prompt_tokens - cached_tokens) / TTFT   (includes the first decode step),
    decode rate = (completion_tokens - 1) / (last_chunk_time - first_chunk_time), completion tokens
  * per case over the repetitions: median, min, max, sample stdev
The API key is read at run time (launch config file, or the env var named by --key-env) and never printed or stored.
With --url the Strata launch config is neither read nor used, unless --launch-config names one.
For Strata, the speculative decoding (MTP) state is read from the launch config and recorded; to compare with it off, relaunch
the server with the MTP spec disabled and run this script again with another --label.
"""
import argparse
import glob
import hashlib
import http.client
import json
import os
import statistics
import sys
import time
import urllib.parse

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LAUNCH_GLOB = os.path.expanduser("~/.local/state/strata/launch/*.json")


# ------------------------------------------------------------------------------------------ config
def read_launch_config(path):
    """Return (config dict or None, path). Picks the launch file that has an api_key and a port."""
    cands = [path] if path else sorted(glob.glob(LAUNCH_GLOB))
    for p in cands:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and "port" in d and ("api_key" in d or "args" in d):
            return d, p
    return None, None


def spec_info(cfg):
    """Describe the server's speculative decoding setup from the launch config (no secrets)."""
    if not cfg:
        return {"known": False, "reason": "no launch config found"}
    args, source = cfg.get("args") or [], "launch config args"
    logp = cfg.get("log")
    try:   # the engine's own start line is the truth about what is running; use the last one in the log
        with open(logp, encoding="utf-8", errors="replace") as f:
            starts = [ln for ln in f if "engine started:" in ln]
        if starts:
            args, source = starts[-1].split("engine started:", 1)[1].split(), "engine log %s" % logp
    except (OSError, TypeError):
        pass

    def opt(name):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None
    return {"known": True, "source": source, "mtp_path": opt("--mtp"), "spec_draft_tokens": opt("--spec"), "spec_min_p": opt("--spec-min-p"),
            "drafting_setting": cfg.get("drafting"), "qwen4_mtp_mode": cfg.get("qwen4_mtp_mode"),
            "mtp_spec_on": ("--mtp" in args and "--spec" in args and opt("--spec") not in (None, "0")),
            "thinking_setting": cfg.get("thinking"), "effort": cfg.get("effort"), "model_name": cfg.get("model_name"),
            "kv": opt("--kv"), "max_context": opt("--max-context")}


# ------------------------------------------------------------------------------------------ prompts
def short_cases():
    out = []
    for kind in ("chat", "code", "math"):
        for i in (1, 2, 3):
            p = os.path.join(REPO, "bench", "prompts", "%s_%d.txt" % (kind, i))
            with open(p, encoding="utf-8") as f:
                out.append({"case": "%s-%d" % (kind, i), "group": kind, "text": f.read().strip(), "kind": "short"})
    return out


def corpus_paragraphs():
    with open(os.path.join(REPO, "bench", "corpus", "prose_en.txt"), encoding="utf-8") as f:
        return [p.strip() for p in f.read().split("\n\n") if p.strip()]


def long_text(n_chars, paras):
    """Deterministic text of ~n_chars: corpus paragraphs cycled, each preceded by a running section number."""
    out, n, i = [], 0, 0
    while n < n_chars:
        p = paras[i % len(paras)]
        block = "Section %d.\n%s" % (i + 1, p)
        out.append(block)
        n += len(block) + 2
        i += 1
    return "\n\n".join(out)[:n_chars].rsplit("\n\n", 1)[0]


QUESTION = "\n\nSummarize the text above in three sentences."


def tagged(case, rep, body):
    tag = "[run %s-%d %s]" % (case, rep, hashlib.sha1(("%s/%d" % (case, rep)).encode()).hexdigest()[:8])
    return tag + "\n" + body


# ------------------------------------------------------------------------------------------ http
class Server:
    def __init__(self, url, key, timeout):
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self.key = key

    def headers(self, mask=False):
        h = {"Content-Type": "application/json", "Accept": "application/json", "Connection": "close", "User-Agent": "maavo-baseline/1"}
        if self.key:
            h["Authorization"] = "Bearer " + ("****" if mask else self.key)
        return h

    def conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def get_json(self, path):
        c = self.conn()
        try:
            c.request("GET", path, headers=self.headers())
            r = c.getresponse()
            body = r.read(1 << 22)
            if r.status != 200:
                return None, "HTTP %d" % r.status
            return json.loads(body), None
        except (OSError, http.client.HTTPException, ValueError) as e:
            return None, "%s: %s" % (type(e).__name__, e)
        finally:
            c.close()

    def post_json(self, path, body):
        c = self.conn()
        try:
            c.request("POST", path, json.dumps(body).encode(), headers=self.headers())
            r = c.getresponse()
            data = r.read(1 << 22)
            return (json.loads(data) if r.status == 200 else None), (None if r.status == 200 else "HTTP %d" % r.status)
        except (OSError, http.client.HTTPException, ValueError) as e:
            return None, "%s: %s" % (type(e).__name__, e)
        finally:
            c.close()

    def stream_chat(self, body):
        """One streamed request. Returns a record dict; times are seconds from dispatch (monotonic)."""
        rec = {"error": None, "chunks": 0, "t_first": None, "t_last": None, "usage": None, "timings": None, "finish": None, "text_chars": 0}
        text = hashlib.sha1()
        t0 = time.monotonic()
        c = self.conn()
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers=dict(self.headers(), Accept="text/event-stream"))
            r = c.getresponse()
            if r.status != 200:
                rec["error"] = "HTTP %d: %s" % (r.status, r.read(300).decode("utf-8", "replace"))
                return rec
            while True:
                line = r.readline(1 << 20)
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                ev = json.loads(data)
                if "error" in ev:
                    rec["error"] = str(ev["error"])[:300]
                    break
                if isinstance(ev.get("usage"), dict):
                    rec["usage"] = ev["usage"]
                if isinstance(ev.get("timings"), dict):
                    rec["timings"] = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    txt = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if txt:
                        now = time.monotonic() - t0
                        if rec["t_first"] is None:
                            rec["t_first"] = now
                        rec["t_last"] = now
                        rec["chunks"] += 1
                        rec["text_chars"] += len(txt)
                        text.update(txt.encode("utf-8", "surrogatepass"))
                    if ch.get("finish_reason"):
                        rec["finish"] = ch["finish_reason"]
        except (OSError, http.client.HTTPException, ValueError) as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
        finally:
            c.close()
        rec["t_total"] = time.monotonic() - t0
        rec["text_sha1"] = text.hexdigest()   # the same greedy request to an unchanged engine gives the same text
        return rec


def request_body(model, prompt, max_tokens, thinking):
    return {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "temperature": 0, "top_p": 1, "top_k": 1, "min_p": 0, "seed": 1, "presence_penalty": 0,
            "repetition_penalty": 1.0, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": thinking == "on"}}


def derive(rec):
    u = rec["usage"] or {}
    pt = u.get("prompt_tokens")
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    ct = u.get("completion_tokens")
    out = {"prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct, "finish": rec["finish"], "chunks": rec["chunks"],
           "ttft_s": rec["t_first"], "total_s": rec.get("t_total"), "error": rec["error"], "server_timings": rec["timings"],
           "usage_present": bool(u), "text_sha1": rec.get("text_sha1")}
    out["prefill_tps"] = (pt - cached) / rec["t_first"] if (pt and rec["t_first"]) else None
    if ct and ct > 1 and rec["t_first"] is not None and rec["t_last"] and rec["t_last"] > rec["t_first"]:
        out["decode_tps"] = (ct - 1) / (rec["t_last"] - rec["t_first"])
    else:
        out["decode_tps"] = None
    return out


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v), "stdev": statistics.stdev(v) if len(v) > 1 else 0.0}


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--url", default=None)
    ap.add_argument("--launch-config", default=None)
    ap.add_argument("--key-env", default=None)
    ap.add_argument("--thinking", choices=("off", "on"), default="off")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--long-max-tokens", type=int, default=128)
    ap.add_argument("--long-sizes", default="4096,16384,32768")
    ap.add_argument("--only", default="chat,code,math,long")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--chars-per-token", type=float, default=None)
    a = ap.parse_args()
    a.label = a.label or ("server" if a.url else "strata")
    if a.reps < 5:
        print("warning: --reps %d is below the required 5" % a.reps, file=sys.stderr)

    cfg, cfg_path = read_launch_config(a.launch_config) if a.launch_config or not a.url else (None, None)   # another server must not get Strata's key
    key = os.environ.get(a.key_env) if a.key_env else (cfg or {}).get("api_key")
    if a.key_env and not key:
        sys.exit("unavailable: environment variable %s is not set" % a.key_env)
    url = a.url or ("http://127.0.0.1:%s" % cfg["port"] if cfg else "http://127.0.0.1:8080")
    srv = Server(url, key, a.timeout)
    spec = spec_info(cfg)
    model = (cfg or {}).get("model_name") or "default"
    only = set(a.only.split(","))
    long_sizes = [int(x) for x in a.long_sizes.split(",")]
    paras = corpus_paragraphs()

    print("server: %s   key: %s   launch config: %s" % (url, "present (hidden)" if key else "none (no Authorization header)", cfg_path))
    print("speculative decoding: %s" % json.dumps(spec))
    if spec.get("known") and spec.get("mtp_spec_on"):
        print("NOTE: MTP speculative decoding is ON in the running server (--spec %s). Numbers below are with it on." % spec["spec_draft_tokens"])
    print("sampling: temperature 0, top_k 1, seed 1; thinking %s; reps %d (+%d warmup)" % (a.thinking, a.reps, a.warmup))

    if not a.dry_run:   # before the calibration, which already names the model
        models, err = srv.get_json("/v1/models")
        if err:
            sys.exit("unavailable: server not reachable at %s (%s)." % (url, err))
        ids = [m.get("id") for m in (models or {}).get("data", []) if isinstance(m, dict)]
        if ids:
            model = ids[0]

    # ---- build the case list
    cases = [c for c in short_cases() if c["group"] in only]
    cpt = a.chars_per_token
    if "long" in only:
        if cpt is None and not a.dry_run:
            # calibrate: tokens = overhead + chars / cpt, from a small and a large non-streamed request
            def pt_of(txt):
                body = request_body(model, txt, 1, a.thinking)
                body["stream"] = False
                body.pop("stream_options", None)
                d, err = srv.post_json("/v1/chat/completions", body)
                if err or not d or "usage" not in d:
                    sys.exit("unavailable: calibration request failed: %s" % err)
                return d["usage"]["prompt_tokens"]
            small, big = long_text(2000, paras) + QUESTION, long_text(24000, paras) + QUESTION
            ps, pb = pt_of(tagged("calib-s", 0, small)), pt_of(tagged("calib-b", 0, big))
            cpt = (len(big) - len(small)) / max(1, (pb - ps))
            print("calibration: %.3f chars/token (%d tokens for %d chars, %d for %d)" % (cpt, ps, len(small), pb, len(big)))
        elif cpt is None:
            cpt = 3.9
            print("dry run: using an UNCALIBRATED %.1f chars/token; a real run calibrates against the server's own tokenizer" % cpt)
        for n in long_sizes:
            cases.append({"case": "long-%dk" % (n // 1024), "group": "long", "text": long_text(int(n * cpt), paras) + QUESTION, "kind": "long", "target_tokens": n})

    # ---- dry run
    if a.dry_run:
        print("\nDRY RUN: nothing is sent. Planned requests (%d warmup + %d measured per case):" % (a.warmup, a.reps))
        print("  GET  %s/v1/models  (headers: %s)" % (url, json.dumps(srv.headers(mask=True))))
        for c in cases:
            body = request_body(model, tagged(c["case"], 1, c["text"]), a.long_max_tokens if c["kind"] == "long" else a.max_tokens, a.thinking)
            shown = dict(body, messages=[{"role": "user", "content": body["messages"][0]["content"][:70].replace("\n", "\\n") + "...[%d chars total]" % len(body["messages"][0]["content"])}])
            print("  POST %s/v1/chat/completions  case=%-12s %s" % (url, c["case"], json.dumps(shown)))
        print("outputs would be written to %s/{results.json,summary.md,config.json}" % a.outdir)
        return 0

    # ---- real run
    os.makedirs(a.outdir, exist_ok=True)
    env = {}
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            if int(open(card + "/mem_info_vram_total").read()) > (8 << 30):
                env["vram_used_before_bytes"] = int(open(card + "/mem_info_vram_used").read())
                hw = glob.glob(card + "/hwmon/hwmon*/power1_cap")
                env["power1_cap_uw"] = int(open(hw[0]).read()) if hw else "unavailable"
                for f in ("pp_dpm_sclk", "pp_dpm_mclk"):
                    env[f] = open(card + "/" + f).read() if os.path.exists(card + "/" + f) else "unavailable"
        except (OSError, ValueError):
            pass
    meminfo = dict(l.split(":", 1) for l in open("/proc/meminfo").read().splitlines() if ":" in l)
    env["MemAvailable_kB"] = meminfo.get("MemAvailable", "").strip()
    results, t_start = [], time.time()
    for c in cases:
        mt = a.long_max_tokens if c["kind"] == "long" else a.max_tokens
        runs = []
        for rep in range(-a.warmup + 1, a.reps + 1):      # rep <= 0 are warmups, recorded but not summarized
            prompt = tagged(c["case"], rep + 100, c["text"])
            rec = srv.stream_chat(request_body(model, prompt, mt, a.thinking))
            d = derive(rec)
            d["rep"] = rep
            d["warmup"] = rep <= 0
            runs.append(d)
            print("%-12s rep %2d%s  prompt %s (cached %s)  ttft %s s  prefill %s t/s  decode %s t/s  tokens %s  %s" % (
                c["case"], rep, " (warmup)" if rep <= 0 else "", d["prompt_tokens"], d["cached_tokens"],
                "%.2f" % d["ttft_s"] if d["ttft_s"] is not None else "NA",
                "%.1f" % d["prefill_tps"] if d["prefill_tps"] else "NA",
                "%.1f" % d["decode_tps"] if d["decode_tps"] else "NA", d["completion_tokens"], d["error"] or d["finish"]))
            if d["error"]:
                break
        meas = [r for r in runs if not r["warmup"] and not r["error"]]
        results.append({"case": c["case"], "group": c["group"], "max_tokens": mt, "runs": runs,
                        "summary": {"prompt_tokens": stats([r["prompt_tokens"] for r in meas]), "ttft_s": stats([r["ttft_s"] for r in meas]),
                                    "prefill_tps": stats([r["prefill_tps"] for r in meas]), "decode_tps": stats([r["decode_tps"] for r in meas]),
                                    "completion_tokens": stats([r["completion_tokens"] for r in meas])},
                        "unavailable": None if len(meas) >= min(a.reps, 5) else "only %d of %d repetitions succeeded" % (len(meas), a.reps)})
    env["wall_s"] = time.time() - t_start
    with open(os.path.join(a.outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"label": a.label, "url": url, "model": model, "thinking": a.thinking, "spec": spec, "env": env, "results": results}, f, indent=1)
    with open(os.path.join(a.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"label": a.label, "argv": sys.argv[1:], "launch_config": cfg_path, "key_source": "env:" + a.key_env if a.key_env else "launch config (not stored)",
                   "spec": spec, "chars_per_token": cpt, "date_utc": time.strftime("%FT%TZ", time.gmtime())}, f, indent=1)
    lines = ["# Server benchmark: %s" % a.label, "", "server %s, model %s, thinking %s, greedy, speculative decoding: %s" % (
        url, model, a.thinking, "MTP on (--spec %s)" % spec.get("spec_draft_tokens") if spec.get("mtp_spec_on") else "not on / unknown"), "",
        "| case | prompt tok | reps | TTFT s (median) | prefill t/s median [min-max] | decode t/s median [min-max] stdev | completion tok (median) |", "|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        if not s["decode_tps"] and not s["prefill_tps"]:
            lines.append("| %s | unavailable: %s | | | | | |" % (r["case"], r["unavailable"] or "no successful run"))
            continue

        def rng(x, fmt="%.1f"):
            return (fmt % x["median"] + " [" + fmt % x["min"] + "-" + fmt % x["max"] + "]") if x else "NA"
        lines.append("| %s | %s | %d | %s | %s | %s sd %s | %s |" % (
            r["case"], "%.0f" % s["prompt_tokens"]["median"] if s["prompt_tokens"] else "NA", s["decode_tps"]["n"] if s["decode_tps"] else 0,
            "%.2f" % s["ttft_s"]["median"] if s["ttft_s"] else "NA", rng(s["prefill_tps"]), rng(s["decode_tps"]),
            "%.1f" % s["decode_tps"]["stdev"] if s["decode_tps"] else "NA", "%.0f" % s["completion_tokens"]["median"] if s["completion_tokens"] else "NA"))
    with open(os.path.join(a.outdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
