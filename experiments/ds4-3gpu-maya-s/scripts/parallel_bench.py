#!/usr/bin/env python3
"""Concurrent request throughput & isolation benchmark on maya-ds4 (256K, --parallel 4)."""
import concurrent.futures
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

OPT = Path("/home/inui/デスクトップ/interests/local_llm/maya-ds4-opt")
CU13 = Path("/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/llama-toolchain/lib/python3.12/site-packages/nvidia/cu13")
BASE_URL = "http://127.0.0.1:8080"

PROMPTS = [
    "Write a concise Python 3.12 async rate limiter using a token bucket algorithm with unit tests.",
    "Write a concise C++20 lock-free single-producer single-consumer ring buffer template with comments.",
    "Write a concise Python script that parses JSONL experiment logs and renders a Markdown comparison table.",
    "Write a concise Bash + Python watchdog that monitors NVIDIA GPU memory and temperature and logs CSV.",
]

def wait_ready(timeout_s=450):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Server not ready within {timeout_s}s")

def one_req(idx, prompt, max_tokens=512):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": f"[REQ-{idx}-{int(time.time())}] {prompt}"}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "off",
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and t_first is None:
                    t_first = time.perf_counter()
    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = (t1 - t_first) if t_first and t1 > t_first else 0.001
    ctok = usage.get("completion_tokens", 0)
    return {
        "idx": idx,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 2),
        "wall_s": round(t1 - t0, 2),
        "user_tps": round(max(0, ctok - 1) / gen_s, 1) if ctok > 1 else 0.0,
    }

def run_concurrency(n):
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(one_req, i, PROMPTS[i % len(PROMPTS)], 512) for i in range(n)]
        items = [f.result() for f in futs]
    wall = time.perf_counter() - t_start
    total_ctok = sum(x["completion_tokens"] for x in items)
    avg_user = sum(x["user_tps"] for x in items) / len(items)
    avg_ttft = sum(x["ttft_s"] for x in items) / len(items)
    res = {
        "concurrency": n,
        "wall_s": round(wall, 2),
        "total_tokens": total_ctok,
        "aggregate_tps": round(total_ctok / wall, 1),
        "avg_user_tps": round(avg_user, 1),
        "min_user_tps": round(min(x["user_tps"] for x in items), 1),
        "max_user_tps": round(max(x["user_tps"] for x in items), 1),
        "avg_ttft_s": round(avg_ttft, 2),
        "items": items,
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res

def main():
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    ld = f"{OPT}/cuda-compat/lib:{CU13}/lib"
    env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld

    srv_log = open(OPT / "parallel-bench-server.log", "w")
    proc = subprocess.Popen(
        [str(OPT / "maya.sh"), "--plain", "--config", str(OPT / "maya-ds4-37-256k-par4.json")],
        cwd=str(OPT),
        env=env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    out = {"benchmarks": [], "concurrent_check_rc": None}
    try:
        load_s = wait_ready(timeout_s=450)
        print(f"SERVER_READY in {load_s:.1f}s", flush=True)
        for n in [1, 2, 4]:
            out["benchmarks"].append(run_concurrency(n))
            time.sleep(2)
        # Run built-in 4-client 2-turn state isolation check
        chk = subprocess.run(
            [str(OPT / ".venv/bin/python"), str(OPT / "tools/ds4/concurrent_check.py"),
             "--url", f"{BASE_URL}/v1", "--clients", "4", "--rounds", "1", "--turns", "2", "--strict"],
            cwd=str(OPT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        out["concurrent_check_rc"] = chk.returncode
        out["concurrent_check_out"] = (chk.stdout + "\n" + chk.stderr).strip()[-1000:]
        print(f"CONCURRENT_CHECK rc={chk.returncode}", flush=True)
        print(out["concurrent_check_out"], flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                pass
        srv_log.close()

    (OPT / "experiments/ds4-3gpu-maya-s/parallel-bench-results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )
    print("PARALLEL_BENCH_DONE", flush=True)

if __name__ == "__main__":
    main()
