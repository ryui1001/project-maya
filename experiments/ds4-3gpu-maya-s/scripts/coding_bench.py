#!/usr/bin/env python3
"""Realistic coding task speed benchmark on maya-ds4 (33-ar2-fp16)."""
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

def wait_ready(timeout_s=400):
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

def run_chat(label, messages, reasoning_effort="off", max_tokens=1024):
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first = None
    t_first_content = None
    reasoning_chunks = []
    content_chunks = []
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
                rc = delta.get("reasoning_content") or ""
                cc = delta.get("content") or ""
                if rc or cc:
                    if t_first is None:
                        t_first = time.perf_counter()
                if rc:
                    reasoning_chunks.append(rc)
                if cc:
                    if t_first_content is None:
                        t_first_content = time.perf_counter()
                    content_chunks.append(cc)
    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first else (t_end - t_start)
    tt_code = (t_first_content - t_start) if t_first_content else (t_end - t_start)
    gen_s = (t_end - t_first) if t_first and t_end > t_first else 0.001
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    decode_tps = (max(0, ctok - 1) / gen_s) if ctok > 1 else 0.0
    prefill_tps = (ptok / ttft) if ptok and ttft > 0 else 0.0
    full_content = "".join(content_chunks)
    res = {
        "label": label,
        "reasoning_effort": reasoning_effort,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 2),
        "tt_answer_s": round(tt_code, 2),
        "total_s": round(t_end - t_start, 2),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "reasoning_chars": len("".join(reasoning_chunks)),
        "content_chars": len(full_content),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res, full_content

def main():
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    ld = f"{OPT}/cuda-compat/lib:{CU13}/lib"
    env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld

    srv_log = open(OPT / "coding-bench-server.log", "w")
    proc = subprocess.Popen(
        [str(OPT / "maya.sh"), "--plain", "--config", str(OPT / "maya-ds4.json")],
        cwd=str(OPT),
        env=env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    results = []
    try:
        load_s = wait_ready(timeout_s=400)
        print(f"SERVER_READY in {load_s:.1f}s", flush=True)

        # Task 1: New Python implementation (Thinking OFF)
        r1, _ = run_chat(
            "1_new_impl_python",
            [{"role": "user", "content": (
                "Write a production-ready, thread-safe Python 3.12 TTL-LRU cache class `TTLLRUCache[K, V]` "
                "using only the standard library. Support `get`, `put`, `delete`, `stats()` (hits/misses/evictions/expired), "
                "monotonic clock injection for deterministic tests, and include a concise `unittest` suite covering concurrency and expiration."
            )}],
            reasoning_effort="off",
            max_tokens=1024,
        )
        results.append(r1)

        # Task 2: Refactor existing repo file (~4K tokens input, Thinking OFF)
        code_src = (OPT / "experiments/ds4-3gpu-maya-s/scripts/longctx_gate.py").read_text()
        plan_src = (OPT / "experiments/ds4-3gpu-maya-s/PLAN.md").read_text()
        t2_msgs = [
            {"role": "user", "content": (
                f"Here is our project context and benchmark script:\n\n"
                f"### PLAN.md\n```markdown\n{plan_src}\n```\n\n"
                f"### longctx_gate.py\n```python\n{code_src}\n```\n\n"
                "Refactor `longctx_gate.py` so that: (1) HTTP streaming and SSE parsing live in a clean reusable helper with retry/backoff, "
                "(2) VRAM/RAM snapshots via `nvidia-smi` and `/proc/meminfo` are captured per case, and (3) output is typed with dataclasses. "
                "Output the refactored Python code directly."
            )}
        ]
        r2, a2 = run_chat("2_refactor_4k_ctx", t2_msgs, reasoning_effort="off", max_tokens=1024)
        results.append(r2)

        # Task 3: 2nd-turn follow-up on Task 2 (KV cache reuse!)
        t3_msgs = t2_msgs + [
            {"role": "assistant", "content": a2},
            {"role": "user", "content": "Now write a concise pytest test file mocking the SSE stream and `/proc/meminfo` to verify the refactored code."}
        ]
        r3, _ = run_chat("3_followup_kv_reuse", t3_msgs, reasoning_effort="off", max_tokens=768)
        results.append(r3)

        # Task 4: Subtle CUDA/C++ bug diagnosis + fix with Thinking=medium
        r4, _ = run_chat(
            "4_cuda_bugfix_think_med",
            [{"role": "user", "content": (
                "Find every subtle bug in this CUDA warp-level row-reduction kernel (sm_86, blockDim.x=256) and provide the corrected kernel:\n"
                "```cuda\n"
                "__global__ void row_sum_f16(const half* __restrict__ x, float* __restrict__ out, int rows, int cols) {\n"
                "    __shared__ float smem[8];\n"
                "    int row = blockIdx.x;\n"
                "    if (row >= rows) return;\n"
                "    float acc = 0.0f;\n"
                "    for (int c = threadIdx.x; c < cols; c += blockDim.x)\n"
                "        acc += __half2float(x[row * cols + c]);\n"
                "    for (int off = 16; off > 0; off >>= 1)\n"
                "        acc += __shfl_down_sync(0xffffffff, acc, off);\n"
                "    if (threadIdx.x % 32 == 0) smem[threadIdx.x / 32] = acc;\n"
                "    if (threadIdx.x < 8) {\n"
                "        float v = smem[threadIdx.x];\n"
                "        for (int off = 4; off > 0; off >>= 1)\n"
                "            v += __shfl_down_sync(0xff, v, off);\n"
                "        if (threadIdx.x == 0) out[row] = v;\n"
                "    }\n"
                "}\n```"
            )}],
            reasoning_effort="medium",
            max_tokens=1536,
        )
        results.append(r4)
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

    out_path = OPT / "experiments/ds4-3gpu-maya-s/coding-bench-results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("CODING_BENCH_DONE", flush=True)

if __name__ == "__main__":
    main()
