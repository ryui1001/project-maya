#!/usr/bin/env python3
"""Long-context (32K / 64K / ~115K) speed + needle-in-a-haystack stability gate for Maya-DS4."""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OPT = Path("/home/inui/デスクトップ/interests/local_llm/maya-ds4-opt")
CU13 = Path("/home/inui/デスクトップ/interests/local_llm/reports/rans-hllc-runtime-20261108/llama-toolchain/lib/python3.12/site-packages/nvidia/cu13")
PORT = 8080
BASE_URL = f"http://127.0.0.1:{PORT}"

# Build varied non-trivial haystack paragraphs (~80-100 tokens each)
TOPICS = [
    "In thermal-fluid topology optimization, Darcy porosity interpolation couples Brinkman penalization with conjugate heat transfer across multi-scale lattice cells.",
    "CUDA kernel occupancy on Ampere sm_86 depends on register pressure per thread, shared memory bank conflicts, and asynchronous global-to-shared copy pipelines.",
    "Mixture-of-Experts routing distributes token hidden states across sparse feed-forward blocks while keeping shared experts and attention projections resident in VRAM.",
    "Non-Uniform Memory Access topologies on four-node EPYC processors require stripe-aligned page placement to sustain peak eight-channel DDR4 streaming bandwidth.",
    "Speculative decoding verifies multiple candidate tokens in parallel through a single target forward pass, amortizing weight-read bandwidth across accepted positions.",
    "Finite volume Navier-Stokes solvers enforce flux conservation across unstructured hexahedral meshes using upwind convection schemes and pressure-velocity coupling.",
]

def build_prompt(target_tokens: int, needle_code: str, depth_frac: float, nonce: str) -> str:
    # ~4 chars per token roughly; target slightly conservative and report exact prompt_tokens from server
    lines = [f"[SESSION_NONCE:{nonce}] You are reading a long technical archive. Read carefully.\n"]
    # Estimate ~28 tokens per line
    n_lines = max(100, target_tokens // 72)
    needle_idx = int(n_lines * depth_frac)
    rng = random.Random(hash(nonce) & 0xFFFFFFFF)
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"\n[CRITICAL ARCHIVE RECORD #{i:05d}] The verified calibration passcode for reactor bay 7 is: {needle_code}. "
                f"Repeat this exact passcode verbatim when asked.\n\n"
            )
        else:
            t1 = TOPICS[i % len(TOPICS)]
            t2 = TOPICS[(i * 7 + rng.randint(0, 5)) % len(TOPICS)]
            lines.append(f"Section {i:05d} (rev {rng.randint(100,999)}): {t1} Additionally, note {rng.randint(1000,9999)}: {t2}\n")
    lines.append(
        "\nQuestion: What is the exact verified calibration passcode for reactor bay 7 mentioned in the archive above? "
        "First output the exact passcode on the first line, then write a concise 150-word technical summary of the main themes in the archive."
    )
    return "".join(lines)

def wait_ready(timeout_s=300):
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

def run_case(label: str, target_tokens: int, depth_frac: float):
    nonce = f"{label}-{int(time.time())}-{random.randint(1000,9999)}"
    needle = f"SIGMA-{random.randint(100000,999999)}-K9"
    prompt = build_prompt(target_tokens, needle, depth_frac, nonce)
    body = json.dumps({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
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
    t_start = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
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
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    full_text = "".join(chunks)
    ttft = (t_first - t_start) if t_first else (t_end - t_start)
    gen_s = (t_end - t_first) if t_first and t_end > t_first else 0.001
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    prefill_tps = (ptok / ttft) if ptok and ttft > 0 else 0.0
    decode_tps = (max(0, ctok - 1) / gen_s) if ctok > 1 else 0.0
    found = needle in full_text
    res = {
        "label": label,
        "target_tokens": target_tokens,
        "depth_frac": depth_frac,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 2),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "needle": needle,
        "needle_found": found,
        "preview": full_text[:180].replace("\n", " "),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(OPT / 'maya-ds4.json'))
    ap.add_argument('--out', default=str(OPT / 'experiments/ds4-3gpu-maya-s/longctx-results.json'))
    cli = ap.parse_args()
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    ld = f"{OPT}/cuda-compat/lib:{CU13}/lib"
    env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld
    # Start server using maya-ds4-opt/maya-ds4.json (Phase 1 Winner)
    srv_log = open(OPT / "longctx-server.log", "w")
    proc = subprocess.Popen(
        [str(OPT / "maya.sh"), "--plain", "--config", cli.config],
        cwd=str(OPT),
        env=env,
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    results = []
    try:
        load_s = wait_ready(timeout_s=600)
        print(f"SERVER_READY in {load_s:.1f}s", flush=True)
        for label, toks, depth in [
            ("32k_depth50", 32000, 0.50),
            ("64k_depth50", 64000, 0.50),
            ("112k_depth80", 112000, 0.80),
        ]:
            results.append(run_case(label, toks, depth))
    finally:
        # Clean graceful shutdown (SIGINT to process group, wait up to 30s)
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

    out_path = Path(cli.out)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("LONGCTX_GATE_DONE", flush=True)

if __name__ == "__main__":
    main()
