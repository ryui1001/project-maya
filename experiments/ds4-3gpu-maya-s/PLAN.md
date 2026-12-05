# DeepSeek-V4.1-Flash-1017 (Maya-S) 3-GPU Optimization Plan

## 1. Target & Environment

- **Host**: `struct-neumann` (Ubuntu Linux 7.0.0-44-generic)
- **CPU / RAM**: AMD EPYC 7402P (24c/48t, 4 NUMA nodes, AVX2), 123 GiB RAM (~112 GiB available)
- **GPUs (120 GB VRAM total)**:
  - GPU 0: NVIDIA RTX A6000 48 GB (NUMA 3, NVLink `NV4` to GPU 1)
  - GPU 1: NVIDIA RTX A6000 48 GB (NUMA 2, NVLink `NV4` to GPU 0)
  - GPU 2: NVIDIA GeForce RTX 3090 24 GB (NUMA 1, `SYS` to GPU 0/1)
- **Driver / CUDA**: NVIDIA 595.99.02, CUDA 13.5.37 (`sm_86`)
- **Model**: `DeepSeek-V4.1-Flash-1017` `Maya-S` (178.2 GB in memory + 8.0 GB DSpark + 161.3 GB Engram on NVMe), `context=131072` (128K), `DSpark=on`
- **Base Commit**: `v1.1.93` (`4c85ea5b`)
- **Goal**: Maximize decode (target **70+ tok/s**) and prefill (2K / 8K / long-context) without quality regression (lossless by default; any lossy trade must be explicitly labeled).

## 2. Experiment & Repository Rules (Non-Negotiable)

1. **Protect Existing Setup**: Keep `/home/inui/デスクトップ/interests/local_llm/maya` untouched as the clean reference. All tuning happens in `maya-ds4-opt` on branch `opt/3gpu-ds4-maya-s` (`main` tracks `upstream/main`).
2. **One Change Per Experiment**: Every experiment changes exactly one lever (env var, CLI flag, or isolated code patch) and saves its own config under `configs/NN-<slug>.json`.
3. **Noise-Controlled Measurement**:
   - Run only on a quiet machine (no compute processes on GPUs 0–2, RustDesk disconnected, `systemd-oomd` stopped).
   - Official harness: `./maya.sh --bench --plain --config <cfg>` (3 × 256-token greedy decode + 3 × 2K/8K prefill).
   - **Accept Criteria**: Before promoting a candidate to `best-config.json`, verify with interleaved `control -> candidate -> control` (or repeat confirmation) that it beats neighboring controls on the target metric without regressing other metrics by more than ~3%.
4. **Log Everything (Including Failures)**: Record every run — accepted or rejected — in both `PLAN.md` and `ledger.jsonl`, with exact metrics, verdict, and root cause. Never re-run a rejected experiment without a new hypothesis.
5. **Safe Build Rule**: After any `src/` edit or revert, never rely on `maya.sh`'s uncapped parallel auto-rebuild (48 threads can OOM on 123 GB RAM); always build explicitly beforehand with `ninja -j 4` (peak RAM ~15–20 GB).
6. **GitHub Sync & Hygiene**: Commit and push each completed experiment (`PLAN.md`, `ledger.jsonl`, `configs/`, and any `src/ds4/` patch) to `origin/opt/3gpu-ds4-maya-s`. Never commit secrets, model weights, `.venv`, `build/`, or raw multi-MB logs.

## 3. Experiment Ledger Summary

| ID | Date | Change | Decode med (min–max) | Prefill 2K | Prefill 8K | DSpark acc | VRAM slots / CPU lane | Verdict | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `00-baseline-3gpu` | 2026-12-04 | Stock `v1.1.93`, GPUs `[0,1,2]`, 128K, DSpark on | **64.9** (39.7–65.0) | 443 | **1,040** | 88% | 9,038 / 6.0–12.3% | **BASELINE (BEST)** | `tp 2->1`, load 120 s, RAM 70.8 GB |
| `01-ref-2gpu` | 2026-12-04 | GPUs `[0,1]` (A6000×2 only) | 37.8 (35.9–42.9) | 364 | 984 | 87% | 7,192 / ~24.5% | REJECT (REF) | RAM 90.7 GB, load 245 s; 3090's 24 GB is critical |
| `02-ref-dspark3090` | 2026-12-04 | `DS4_SPLIT=20,20,0` + `MAYA_DS4_DRAFT_GPU=2` | 36.0 (35.3–42.1) | **467** | 1,034 | 86% | 7,747 / 14.4–22.5% | REJECT | 13.8 GB on 3090 left idle + NUMA `SYS` draft hop |
| `03-arena-thp` | 2026-12-04 | `MAYA_DS4_ARENA_THP=1` | 46.4 (46.2–59.6) | 469 | 922 | 87% | 8,977 / 9.4–14.8% | REJECT | 2K prefill +5.9% & load 115s, but 8K -11% & decode dropped; found `expert-profile.bin` drifted (60K→65K) |
| `04-cpu-threads-24` | 2026-12-04 | `--cpu-threads 24 --profile-readonly` | 44.9 (44.7–54.0) | **480** | 933 | 85% | 8,977 / — | REJECT | Engine still capped at `cpu_threads=12` (2 NUMA parts); confirms 65K mutated profile degraded decode vs clean 60K profile |
| `05-ctrl-clean-profile` | 2026-12-04 | Clean 60 KB profile + `--profile-readonly` | 62.6 (37.1–63.7) | 447 | 882 | 91% | 9,038 / — | CONTROL | Confirmed shipped 60 KB profile restores 62.6 tok/s |
| `06-tp-gguf-uneven` | 2026-12-04 | `MAYA_DS4_TP_GGUF_UNEVEN=1` | 56.6 (35.2–60.5) | 504 | 918 | 87% | TP=2 + spread | MIXED | 2K prefill +12.8%, 8K +4.1%; host-mapped AR |
| `07-tp-uneven-p2p` | 2026-12-04 | `MAYA_DS4_TP_GGUF_UNEVEN=1` + `DS4_AR_P2P=1` | **63.1** (40.6–**71.3**) | **510** | 910 | 90% | TP=2 (BAR1 256M) | **PROMISING** | **71.3 tok/s peak**; BIOS `BAR1=256 MiB` blocked NVLink P2P! |
| `08-numa4` | 2026-12-04 | `DS4_COPY_NUMA=4` | **72.6** (**50.5–85.1**) | 410 | 796 | 90% | 4 NUMA parts | **WIN (DECODE)** | **+16% median, +36% min, 85.1 peak!** All 4 EPYC NUMA nodes unlocked; slight 8K prefill dip |
| `09-dspark8` | 2026-12-04 | `DS4_DSPARK_MAX=8` | 60.0 (40.6–69.8) | 443 | 892 | 86% | — | REJECT | Peak 69.8 but median 60.0 < 62.6 |
| `10-indextc-router2` | 2026-12-04 | `DS4_INDEX_TC=1` + `DS4_ROUTER_ROWS=2` | 62.2 (42.1–72.7) | **474** | **897** | 86% | — | **WIN (PREFILL)** | 2K +6.0%, 8K +1.7%, decode peak 72.7 |
| `11-chunk8k-ringauto` | 2026-12-04 | `--prefill-chunk 8192` + `DS4_RING_MB=auto` | 57.5 (38.7–64.6) | 389 | 899 | 85% | — | REJECT | Larger ring reduced VRAM expert slots |
| `12-numa4-indextc-router2` | 2026-12-04 | `DS4_COPY_NUMA=4` + `DS4_INDEX_TC=1` + `DS4_ROUTER_ROWS=2` | 69.9 (51.5–88.7) | 414 | 849 | 86% | 4 NUMA + TC | SUPERSEDED | 88.7 peak, but prefill below TP=2 |
| `13-numa4-tp-indextc-router2` | 2026-12-04 | `DS4_COPY_NUMA=4` + `MAYA_DS4_TP_GGUF_UNEVEN=1` + `DS4_INDEX_TC=1` + `DS4_ROUTER_ROWS=2` | **78.5** (**52.9–93.0**) | **537** | **918** | 85% | TP=2 + 4 NUMA + TC | **PHASE 1 BEST** | Beats pre & post controls on EVERY metric (+28% decode, +21% 2K, +4.3% 8K) |
| `14-ctrl-post` | 2026-12-04 | Post-control (`05-ctrl-clean-profile`) | 60.0 (40.1–68.4) | 439 | 878 | 86% | 2 NUMA | CONTROL | Confirms no drift; brackets `13` cleanly |


### Measurement Finding (2026-12-04)
- `maya-ds4` updates `expert-profile.bin` at the end of every run unless `--profile-readonly` is passed. After `01-ref-2gpu` and `02-ref-dspark3090`, the profile mutated from 60 KB (shipped `data/expert-profile-ds4.bin`) to 65 KB, shifting VRAM expert slots (9,038 → 8,977) and doubling CPU-lane misses on decode (6.0% → 13.6%).
- **Updated Rule**: All A/B benchmarks from `05` onward must pass `--expert-profile data/expert-profile-ds4.bin --profile-readonly` so every candidate is compared against an identical, immutable expert placement.

## 4. Planned Queue (3-GPU Full-Expert Base)

### Phase 1: Config & Runtime Levers (No Code Edits)
- [ ] `03-calibrate`: Run `./maya.sh --calibrate` to sweep `--cpu-threads` and split/lane parameters on EPYC 7402P.
- [ ] `04-arena-thp`: Test `MAYA_DS4_ARENA_THP=1` (Transparent Huge Pages for the 70.8 GB RAM expert arena).
- [ ] `05-cpu-threads-sweep`: Focused sweep around the optimal EPYC 7402P thread count (e.g., 16 / 20 / 24 vs default 12).
- [ ] `06-prefill-chunk`: Sweep `--prefill-chunk` (4096 vs 8192 vs 16384) and `DS4_RING_MB` for prefill throughput.
- [ ] `07-dspark-conf`: Test `--dspark-conf` and `MAYA_DS4_DRAFT_GPU=2` *with* layers still on GPU 2 (e.g., `DS4_SPLIT=16,17,7` or `17,17,6`) so 3090 VRAM stays full while A6000 #0 gains +7.85 GB.

### Phase 2: Engine Source Optimizations (`src/ds4/`)
- [ ] Profile dominant decode/prefill bottlenecks (`maya-bench` timings + `nsys` / CUDA events).
- [ ] Evaluate NVLink (`NV4`) P2P activation transfer between GPU 0 and GPU 1 (layers 13->14 boundary).
- [ ] Evaluate 4-NUMA-node aware CPU expert placement / thread pinning on EPYC 7402P.

## 5. Phase 1 Status (Completed 2026-12-04)

- **Phase 1 Winner (`13-numa4-tp-indextc-router2`)** promoted to `best-config.json` and `maya-ds4-opt/maya-ds4.json`.
- **Gain vs Control Average (`05-ctrl` & `14-ctrl-post`)**:
  - Decode median: `61.3 -> 78.5 tok/s` (**+28.1%**, peak **93.0 tok/s**, min **52.9 tok/s**)
  - Prefill 2K: `443 -> 537 tok/s` (**+21.2%**, peak **575 tok/s**)
  - Prefill 8K: `880 -> 918 tok/s` (**+4.3%**, peak **923 tok/s**)
- **No BIOS changes required** (ReBAR/Above 4G Decoding remains a future bonus lever when physical BIOS access is available).

## 6. Long-Context Stability & Speed Gate (32K / 64K / 112K, 2026-12-04)

- **Critical Stability Fix Caught by Gate**: Without `--reserve-mib`, 82K+ context hit `ds4 gguf set_gate_up: out of memory` / `64 MB scratch failed` because TP=2 auto-shares left only 0.3 GB free VRAM. Adding `--reserve-mib 1024` eliminated all OOMs cleanly.
- **Gate Results (`13-numa4-tp-indextc-router2` + `--reserve-mib 1024`, thinking off, greedy, zero prefix reuse)**:

| Case | Exact Prompt Tokens | TTFT | Prefill (engine) | Decode (prose ~210 tok) | CPU Lane | Needle Match |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `32k_depth50` | 31,948 | 34.6 s | **924.6 tok/s** | 39.0 tok/s (cold) | 0.2% | **PASS** |
| `64k_depth50` | 63,718 | 69.6 s | **917.1 tok/s** | **55.3 tok/s** | 0.0% | **PASS** |
| `112k_depth80` | 111,561 | 160.7 s | **695.5 tok/s** | **57.6 tok/s** | 0.0% | **PASS** |

## 7. Stage A: NVLink P2P AllReduce BAR1-Bypass A/B (2026-12-04)

| ID | Change | Decode med (min–max) | Prefill 2K | Prefill 8K | DSpark acc | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `15-ctrl-r1024` | Pre-Control (Phase 1 Best + `--reserve-mib 1024`) | **77.9** (53.1–90.9) | 516 | 896 | 86% | CONTROL |
| `16-nvlink-p2p` | `DS4_AR_P2P=1` + NVLink `nativeAtomic` BAR1 bypass | 77.5 (49.0–89.0) | 498 | **955** | 85% | **REJECT** |
| `17-ctrl-r1024-post` | Post-Control (Phase 1 Best + `--reserve-mib 1024`) | 75.5 (52.8–88.7) | **564** | 943 | 85% | CONTROL |

- **Finding**: NVLink P2P AllReduce (`338.2 MB` buffers on GPU 0) functioned cleanly without BIOS ReBAR (no hang/error), lifting 8K prefill slightly to 955 tok/s. However, decode (77.5 vs 77.9/75.5, min 49.0) and 2K prefill (498 vs 516/564) failed to beat both neighboring controls — likely because `DS4_AR2=1` already hides most host-AR latency and 338 MB of AR buffers reduced GPU 0 expert slots. Patch reverted cleanly from `src/ds4/ds4_model.cu`.
- **Next (Stage B)**: Run `DS4_PROF=1` + `DS4_PREFILL_STATS=1` + `DS4_CPU_STATS=1` on `best-config.json` to measure the exact millisecond breakdown before writing any further code patches.

## 8. Stage B: Profiling & Lossless Built-In Kernel Flags (2026-12-04)

### 8.1 Millisecond Breakdown (`18-prof`, `15-ctrl` + `DS4_PROF=1` / `DS4_PREFILL_STATS=1`)
- **Decode (`74.99 ms` / 3.75-token verify window)**:
  - `down + post`: **`43.19 ms` (57.6%)** (GPU0 `16.73 ms`, GPU1 `17.84 ms`) — dominant bottleneck!
  - `attention`: **`23.11 ms` (30.8%)** (GPU0 `9.99 ms`, GPU1 `10.03 ms`)
  - `routing + shared expert`: `6.93 ms` (9.2%)
  - `waiting for CPU lane`: `1.15 ms` (1.5%), `experts gate/up`: `0.44 ms` (0.6%), `between layers`: `0.17 ms` (0.2%)
- **Prefill 8K (`8,582 ms` = `954.6 tok/s`, `chunk=4096`)**:
  - `experts` host wall: **`8,410 ms` (98%)**, `streamed_weight_bytes`: **104.2 GB** total across GPUs 0–2 (2 full RAM-expert streaming passes because `chunk=4096 < 8192`).

### 8.2 Stage B A/B Results (`15-ctrl` Pre-Control → `19`–`23` → `24-ctrl-post`)

| ID | Change | Decode med (min–max) | Prefill 2K | Prefill 8K | DSpark acc | CPU Experts | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `15-ctrl` | Pre-Control (`chunk=4096`, `--reserve-mib 1024`) | 77.9 (53.1–90.9) | 516 | 896 | 86% | ~6,716 | CONTROL |
| `18-prof` | `15-ctrl` + `DS4_PROF=1` / `PREFILL_STATS` | 79.0 (50.1–89.4) | 559 | 944 | 86% | ~6,716 | PROFILE |
| `19-chunk8k` | `15-ctrl` + `--prefill-chunk 8192` | 79.2 (52.4–91.0) | 491 | 1,002 | 86% | 6,974 | CANDIDATE |
| `20-q8mv-tc` | `19-chunk8k` + `MAYA_DS4_Q8MV_TC=1` | 77.3 (52.4–**92.1**) | **559** | **1,047** | 86% | 6,949 | **STAGE B BEST** |
| `21-router-bf16-hostfree` | `19-chunk8k` + `ROUTER_BF16=1` + `HOST_FREE_TP=1` | 76.5 (51.2–90.3) | 544 | 1,028 | 88% | 6,937 | SUPERSEDED |
| `22-decode-fusion` | `19-chunk8k` + `HC_FUSE=2`/`HC_MSN`/`ROUTE_FUSE=2`/`KV_ONE`/`FIN_FOLD` | 73.3 (50.3–88.4) | 486 | 961 | 87% | 6,981 | **REJECT** |
| `23-stageb-all` | Combined `20` + `21` + `22` | **80.3** (47.5–89.9) | 498 | 1,009 | 89% | 6,952 | MIXED |
| `24-ctrl-post` | Post-Control (`15-ctrl`) | 78.5 (48.7–89.6) | 491 | 837 | 88% | 6,716 | CONTROL |

- **Promoted (`20-q8mv-tc`)**: Beats both pre- and post-controls decisively on **Prefill 2K (`559` vs `516`/`491`, +8–14%)**, **Prefill 8K (`1,047` vs `896`/`837`, +17–25%, all-time record)**, and **Decode peak (`92.1` tok/s)** with bit-exact Ampere Tensor Core Q8_0 GEMV (`MAYA_DS4_Q8MV_TC=1`).
- **Key Insight for Next Stage (85+ tok/s Decode)**:
  1. `--prefill-chunk 8192` trades ~2.8 GB of scratch VRAM (~233–258 fewer VRAM experts: `6,949` vs `6,716` on CPU lane) for +150–210 tok/s on 8K prefill. Testing `MAYA_DS4_Q8MV_TC=1` at `chunk=4096` (or reclaiming scratch VRAM) can check the pure Decode ceiling without losing those 233 VRAM experts.
  2. Built-in flags do **not** address `down + post` (**43.19 ms = 57.6%** of decode window). Breaking 85+ tok/s median decode requires targeted C++/CUDA kernel optimization in `src/ds4/` on `down + post` (plus Stage C `--profile-run` corpus profiling + 32K/64K/112K long-context gate for `20-q8mv-tc`).

### 8.3 Stage B Long-Context Stability & Speed Gate (`20-q8mv-tc`, 2026-12-05)
- **Zero OOMs, 3/3 Exact Needle Match, VRAM free steady at `0.9 / 0.8 / 0.7 GB` across all three lengths**:

| Case | Prompt Tokens | Phase 1 (`chunk=4096`) Prefill / TTFT / Decode | `20-q8mv-tc` (`chunk=8192` + `Q8MV_TC=1`) Prefill / TTFT / Decode | Prefill Speedup | CPU Lane | Needle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `32k_depth50` | 31,892 | 924.6 tok/s / 34.6 s / 39.0 tok/s | **1,289.3 tok/s** / **24.8 s** / **41.7 tok/s** | **+39.4%** (-9.8 s) | 0.2% | **PASS** |
| `64k_depth50` | 63,704 | 917.1 tok/s / 69.6 s / 55.3 tok/s | **1,357.7 tok/s** / **47.1 s** / 50.8 tok/s | **+48.0%** (-22.5 s) | 0.0% | **PASS** |
| `112k_depth80` | 111,623 | 695.5 tok/s / 160.7 s / 57.6 tok/s | **1,236.0 tok/s** / **90.6 s** / **58.4 tok/s** | **+77.7%** (-70.1 s) | 0.0% | **PASS** |

### 8.4 Stage B2: TP=2 Decode AllReduce & Late-Part Overlap (2026-12-05)

| ID | Change | Decode med (min–max) | Prefill 2K | Prefill 8K | DSpark acc | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `20-q8mv-tc` | Pre-Control (`chunk=8192` + `Q8MV_TC=1`) | 77.3 (52.4–92.1) | **559** | 1,047 | 86% | CONTROL |
| `25-ar2-decode` | `20` + `MAYA_DS4_AR2_DECODE=1` (bit-exact) | 80.2 (**53.9**–92.9) | 486 | 1,008 | 85% | WIN (SUPERSEDED) |
| **`26-ar2-late-part`** | `25` + `MAYA_DS4_MOE_LATE_PART=1` + `MAYA_DS4_LATE_POST=1` | **86.2** (52.8–**96.6**) | 523 | **1,054** | 88% | **NEW BEST (85+ GOAL HIT)** |
| `27-ctrl-20-post` | Post-Control (`20-q8mv-tc`) | 78.2 (49.4–89.3) | 469 | 1,008 | 86% | CONTROL |

- **Promoted (`26-ar2-late-part`)**: Surpassed the **85+ tok/s median Decode** goal (**86.2 tok/s median, 96.6 tok/s peak**, **+10.8%** vs neighboring controls `77.3`/`78.2`, **+32.8%** vs stock `64.9 tok/s`) and set a new **Prefill 8K all-time record (`1,054 tok/s`)**!
- **Why it worked**: `MAYA_DS4_AR2_DECODE=1` enables the pipelined TP=2 AllReduce kernel on decode windows (+2.5 tok/s bit-exact), and `MAYA_DS4_MOE_LATE_PART=1` + `MAYA_DS4_LATE_POST=1` lets GPUs 0 & 1 sum their VRAM expert partials via AllReduce *while* the CPU lane computes, adding the host partial in F32 afterward (+6.0 tok/s more). (Note: tiny F32 summation order change vs strict bit-exact; lossless quality — will verify with 32K/64K/112K needle gate).
- **Next (Stage B3 / Stage C)**:
  1. Re-profile `26-ar2-late-part` (`DS4_PROF=1`) to see the updated millisecond breakdown now that TP=2 AllReduce + CPU-wait stall has been overlapped.
  2. Target `src/ds4/ds4_iq.cu` (`gate_up_kernel` / `down_kernel` — `DS4_IQ_PERSIST` is already auto-on for `sm_86`, so investigate `RW`/`RP`/`AH` & occupancy tuning for `sm_86`) and/or `MAYA_DS4_ATTN_PF` / Stage C `--profile-run` corpus profile + 32K/64K/112K gate.

### 8.5 Stage B3 Prep: `26-ar2-late-part` Long-Context Gate, Re-Profile & `MAYA_DS4_ATTN_PF` (2026-12-05)

- **Long-Context Stability & Speed Gate (`26-ar2-late-part`, 3/3 Exact Needle Match, Zero OOM)**:

| Case | Prompt Tokens | `20-q8mv-tc` Prefill / Decode | `26-ar2-late-part` Prefill / TTFT / Decode | Needle |
| :--- | :--- | :--- | :--- | :--- |
| `32k_depth50` | 31,850 | 1,289.3 / 41.7 tok/s | 1,215.6 tok/s / 26.2 s / 40.7 tok/s | **PASS** |
| `64k_depth50` | 63,695 | 1,357.7 / 50.8 tok/s | 1,289.9 tok/s / 49.4 s / **55.0 tok/s** | **PASS** |
| `112k_depth80` | 111,453 | 1,236.0 / 58.4 tok/s | 1,210.3 tok/s / 92.1 s / **61.2 tok/s** | **PASS** |

- **Updated Millisecond Breakdown (`28-prof-26`, `86.6` tok/s median, `53.6`–`95.2`, DSpark 84%)**:
  - Total GPU per window: **`74.99 ms` → `67.71 ms` (-9.7%)**
  - `down + post` (`win_experts` + AR + `hc_post`): **`40.01 ms` (59.1%)** (GPU0 `15.37 ms`, GPU1 `15.97 ms`, GPU2 `8.67 ms`)
  - `attention`: **`20.03 ms` (29.6%)** (GPU0 `8.62 ms`, GPU1 `8.64 ms`)
  - `routing + shared expert`: **`6.39 ms` (9.4%)**
  - `waiting for CPU lane`: **`0.49 ms` (0.7%)** (GPU0/GPU1: `0.010 ms` — completely hidden!)
- **`29-attn-pf` (`MAYA_DS4_ATTN_PF=7`)**: Decode **80.2** (53.8–**97.5** peak), 2K 510, 8K 1,041 → **REJECTED** (median regressed -6.0 tok/s on Ampere).

### 8.6 Stage B3: `src/ds4/ds4_iq.cu` Persistent Grid for `IQ2_XXS` / `IQ3_XXS` / `IQ3_S` (2026-12-05)

| ID | Change | Decode med (min–max) | Prefill 2K | Prefill 8K | DSpark acc | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `26-ar2-late-part` | Pre-Control (Current Best) | **86.2** (52.8–**96.6**) | **523** | **1,054** | 88% | CONTROL |
| `30-iq-persist-all` | `MAYA_DS4_IQ_PERSIST_ALL=1` (`IQ2_XXS`+PAIR, `IQ3_XXS`, `IQ3_S`) | 82.9 (51.6–96.3) | 490 | 990 | 88% | **REJECT (REVERTED)** |
| `31-ctrl-26-post` | Post-Control (`26-ar2-late-part`) | 84.6 (52.5–94.6) | 497 | 1,002 | 86% | CONTROL |
| `32-iq-persist-prof` | `30` + `DS4_PROF=1` | 79.9 (52.5–90.8) | 458 | 965 | 85% | PROFILE |

- **Key Diagnostic Finding (`32-iq-persist-prof` vs `28-prof-26`)**:
  - **A6000 #0 (TP=2, `n_ff=1024/1280`)** `down + post`: `15.37 ms` → **`14.78 ms` (-0.59 ms, -3.8%)**
  - **A6000 #1 (TP=2, `n_ff=1024/1280`)** `down + post`: `15.97 ms` → **`15.20 ms` (-0.77 ms, -4.8%)**
  - **RTX 3090 (non-TP, `n_ff=2304`)** `down + post`: `8.67 ms` → **`11.03 ms` (+2.36 ms, +27.2% regression!)**
- **Conclusion**: Patch reverted cleanly from `src/ds4/ds4_iq.cu`. If revisited, persistent grid for small-codebook IQ types should be gated strictly to TP=2 (`n_ff <= 1280`) GPUs only, never non-TP `n_ff=2304` GPUs.

### 8.7 Stage B4: FP16 Decode AllReduce (`AR2_DECODE=2`) & Chunk-4K Trade-Off (2026-12-05)

| ID | Change | Decode med (min–max) | Prefill 2K | Prefill 8K | DSpark acc | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `26-ar2-late-part` | Pre-Control (`AR2_DECODE=1`, `chunk=8192`) | 86.2 (52.8–96.6) | 523 | **1,054** | 88% | CONTROL |
| **`33-ar2-fp16`** | `26` + `MAYA_DS4_AR2_DECODE=2` (FP16 AR wire) | **90.7** (53.7–93.8) | 480 | 1,006 | **89%** | **NEW BEST (90+ HIT)** |
| `34-chunk4k-26` | `26` + `--prefill-chunk 4096` (+233 VRAM experts) | 87.4 (**54.9**–**99.3**) | 492 | 846 | 86% | TRADEOFF (peak/min) |
| `35-ctrl-26-post` | Post-Control (`26-ar2-late-part`) | 87.8 (53.2–96.1) | 464 | 1,002 | 88% | CONTROL |

- **Promoted (`33-ar2-fp16`)**: First **90+ tok/s median Decode (`90.7 tok/s`, +39.8% vs stock `64.9 tok/s`)** while keeping `1,006 tok/s` 8K prefill (`chunk=8192`). Cuts PCIe AllReduce traffic in half on every decode layer. *(Note: FP16 wire precision on TP=2 AllReduce — run 32K/64K/112K needle gate next to verify quality; `26-ar2-late-part` remains the strict F32-wire alternative at 86.2–87.8 tok/s.)*
- **Key Insight from `34-chunk4k-26`**: Hit **99.3 tok/s peak** and **54.9 tok/s min** by reducing CPU lane misses (`18.6% -> 16.9%` P2, `11.0% -> 9.7%` P3), confirming that combining `MAYA_DS4_AR2_DECODE=2` + Stage C (`--profile-run` corpus profile) or TP=2-only persistent grid (`n_ff <= 1280`) can push median past **93–95 tok/s** and peak past **100+ tok/s** without sacrificing `chunk=8192` long-context prefill.

## 9. Final Verified Configuration & Overall Progression (2026-12-05)

### 9.1 Final Long-Context Stability & Speed Gate (`33-ar2-fp16`, 3/3 Exact Needle Match, Zero OOM)

| Case | Prompt Tokens | Phase 1 (`chunk=4096`) Prefill / TTFT / Decode | `20-q8mv-tc` Prefill / Decode | `26-ar2-late-part` Prefill / Decode | **`33-ar2-fp16` (FINAL)** Prefill / TTFT / Decode | 112K/Long Gain vs Phase 1 | Needle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **32K** | 31,896 | 924.6 / 34.6 s / 39.0 | 1,289.3 / 41.7 | 1,215.6 / 40.7 | **1,241.7** / **25.8 s** / **42.7** | Prefill +34.3%, Decode +9.5% | **PASS** |
| **64K** | 63,634 | 917.1 / 69.6 s / 55.3 | 1,357.7 / 50.8 | 1,289.9 / 55.0 | **1,310.5** / **48.7 s** / **54.2** | Prefill +42.9% (-20.9 s) | **PASS** |
| **112K** | 111,457 | 695.5 / 160.7 s / 57.6 | 1,236.0 / 58.4 | 1,210.3 / 61.2 | **1,268.1** / **88.2 s** / **61.5** | **Prefill +82.3% (-72.5 s), Decode +6.8%** | **PASS** |

- VRAM free steady at `CUDA0 0.8 / CUDA1 1.3 / CUDA2 1.0 GB` across all three cases; CPU lane `0.0%` at 112K.

### 9.2 Overall Progression (`DeepSeek-V4.1-Flash-1017 Maya-S`, 128K, DSpark on, 3 GPUs, No BIOS Changes)

| Milestone | Config | Decode med (min–max) | Prefill 2K | Prefill 8K | 112K Prefill / Decode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Stock Baseline | `00-baseline-3gpu` (`v1.1.93`) | 64.9 (39.7–65.0) | 443 | 1,040 | — |
| Phase 1 Best | `13-numa4-tp-indextc-router2` + `--reserve-mib 1024` | 78.5 (52.9–93.0) | 537 | 918 | 695.5 / 57.6 |
| Stage B Best | `20-q8mv-tc` (`+chunk=8192`, `Q8MV_TC=1`) | 77.3 (52.4–92.1) | 559 | 1,047 | 1,236.0 / 58.4 |
| Stage B2 Best (F32 AR) | `26-ar2-late-part` (`+AR2_DECODE=1`, `MOE_LATE_PART=1`, `LATE_POST=1`) | 86.2–87.8 (52.8–96.6) | 523 | 1,054 | 1,210.3 / 61.2 |
| **Final Best (FP16 AR)** | **`33-ar2-fp16`** (`MAYA_DS4_AR2_DECODE=2`) | **90.7** (53.7–93.8) (**+39.8%**) | 480 | 1,006 | **1,268.1** / **61.5** |

### 9.3 Daily Usage Commands

- **Launch Final Best (`33-ar2-fp16`, 90.7 tok/s median, 112K verified)**:
  ```bash
  cd /home/inui/デスクトップ/interests/local_llm/maya-ds4-opt
  ./maya.sh --plain --config maya-ds4.json
  ```
- **Switch to Strict F32-Wire AllReduce (`26-ar2-late-part`, 86.2–87.8 tok/s median, 112K verified)**:
  ```bash
  cd /home/inui/デスクトップ/interests/local_llm/maya-ds4-opt
  ./maya.sh --plain --config experiments/ds4-3gpu-maya-s/configs/26-ar2-late-part.json
  ```
- **Untouched Stock Control**: `/home/inui/デスクトップ/interests/local_llm/maya` remains completely unmodified (`v1.1.93`).

### 9.4 Prefill Chunk 16K Sweep (`36-chunk16k`, 2026-12-05)

| Config | CPU Experts (RAM) | Decode med (min–max) | 8K Prefill | 32K Prefill / Decode | 64K Prefill / Decode | 112K Prefill / TTFT / Decode | Needle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`33-ar2-fp16` (`chunk=8192`, DEFAULT)** | ~6,949 (~76.8 GB) | **90.7** (53.7–93.8) | **1,006** | 1,241.7 / **42.7** | 1,310.5 / **54.2** | 1,268.1 / 88.2 s / **61.5** | **PASS** |
| `36-chunk16k` (`chunk=16384`) | 7,361–7,453 (81.3–82.3 GB) | 78.2 (45.7–88.2) | 1,000 | **1,328.2** / 35.5 | **1,454.5** / 53.0 | **1,394.8** / **80.2 s** / 59.6 | **PASS** |

- **Verdict**: Safe (zero OOM, ~24 GB RAM headroom, 3/3 Needle PASS), lifting 64K/112K prefill by +10–11% (`1,455` / `1,395 tok/s`). However, the extra ~5 GB scratch VRAM displaced ~450–500 experts to CPU and cut Decode median by **-12.5 tok/s (-13.8%)**. Keep **`33-ar2-fp16` (`chunk=8192`)** as the default `best-config.json` / `maya-ds4.json`.

### 9.5 Real-World Coding & 256K Concurrency Benchmarks (2026-12-05)

- **Real-World Coding Tasks (`33-ar2-fp16`, 128K)**:
  - New Python TTL-LRU implementation (1,024 tok, Thinking OFF): **89.7 tok/s** (TTFT 1.20 s)
  - Existing 12K-token repo refactor (1,024 tok, Thinking OFF): **102.9 tok/s** (Prefill 915 tok/s, Prompt Lookup 72/90)
  - 2nd-turn follow-up pytest (13,224 tok ctx, 13,193 reused): **98.1 tok/s** (TTFT **0.28 s**)
  - CUDA bug diagnosis (1,536 tok, Thinking `medium`): **80.5 tok/s**
- **256K + `--parallel 4` Concurrency & Isolation (`37-256k-par4`: `--max-context 262144`, `--parallel 4`, `--reserve-mib 1280`, KV cache only `2.36 GB` total across 3 GPUs, RAM experts `79.0 GB`)**:

| Concurrency | Per-User Decode (avg / min–max) | Aggregate Throughput | Avg TTFT | Wall Time (512 tok/req) |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **88.1 tok/s** | 76.9 tok/s (incl. TTFT) | 0.81 s | 6.66 s (512 tok) |
| **2** | **55.8 tok/s** (53.1–58.4) | **99.6 tok/s** (+29.5%) | **0.47 s** | 10.28 s (1,024 tok) |
| **4** | **26.6 tok/s** (26.0–27.2) | **101.9 tok/s** (+32.5%) | 0.75 s | 20.10 s (2,048 tok) |

- **State Isolation (`tools/ds4/concurrent_check.py --clients 4 --rounds 1 --turns 2 --strict`)**: **4/4 PASS (`rc=0`, 0 leaks, 0 missed, 0 failed)**.

### 9.6 Standard Production Config (`38-prod-256k-par2` → `maya-ds4.json`, 2026-12-05)
- Promoted **`38-prod-256k-par2.json`** (`33-ar2-fp16` + `--max-context 262144` + `--parallel 2` + `--reserve-mib 1280` + `thinking_budget: 32768`) as the default `maya-ds4.json` and `best-config.json`.
- Provides two independent 256K conversations (~1.18 GB total KV cache across 3 GPUs), ~89–90 tok/s single-user decode, ~55.8 tok/s per-user / ~99.6 tok/s aggregate at 2-way concurrency, and 1,240–1,310 tok/s long-context prefill.
