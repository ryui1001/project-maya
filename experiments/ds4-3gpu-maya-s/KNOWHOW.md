# ローカル MoE LLM（マルチ GPU + RAM オフロード）最適化ノウハウ集

`DeepSeek-V4.1-Flash-1017 (Maya-S)` on `struct-neumann`（EPYC 7402P 4-NUMA / 123 GB RAM / RTX A6000×2 + RTX 3090）での全 36 実験から得た、今後の別モデル・別エンジンでもそのまま使える再現ノウハウ。

---

## 1. 環境分離と安全運用の鉄則

- **動く本番環境は絶対に触らない**: `maya/`（Stock）を完全無傷のまま残し、`maya-ds4-opt/`（Fork + 専用ブランチ）でのみ実験する。
- **CUDA ビルドは並列数を必ず制限する**: 48 スレッド無制限の自動ビルド（`maya.sh` のデフォルト）は `cicc`/`ptxas` の並列メモリ消費で 123 GB RAM でも OOM Kill される。ソース変更・リバート後は必ず事前に `ninja -j 4`（ピーク RAM 約 15–20 GB）でビルドしてから実行する。
- **ヘッドレス実行時は `DISPLAY` / `WAYLAND_DISPLAY` を外す**: サーバー起動時の自動ブラウザ立ち上げ（Chrome の GPU プロセス残留）を防ぎ、ベンチマークの quiet-machine チェック失敗を完全に防止する。
- **OOM・競合チェック**: ベンチマーク開始前に `free -h` と `nvidia-smi --query-compute-apps` を確認し、実行中プロセスを強制終了しない（必ず `SIGINT` でグレースフル停止）。

---

## 2. 計測の再現性と実験規律

- **1 変更 1 実験 ＋ 前後コントロール（`control -> candidate -> control`）**: 投機デコード（DSpark）採択率やページキャッシュの揺れで ±2〜3 tok/s は簡単にぶれる。前後両方のコントロールを上回った変更だけを採用する。
- **プロファイル自動書き換えの罠を塞ぐ**: Project Maya は `--profile-readonly` なしだと実行のたびに `expert-profile.bin` を更新し、VRAM 配置がドリフトして速度が激減（64.9 → 45 tok/s）することがある。A/B 計測時は必ず固定プロファイル＋`--profile-readonly` を使う。
- **失敗実験も必ず台帳（`PLAN.md` / `ledger.jsonl`）と Git に残す**: 「なぜ負けたか」まで記録することで、同じ仮説の二度手間を防ぐ。
- **長文安定性ゲート（32K / 64K / 112K + Needle 一致）を必ず通す**: 短い `--bench` で通っても 82K+ でスクラッチ VRAM OOM が起きるケースがある（今回 `--reserve-mib 1024` で解決）。また FP16 AllReduce や加算順変更を含む設定は Needle 一致で品質劣化がないことを実証する。

---

## 3. マルチ GPU + CPU レーン（MoE）高速化の勘所

1. **まずプロファイラ（`DS4_PROF=1` / `DS4_PREFILL_STATS=1`）でミリ秒内訳を取る**
   - 勘でコードを書き換えず、どこが支配的か（Attention / MoE / CPU 待機 / AllReduce / Prefill DMA）を数値で見てから手を打つ。
2. **CPU レーンは NUMA トポロジを全部解放する**
   - 4-NUMA の EPYC でデフォルト 2 分割のままだったところを `DS4_COPY_NUMA=4` で 4 分割・24 スレッド化しただけで Decode が +16%（最小値 +36%）伸びた。
3. **非対称 VRAM 構成では TP=2 不均等分割＋通信隠蔽が効く**
   - `MAYA_DS4_TP_GGUF_UNEVEN=1`（A6000×2 を TP=2 化）＋ `MAYA_DS4_AR2_DECODE=2`（FP16 転送で PCIe 通信量半減）＋ `MAYA_DS4_MOE_LATE_PART=1` / `MAYA_DS4_LATE_POST=1`（TP AllReduce と CPU レーン待機を重ねる）で、GPU 0/1 の CPU 待ち時間を `1.15 ms → 0.010 ms` まで消滅させた。
4. **Prefill チャンク幅（`--prefill-chunk`）は「長文速度 vs VRAM エキスパート枠」のトレードオフ**
   - RAM 常駐エキスパートは 1 チャンクごとに PCIe 経由で 1 周 DMA される。
   - `4096 → 8192`: 112K Prefill が **695 → 1,268 tok/s（+82%）** へ激増し、Decode 影響も軽微（スイートスポット）。
   - `8192 → 16384`: 112K Prefill はさらに +10%（1,395 tok/s）伸びるが、約 450–500 個のエキスパートが CPU 側へ押し出され Decode が -12.5 tok/s 落ちる。
5. **不均一 GPU（A6000 + 3090）ではカーネル最適化の効き方が GPU ごとに逆転する**
   - `ds4_iq.cu` の永続グリッド化は A6000（TP=2, `n_ff <= 1280`）で `-1.36 ms` 改善した一方、3090（非 TP, `n_ff=2304`）で `+2.36 ms` 悪化した。混在 GPU 環境では GPU ごとのプロファイル確認が必須。
6. **BIOS ReBAR / Above 4G Decoding のリアルな位置づけ**
   - Maya の Prefill はピン留め RAM からの非同期 DMA のため ReBAR ではほぼ伸びず、TP=2 AllReduce も FP16 + 隠蔽で十分に軽いため、Maya 単体への効果は数% 止まり。むしろ将来の vLLM / PyTorch (NCCL) 向けの下準備と割り切るのが正しい。

---

## 4. 実運用（コーディング用途）のコツ

- **コード編集・リファクタは `--bench` より速い**: DSpark に加えて Prompt Lookup が効くため、12K トークン読込＋リファクタで **102.9 tok/s**、2 ターン目の KV キャッシュ再利用で **TTFT 0.28 秒・98.1 tok/s** が出る。
- **Thinking（`reasoning_effort`）ON 時の `max_tokens`**: 思考トークンも `max_tokens` に合算されるため、クライアント側は **8,192〜16,384 以上（または未指定）** に設定する。普段の実装は `low`〜`medium`、難バグ調査だけ `high` が快適。
