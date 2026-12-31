# Kumiko Runtime (`krt`) 直交アーキテクチャ設計：全文 $O(T)$ KV・RT Core 枝刈り・他量子化転用・Noesis 統合

本書は、`Kumiko Runtime (krt)` における **長文 KV 戦略（Option 1 全文 $O(T)$ ＋ CUDA / RT Core 枝刈り）**、**Noesis v1 / Noesis-Halo v2（厳密 $O(1)$ 記憶）との設計上の違いと統合可能性**、および **他量子化方式・他モデルトポロジ（Looped Transformer / MoE）への横展開構造** を整理したアーキテクチャ仕様書です。

---

## 1. 全体像：4 層直交アーキテクチャ

`krt` の理論・実装群の約 7〜8 割は特定の量子化方式や記憶方式に縛られない汎用資産です。システムを以下の **4 つの直交レイヤー** に分離することで、重み量子化（PCLQ / 他方式）、モデル構造（Dense / Looped / MoE / Noesis）、長文記憶（全文 $O(T)$ / RT Core 疎参照 / 厳密 $O(1)$ ピラミッド）を独立に差し替え・合成できます。

```mermaid
flowchart TD
    subgraph L4["Layer 4: 長文記憶・KV 状態管理層 (Memory / State)"]
        M1["Mode A: Option 1 Full O(T) Paged KV\n(BF16 / FP8 / INT8 / Q4_0, PAGE_SIZE=16)"]
        M1P["超長文疎参照 (ctx >= 128K-1M+)\nCUDA 3D-AABB / OptiX RT-Core BVH"]
        M2["Mode B: Noesis-Halo v2 Strict Total-O(1)\n(Tier-R/M/L/D + ID Dict + Episode Gist + TBCR)"]
        M3["Mode C: Noesis v1 Zero-KV Strict O(1)\n(Attention-Free 4D Recurrent State)"]
        M1 --> M1P
    end

    subgraph L3["Layer 3: モデルトポロジ制御層 (Model Topology)"]
        T1["Dense Transformer\n(固定 8 射影 / 層)"]
        T2["Looped Transformer\n(重み共有 + 反復別 KV/Norm + L2 残留)"]
        T3["MoE\n(FP16 Router + Permute + Grouped Dispatch)"]
        T4["Hybrid SSM / MLA / Noesis Block\n(線形射影枠のみ共通利用)"]
    end

    subgraph L2["Layer 2: 量子化非依存 実行エンジン層 (krt Runtime Core)"]
        E1["HAL & Cache Control\n(L1 Bypass + L2::evict_first + Persisting L2)"]
        E2["4 Regimes: R1 Stream-K / R2 MMA-16 / R3 Fused-64 / R4 Prefill"]
        E3["Pure C++/CUDA Graph Engine + Zero-Borrow Q4_0 LM-Head"]
    end

    subgraph L1["Layer 1: 重みコーデック & 事後ポリッシュ層 (Codec & Polish)"]
        C1["PCLQ 固有コア (N=16,384)\nG4 x G4096 Polar / Kronecker 転置 / 7-op SWAR"]
        C2["汎用コーデック枠 (転用可能)\nQ4_0 / NVFP4 / EXL3 / GGUF-IQ / AWQ"]
        C3["共通: ビット凍結 E2E スケール・Norm 蒸留ポリッシュ"]
    end

    L4 <--> L3
    L3 --> L2
    L2 --> L1
```

---

## 2. 「全文 $O(T)$ KV」と Noesis / Noesis-Halo の本質的違い

### 2.1 `krt` v2 Option 1 は「全文」か？

結論：**メモリ保持は 100% 全文（$O(T)$）、Attention 計算は設定に応じて「完全厳密な全文」または「全文保持上の選択参照」** です。

- **保持（メモリ）**：[`csrc/krt_paged_kv_attn.cuh`](../csrc/krt_paged_kv_attn.cuh) の `KrtLayerKvDesc` はトークンを破棄・要約せず、全トークンを `PAGE_SIZE = 16` の Paged KV（`BF16` / `FP8 E4M3` / `INT8` / `Q4_0`）として 100% 保持します。
- **計算（通常時：`sparse_topk_pages == 0` または `total_lps <= topk_pages`）**：全ページを読む **完全厳密な全文 Attention**（密マスクなし、レジスタ内で厳密に Causal / Sliding Window 境界を適用）。
- **計算（超長文枝刈り ON 時：`sparse_topk_pages > 0`）**：[`csrc/krt_rt_kv_pruner.cuh`](../csrc/krt_rt_kv_pruner.cuh) の `k_krt_sparse_kv_prune_pages` が、全文 KV を残したまま各 Decode ステップで参照するページを **Sink ＋ 類似度上位 Top-$K$ ＋ 直近ウィンドウ** に絞ります。破棄していないため、後続トークンで別の過去文脈が必要になった場合は再参照できます。

### 2.2 `krt` Option 1 vs Noesis v1 vs Noesis-Halo v2 比較

| 比較軸 | `krt` v2 Option 1 (+ RT Core 枝刈り) | Noesis v1 | Noesis-Halo v2 |
| :--- | :--- | :--- | :--- |
| **対象レイヤー** | 推論ランタイム（KV 読込・計算の高速化） | モデルアーキテクチャ本体 | 既存 LLM 後付けの長文記憶アーキテクチャ |
| **KV / 記憶の保持量** | **全文 $O(T)$**（全生 KV を保持） | **Zero-KV・厳密 $O(1)$**（例：`kasumi-1-137M` で `711.0 KiB` 固定） | **厳密 Total-$O(1)$**（GPU VRAM・Host RAM ともに固定、`0 B` 永続増加、`0 B` ディスクスピル） |
| **Decode 計算量** | 厳密 $O(T)$、枝刈り ON 時は $O(\log T + K)$〜$O(T_{\text{meta}} + K)$ | **厳密 $O(1)$** | **厳密 $O(1)$**（固定 Working Desk + 固定予算の Turn ルーティング） |
| **長文処理の原理** | 生の KV ページを全保持し、Key Centroid + 3D AABB / RT-Core BVH で毎ステップ読むページだけを減らす | Attention・RoPE・Tokenizer を排し、4 軸の $O(1)$ 再帰状態（`GatedDiagSSM` / `C=4 Hourglass Coarse-MoE` / `Double-Householder SO(8)` / `Dual-Read DeltaRule + Tier-3 Latent MLI`）で状態更新 | `Tier-0` GPU Working Desk（`window=1024, sink=4, recall=512`）＋ `Tier-1` Host ピラミッド（`R` 1x / `M` 4x 位相整合粗視化 / `L` 16x / `D` 1x 逐語保護）＋ `Tier-2` 8-way 有界 ID 辞書 ＋ `Tier-2.5` Episode Gist Bank ＋ `Tier-3` Adaptive Per-Turn TBCR（常時 ON 棄権ゲート） |
| **精度・忘却特性** | 生 KV 非破壊。枝刈り OFF なら厳密解、ON 時は粗選別リコールに依存 | モデル学習済み表現に依存（`causal_leak == 0.0`） | RoPE 位相整合粗視化＋厳密 `+\log(m_r)` 多重度保存＋逐語保護 (`Tier-D`)＋棄権ゲートで幻覚抑止 |
| **参照実装** | [`csrc/krt_paged_kv_attn.cuh`](../csrc/krt_paged_kv_attn.cuh), [`csrc/krt_rt_kv_pruner.cuh`](../csrc/krt_rt_kv_pruner.cuh) | `Noesis/README.md`, `llama.cpp-noesis` (`llama-noesis-cli`) | `llama.cpp-noesis/include/llama-noesis-halo.h` (`SPEC-O1-TOTAL-V2`) |

> **核心**：両者は競合ではなく **直交** です。「全文 raw KV を持ち続ける従来 Transformer を速く読む」のが `krt` Option 1 + RT Core であり、「そもそも $O(T)$ の raw KV を持たず厳密 $O(1)$ で無限長を扱う」のが Noesis / Noesis-Halo です。

---

## 3. RT Core（BVH 空間索引）アーキテクチャと使い所（v3 統合方針）

> 詳細な v3 実装仕様・プラグイン ABI・CUDA 2 段 128D IVF との役割分担は [`docs/architecture_v3.md`](architecture_v3.md) を参照してください。

### 3.1 RT Core が CUDA / Tensor Core に勝てる「5 つの必要条件」

RT Core は SM 内部に内蔵され L2・VRAM 帯域を CUDA と共有するため、素朴な「毎層・毎トークン・単一 3D 射影での KV 枝刈り」は逆効果（帯域競合＋CUDA Graph 破壊＋3D 射影による情報欠損）になります。RT Core の実力を発揮させ、精度劣化も防ぐには以下の **5 条件すべて** が必要です：

1. **高 Read / Write 比**：セッション・ドキュメント・Turn・Macro-Block 単位で更新し、BVH 構築/Refit コストを償却する。
2. **`M=1` Decode の CUDA Graph の外で動かす**：`optixLaunch` は **Async Side Stream** に分離し、**Double-Buffered Device Candidate Table** をゼロ同期スワップする（Decode Graph 再キャプチャ 0 回）。
3. **バッチ並列（Multi-Ray）**：数百〜数万本の Ray を 1 発で束ねて起動コストを償却する。
4. **単一 3D 射影をやめる**：ネイティブ低次元／区間検索（誤差 0%）か、**多部分空間 `4×3D = 12D` ＋メタデータ範囲フィルタ** で粗選別し、**CUDA でフル次元厳密再評価** する（`Recall@64 >= 99.5%`）。
5. **重み帯域と衝突させない**：Turn 境界、Prefill 前処理、または 16〜32 トークン毎の非同期更新に限定する。

### 3.2 2 バックエンド共通プラグイン ABI（`KrtIndexEngine`）

```mermaid
flowchart LR
    subgraph Main["Main Compute Stream (100% CUDA Graph 維持)"]
        G1["M=1 Decode / R1-R4\n(OptiX 非依存・0 同期)"]
        G2["Exact CUDA Rerank / GQA Split-KV\n(d_cand_pages[active_buf] を読むだけ)"]
        G1 --> G2
    end

    subgraph Side["Async Spatial Index Side Stream (Turn境界 / Macro-Block更新)"]
        R1["Optional Plugin: krt_rt_index.dll\nOptiX 8/9 Multi-Subspace 3D / LSS BVH"]
        R2["Default Portable: CUDA 2-Stage 128D IVF\n+ 4x3D & Metadata Range Filter (全 GPU 対応)"]
    end

    BUF["Double-Buffered Device Table\nd_cand_buf[0/1] (Atomic Swap)"]

    R1 -- "has_rt_cores == 1 & Gate RT-0 PASS" --> BUF
    R2 -- "Default / A100-H100-B200 Fallback" --> BUF
    BUF -. "Zero-Sync Read" .-> G2
```

### 3.3 RT Core / 空間索引が効く 4 領域 vs 逆効果になる領域

| 分類 | 対象ワークロード | 判定 | 理由 / 正解の実行器 |
| :--- | :--- | :---: | :--- |
| **◎ 最本命** | **静的・大規模外部記憶 / Engram / RAG（Noesis-Halo Tier-4 サイドカー）** | **◎◎** | $10^5$–$10^7$ エントリでほぼ静的。意味類似＋時刻・状態フィルタ（`[t_min, t_max]`, `ACTIVE`）を 1 パス粗選別 → CUDA 厳密再評価（`Recall@64 >= 99.5%`）。 |
| **○ サービング** | **マルチテナント Prefix KV / Interval 索引** | **○** | 多数の並行エージェント間の Prefix/区間一致を 0-divergence・完全厳密（近似誤差 0%）で検索。 |
| **○ 超長文特化** | **超長文 Option 1 非同期 Macro-Block KV 粗選別 (`ctx >= 128K〜1M+`)** | **○** | 2 段 128D 階層クラスタ索引（CUDA）または非同期 Multi-Subspace BVH を 16〜32 tok 毎に 1 回だけ更新し、CUDA Graph を壊さず帯域削減。 |
| **○ モダリティ** | **3D 点群 / 空間マップ / VLA ロボティクス Token 選択** | **○** | 元データが 3 次元座標 `(x, y, z)` のため射影ロス 0%（厳密幾何判定）。 |
| **逆効果（禁止）** | **PCLQ 復号・GEMV・MMA（重み演算）** | **✕** | 規則的ストリーム＋積和演算 → **SWAR + SMEM + Tensor Core (`R1`〜`R4`)**。 |
| **逆効果（禁止）** | **短〜中コンテキスト (`ctx <= 64K`) の毎層 KV 剪定** | **✕** | ページ数が少なく CUDA 2 段 128D 索引の方が速く正確 → **CUDA バックエンド専用**。 |
| **逆効果（禁止）** | **通常 MoE Router (`E = 8〜256`)** | **✕** | 数 KB の行列で 1 warp で終了 → **CUDA / Tensor Core (`krt_moe.cuh`)**。 |
| **物理不可** | **データセンター GPU (A100 / H100 / B200)** | **✕** | RT Core 非搭載（`has_rt_cores == 0` で CUDA 2 段 128D IVF へ自動フォールバック）。 |

### 3.4 Kill-First 採用ゲート（`Gate RT-0/1/2`）

- **Gate RT-0**：CUDA 2 段 128D IVF ベースライン比 **`>= 2.0×` 高速** かつ **`Recall@64 >= 99.0%`** を満たす領域のみ OptiX プラグイン経路を有効化し、それ以外は CUDA バックエンドに固定。
- **Gate RT-1**：非同期サイドストリーム実行時の `M=1` Decode 速度劣化 **`<= 1.0%`**・CUDA Graph 再キャプチャ **`0 回`**。
- **Gate RT-2**：外部記憶・長文検索でフル厳密検索比 **`Recall@64 >= 99.5%`**。

---

## 4. 他量子化方式への転用性（汎用資産 vs PCLQ 固有資産）

`krt` v2 および PCLQ 周辺理論を分解すると、**ランタイム最適化・記憶管理・事後ポリッシュは量子化非依存**であり、PCLQ 固有なのは「Polar 格子の高次元復号コア」に限定されます。

| 理論・技術要素 | 他量子化への転用 | 適用範囲と設計ポイント |
| :--- | :---: | :--- |
| **RT Core / 3D AABB による KV 枝刈り・外部記憶検索** | **◎ そのまま可** | 重み量子化・KV 表現（`BF16/FP8/INT8/Q4`）と完全直交。GGUF / EXL3 / AWQ / vLLM 等すべてに適用可。 |
| **事後 E2E スケール・Norm 蒸留ポリッシュ** *(重みビット 100% 凍結・0.03% 更新)* | **◎ そのまま可** | 量子化済みコードブック・ビットストリームを不変（`+0.00000 bpw`）に保ち、ブロック/タイルスケールと RMSNorm のみ全語彙 KL 蒸留で補正。GGUF (`Q2_K`〜`Q4_K`) / AWQ / GPTQ / EXL3 / NVFP4 すべてに有効。 |
| **Persistent Stream-K（0% Wave Quant）＋単一カーネル決定的リダクション** | **◎ そのまま可** | 任意 SM 数で `M=1` 帯域を出し切る汎用スケジューラ（Lean 4 定理 6–7）。 |
| **L1 バイパス＋`L2::evict_first`＋Persisting L2 固定** | **◎ そのまま可** | 1 回読み切りの圧縮重みによる KV・活性化の L2 追い出しを防ぐ共通メモリ制御。 |
| **4 レジーム切替（R1〜R4、特に R2 投機 MMA / R3 SMEM 融合 MMA）** | **◎ そのまま可** | 復号コストを持つ全圧縮量子化（EXL3 / QTIP / GGUF-IQ / DF11 等）で DRAM 展開を回避。 |
| **Zero-Borrow `Q4_0` オフセット DP4A** (`(q+8)·x - 8·x`) | **◎ そのまま可** | `Q4_0` および対称 INT4 系全般で使える符号拡張不要の整数積和（Lean 4 定理 10）。 |
| **Barrett 除算・3-Tier VRAM 自動配置・単一呼び出し CUDA Graph エンジン** | **◎ そのまま可** | モデル・コーデック非依存のランタイム基盤（Lean 4 定理 8–9）。 |
| **2-pass Hadamard 回転 $Q_L$（入力側吸収）** | **○ 広く可** | 外れ値抑圧と等方ガウス化（QuIP# / QTIP / QuaRot / SpinQuant / EXL3 と共通基盤）。INT4 / FP4 / KV 量子化にも有効。 |
| **32-lane 並列リパック＋Multi-Symbol 2-Pair LUT** | **○ 条件付き可** | **可変長エントロピー符号**（Huffman / Prefix / rANS 等）を伴う方式（DF11 等）に有効。固定長パック（AWQ / GPTQ）には不要。 |
| **2 段 Polar 格子 $G_4 \otimes G_{4096}$・Kronecker 転置可換性・7-op Carry-Free SWAR** | **△ PCLQ 固有** | $N=16{,}384$ Polar 球面シェーピングの数学構造に依存（Lean 4 定理 1–5）。これが `2.0〜4.0 bpw` で EXL3 / GGUF を上回る精度の源泉。 |

---

## 5. 直交コンポジション（組み合わせ）とモデルトポロジ拡張

### 5.1 長文記憶 × 重み圧縮の 3 つの組み合わせパターン

| パターン | 重み・線形射影 | 記憶 / KV バックエンド | 適するユースケース |
| :--- | :--- | :--- | :--- |
| **パターン A（現行 `krt` v2 拡張）** | PCLQ（または他コーデック）× `krt` R1〜R4 | **Option 1 全文 $O(T)$ Paged KV**（`ctx >= 128K` で RT Core 枝刈り ON） | 既存 Transformer の厳密な全文保持、`32K〜1M` の損失最小推論 |
| **パターン B（`krt` × Noesis-Halo v2 / v3、オプション）** | PCLQ × `krt` R1〜R4 | **Noesis-Halo v2 / v3（Strict Total-$O(1)$）**：`PCLQ` 単体モデルは既定で全文 $O(T)$ 動作し、`PCLQ × Noesis-Halo` バンドル検出時または `--memory-mode noesis_halo_v2\|noesis_halo_v3` 指定時に有効化。`Tier-0` GPU Working Desk（Global `kv_mode=1` ＋ Hybrid SWA 円環 `kv_mode=2`）＋ Native C++17 ピラミッド（v3 2 次対蹠求積・Tier-XL 64×・ACT-R 優先度減衰）＋ 任意 v3 `EpistemicCrystalLattice` / GPU Tier-4 `FilteredAnnIndex` | 16 GB 単一 GPU での無限長セッション（`500M+` トークンでも VRAM / Host RAM 固定、`0 B` 成長） |
| **パターン C（`krt` × Noesis v1）** | PCLQ × `krt` R1〜R4（重い線形射影・Coarse-MoE 射影に適用、小ゲートは FP16/BF16） | **Noesis v1 Zero-KV 状態**（Attention 枠を 4 軸 $O(1)$ 再帰カーネルへ置換） | Attention-Free・Zero-KV 超低メモリ推論 |

### 5.2 Looped Transformer / MoE 対応の最小拡張設計

現行の `KrtLayerDesc`（[`csrc/krt_layer_engine.cuh`](../csrc/krt_layer_engine.cuh#L47-L59)）は固定 8 射影の Dense Decoder 前提ですが、計算カーネル（R1〜R4）はそのまま流用し、制御層と量子化キャリブレーションを以下のように拡張します。

1. **Looped Transformer（最小改修・高親和性）**
   - **ランタイム**：複数ループ反復 $r = 1 \dots R$ で同一の `KrtProjDesc` ポインタ（共有圧縮重み）を指し、ループ反復ごとに独立した `KrtLayerKvDesc`（KV スロット）とループ別 RMSNorm / ゲート重みを渡す。
   - **キャッシュ最適化**：通常層は `L2::evict_first` で流すが、ループ共有ブロックに限り **Persisting L2 残留**を有効化することで、反復間の重み再読込帯域を劇的に削減可能。
   - **量子化・ポリッシュ**：誤差の反復増幅を防ぐため、① 全ループ反復分の Hessian を合算（$H = \sum_{r=1}^R X_r^\top X_r$）して量子化、② ループ固有 Norm・ゲートは FP16/BF16 非共有、③ ループ展開状態で E2E 事後ポリッシュを実行。

2. **MoE（VRAM 圧縮と R1/R2/R3 の恩恵が最大）**
   - **ランタイム**：FFN 枠に `Top-k Router (FP16/BF16)` → `Token Permute / Unpermute` → 動的 Expert Dispatch を追加。
     - Decode (`M=1`)：既存の `KrtMultiProjDesc`（`krt_proj_run_multi_m1`）の射影上限（現行 4）を Top-$k$ 用に拡張し、活性 Expert のみを 1 本の Persistent Stream-K カーネルで融合実行。
     - Prefill (`M > 1`)：Expert ごとにまばらなトークン数 $m_e$（例：`4〜48`）に対し、DRAM 展開を避ける Grouped `R2` (`k_krt_mma_m16`) / Grouped `R3` (`k_krt_fused_mma_m64`) を適用。
   - **量子化上の制約**：
     - Router 線形層は絶対非量子化（FP16/BF16 固定）。Shared Expert は通常 Dense と同じく PCLQ 適用可。
     - PCLQ タイルは $N = 16{,}384$（`blk_k ∈ {64, 128} × blk_n ∈ {256, 128}`）のため、細粒度 MoE で `d_ff < 128` の場合はパディングロス回避のためのタイル調整または複数 Expert パッキングが必要。
     - コールド Expert の Hessian ランク落ち対策として、十分なキャリブレーションデータと強めの damping を適用。

### 5.3 v2 → v3 ロードマップ上の位置づけ

- **v2（現行・完成優先）**：単一 GPU 上の Dense Transformer 向け Speed-of-Light 最適化（Decode 層内カーネル融合＋PDL、Prefill Tensor Core Flash Attention、`R4` 最適化、Muse-Glimmer 4.0 bpw 実測確定）を完了・安定化。
- **v3（統合拡張フェーズ）**：
  1. **トポロジ統合**：Looped Transformer（共有重み L2 残留＋反復別 KV/Norm）および MoE（動的 MultiProj R1 ＋ Grouped R2/R3）のネイティブ統合。
  2. **記憶バックエンド選択可能化**：Option 1 全文 $O(T)$（＋超長文 OptiX RT Core BVH）と Noesis-Halo v2 厳密 $O(1)$ 記憶を共通エンジン上で切替可能化。
  3. **Multi-GPU 対応**：精度劣化を抑えた Tensor / Pipeline 並列へ拡張。
