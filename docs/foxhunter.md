# FoxFurEssence H3 Seed Hunter v3

This is an isolated, first-priority RunPod image for the user-supplied workflow.
It does **not** overwrite the existing stable 04/09 workflows or their Docker
tags. Choose the workflows at Pod start:

| H3_FOXHUNTER_MODE | Workflows | Model downloads (excluding optional LickingLips and mosaic weights) |
|---|---|---:|
| `all` (default) | 00, 01, 02, 04 and 05 | 62.87 GB |
| `base` | 00, 01, 04 and 05 | 34.33 GB |
| `swap` | 02 and 05, no Eros / Mystic / RIFE download | 44.84 GB |
| `anime` | 03A and 05 by default (no private LoRA, Eros or RIFE) | 42.86 GB |
| `mosaic` | 05 only, no H3 model download | 0 GB |

Shared Qwen and audio VAE weights are only fetched once in `all`. Choose the mode
before creating a fresh ephemeral Pod. The startup script does not delete saved user workflows.

## 自動モザイク（00・01・04・05）

**既存のMP4だけを加工するなら `H3_FOXHUNTER_MODE=mosaic` で起動し、05を開く。**
生成・延長もする場合は `all`（既定）または `base` のままでよい。05は全プロファイルで使える。
新版のPodでワークフロー一覧から開き直す。保存済みの旧グラフやAPI JSONには設定が追加されない。
05単独でもコンテナ起動時のライセンス・地域の確認は共通（[First run](#first-run)参照）。
02・03の保存経路にはモザイク設定がないので、出力したMP4を05で加工する。

### 初回準備とモード選択

RunPodの環境変数にSecretを割り当てる。トークン本体をワークフローやプロンプトに書かない。

```text
CIVITAI_API_TOKEN={{ RUNPOD_SECRET_CIVITAI_TOKEN }}
HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}
H3_FOXHUNTER_MOSAIC_PRELOAD=OFF
```

- 全モード共通の検出モデルはCivitaiから取得（Anime NSFW Detection v5.0、ZIP約18.85 MB）。
  初回取得に `CIVITAI_API_TOKEN` が必要。モザイクを使わず、事前取得もしない場合は不要。
- Precision / Ultraはさらに [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) の
  アクセス承認と、そのアカウントの読み取り権限がある `HF_TOKEN` が必要。重みは共通で約3.50 GB。
  05単独のFastではSAM用の権限は不要。00・01・04の本体やLoRAに必要な権限は別途用意する。
- 既定では使うモードの初回実行時にだけ不足分を取得し、`models/auto_mosaic/` で再利用する。
  起動時に用意するなら `H3_FOXHUNTER_MOSAIC_PRELOAD` を `Fast`、`Precision`、`Ultra` のいずれかに変更。
  **事前取得は有効化ではない**。実際の処理は各画面の「自動モザイク」→ `mode` で選ぶ。

| mode | 処理 | 実行環境 |
|---|---|---|
| OFF | 00・01・04の初期値。加工しない。05では保存せず停止 | 追加モデル不要 |
| Fast | 05の初期値。全フレームをYOLOで検出（入力サイズ640） | GPUまたはCPU |
| Precision | YOLO 960＋短い検出抜けでSAM 3.1を使用 | BF16対応CUDA GPU |
| Ultra | YOLO 1280＋検出抜けを局所拡大で再検査、残る短い抜けをSAM 3.1で前後両方向から照合 | BF16対応CUDA GPU |

640などは検出用のサイズで、完成動画の解像度ではない。対象は性器の3クラス（外陰部・陰茎・睾丸）。
顔や文字、全身を隠す機能ではない。アニメ向けの検出器で、遮蔽・小さい対象・速い動きでは見落とし得る。
**クリップ全体で検出ゼロなら、そのクリップの保存を停止する。** 1件以上検出されても全フレームの
処理範囲が正しいとは限らない。検出結果と保存した全編を公開前に目視確認する。

**検出結果の読み方**：「検出」は最初のYOLO検出があったフレーム数。「局所再検出」「SAM採用」
「輪郭補間」は抜けを補った件数。補う箇所がなければPrecision / Ultraでも「SAM採用 0件」で正常。
「対象なし」は補完後もモザイクをかけていないフレーム数で、先頭12件の番号は1始まり。
実際に対象がないのか、見落としかを該当箇所で確認する。

### まず既定値で試し、必要な項目だけ調整

- `coverage_preset=JUST` は検出輪郭に少し余白を足す。周辺まで広げるなら `WIDE` → `SAFE`。
  どちらも未検出の対象を新たに検出する設定ではない。
- `confidence=0.30` は検出の最低信頼度。見落としが多ければ少し下げ、誤検出が多ければ上げる。
  `iou_threshold=0.50` は重なる候補をまとめる判定で、モザイクの広さとは別。
- `block_size=20` は画面上のブロック幅（px）。大きいほど粗い。0は短辺÷50、最小10pxの自動設定。
- `max_gap_frames=3` は同じ対象の検出で前後を挟める短い抜けの補完上限。0で補完しない。
  長い未検出や片側しか検出できない区間は埋まらない。ループ素材では末尾と先頭も隣として扱う。
- `device=auto` が標準。Fastだけ `cpu` も選べる。Precision / Ultraは `auto` で対応GPUを使用する。

### 05：既存のMP4を別名保存

1. `05_FoxHunter_AutoMosaic.json` を開き、① **Load Video** にMP4を直接アップロード。
   ②の初期値 `Fast / JUST` で短い動画を試す。③の `loop` はループ素材だけON。周数は増えない。
2. 実行後、③の処理済み動画と検出結果を確認する。保存先は `output/FoxHunter/AutoMosaic_*.mp4`。
   元ファイルは上書きしない。②の設定を変えてやり直すときも、①には加工前の素材を使う。

固定fps（最大240fps）・縦横偶数・4K相当以下のSDR動画に対応。90°単位の回転を反映し、
全フレームをH.264で再圧縮する。元のfpsとフレーム数を維持し、音声は再圧縮せずコピー。
無音素材に音声は追加しない。可変fpsや音ずれ、フレーム数の不一致を検出した場合は保存しない。
トリミングノードは挟まず、必要な区間を固定fpsのMP4にしてから読み込む。

**空き容量の目安**：モザイク処理中はRGB映像を一時ディスクに展開する。最低でも
`幅 × 高さ × 3 × フレーム数` バイト（1920×1080・30fps・60秒で約11.2 GB）。
これにモデル・入力・出力・一時ファイルの分も必要。01では連結後の全編、04では仕上げ後の1周分で見積もる。

### 00・01・04：保存時に自動で加工

入力画像・入力動画のプレビューや生成途中のライブ表示にはモザイクはかからない。
プロンプトやファイル名を共有したくない場合は、VHSの Save Metadata と Metadata Image もOFFにする。

- **00（#642）**：有効なPreview #1〜#3、Single Pass / Final、静止画の各保存経路に共通。
  生成・拡大用の入力やHandoffの潜在データは加工しない。通常の動画出力先を使う。
  Seamless Loop（#630）がONなら周回の境界も追跡する。完成版の検出結果は #649。
  後で01で延長する予定なら、最初から未加工の原版を手元に確保し、必要に応じて05で共有用コピーを作る。
- **01（#68）**：継ぎ目を補正して連結した後、元動画部分も含めた全編を処理する。
  共有用は `output/FoxHunter/Extend_Mosaic_*.mp4`。ガイド最終画の表示を止め、
  `check_join` のプレビューは加工後の映像から作る。**加工前の原版も保存される**（下記）。
- **04（#50）**：A / B / C 共通。拡大・RIFEが有効ならその後の1周を処理し、
  末尾と先頭もつないで追跡する。検査・2周プレビュー・完成版はその加工済み映像を使用。
  ⑨の `plays` を増やしても周ごとの再検出は不要。検出結果（#53）とループの品質検査（#49）は別。

**01をもう一度延長する場合**：①の有効な入力をそのまま残してノード一覧を更新し、
② `private_source` で前回のレポートに表示された `Continue_*.mp4` を選ぶ。
①よりこちらが優先される。別の素材を使うときは `Load Video` に戻す。
前回がモザイクOFFなら従来どおり前回の完成版を①に入れる。加工済みの動画から元の画素は復元できない。

原版は `output` の隣の `.foxhunter-private/`（標準は `/opt/ComfyUI/.foxhunter-private/`）。
通常の出力一覧には載らないが、暗号化や自動削除はしない。Podを破棄する前に、必要な原版だけを
非公開で退避する。入力素材や `output/FoxHunter/Handoff/` も加工前の情報を含むため、
共有するときはフォルダごと渡さず、確認済みの完成MP4だけを選ぶ。

### 00・04を一括処理する場合

一括登録を開く前に、00の #642 または04の #50 で `mode` と範囲を指定する。
「画像を一括登録」の **全件の自動モザイク** を確認してから送信する。設定は全行共通。
00はサンプル2の完成版だけが対象で、LOOPを選んだ場合だけ周回の境界も追跡する。
04は各方式の完成版を処理し、2周プレビューMP4は保存しない。検出結果は進捗欄でも確認できる。
エラーで停止した場合は保存済みの行を確認し、未完了分を再登録する。

無効にする場合はノードをバイパスせず `mode=OFF` を選択。API JSONを使う場合は更新版で
設定後に **Export (API)** をやり直す。旧テンプレートは新しいPodでも自動で加工されない。

## 04 ループ比較（FoxHunter 専用）

`04_FoxHunter_Perfect_Loop.json` は起動時に生成。画像1枚と英語の本文だけで使える。
00の Seamless Loop とは別のワークフロー。追加のモデル・環境変数は不要。

1. ②に画像を入れ、④の本文を変更。最初は同じ動きを繰り返す内容で、
   カメラは固定、音は持続する環境音と動作音にする。人物は `<Picture 1>` と記述。
2. まず①の `C - Circular Time`（初期値）で実行。①だけBまたはAに変更して比較できる。
   ③のSeedは fixed。初期値は0.50MP、6.375秒。⑤のLoRAは00と同じ選択パネル。
   Mystic V5は強度0.5でON。追加分は取得済みのものだけOFFで並ぶ。
   元絵と違う顔になる場合、まず⑤のMysticをOFFにし、同じSeedで比べる。
   ⑥のRefModは同じ画像から自動作成（ON・強度1.0）。OFF/0でも通常の画像参照は残る。
   元画像を生成MPに縮小しない `ref_image_size=max` が初期値。大きい画像で重ければ `match`。
   同じSeedでも生成の仕組みが異なるため同じ動きにはならない。
3. 右端が完成版（`FoxHunter/04_A_Bridge`、`04_B_Circular` または `04_C_Circular_Time`）。
   音声付きは `-audio.mp4`。VHSの「Keep Intermediate」がONだと音なしの中間MP4も残る。
   左隣の一時MP4は常に2周・長辺512px以下。中央で継ぎ目を確認し、画質は右端で見る。
4. 左端の⑦で仕上げを選択。⑧の `upscale` は初期ON（LBH 3Dで縦横2倍）。
   OFFなら全モードで拡大・再描画を省略。RIFEは任意（初期OFF）、最終→先頭も補間して24→48fps。
   同じPodで③をfixedにし、他の設定は変えずに⑦だけ変更すれば、キャッシュが残る限り生成済みの1周を使える。
5. ⑨ `plays` は保存する総周数（1・3・5・10、初期1）。6.375秒×10周なら63.75秒。
   生成・仕上げは1周だけ。FFmpegで映像を繰り返し、音声はPCMの段階でつないで1回だけAAC化する。
   長い新規動作にはならない。周数を増やすと書き出し時間と出力容量が増える。③をfixedにして
   ⑨だけを変えれば、ComfyUIにキャッシュが残っている限り再生成は不要。
6. 「画像を一括登録」→同名の画像とtxt→単独または比較（A→B、B→C、A→B→C）。
   各行の1方式を保存してから次へ。比較なら1組2〜3本分の計算。⑨の周数で完成版のみ保存。

**検査結果の読み方**：右端の「検査結果」とPodログ、一括時は進捗欄にも表示。検査対象は
拡大・再描画・RIFE後、圧縮前の1周。末尾→先頭に加え、Aでは抽出区間→ブリッジも検査。
CPUで縮小した映像の画素差・明暗・局所差（0〜255）、動きの速さと向き、左右チャンネルの
波形段差と音量差を周囲と比較。「要確認」でも保存し、自動で再生成しない。
「目立つ異常なし」は完全なループや顔の一致を保証しない。プレーヤーの再読み込みや
AACの端の挙動は検査対象外。3周保存して途中の2か所とファイル末尾で比較すると切り分けやすい。

| ⑦ preset | 映像の再描画 | 8.5秒での再描画対象 |
|---|---|---|
| Fast / 高速 | なし。拡大のみ | 0 |
| Standard / 標準（初期値） | 2 steps、対応GPUでSparse | 3区間 × 90枚 × 2 |
| Quality / 最高画質 | 従来の4 steps、通常Attention | 4区間 × 107枚 × 4 |
| Quality Accelerated | 全域を参照するCK INT8。重要3層は通常精度 | 4区間 × 107枚 × 4 |
| Quality Hybrid | 2・3ステップ目のみSol-Attn（tau 1.0）。重要3層は通常精度 | 4区間 × 107枚 × 4 |

新しい2モードはPod起動時に作成する04（revision 5以降）の⑦で選ぶ。古い保存済み04には
高速化用の配線がないため、再度ワークフロー一覧から開く。比較は③ fixed・⑧ upscale ONで、
⑦だけを Quality → Quality Accelerated → Quality Hybrid と切り替える。
初回生成、再描画の範囲、重複幅、解像度は同じ。Attentionの数値は変わるため画素一致は保証しない。
目や髪の細部、動く輪郭のちらつき、周回時の色差は右端の完成版で比較する。

両モードは50層のうち45・48・49番（0始まり）をPyTorchの通常精度に保つ。
Hybridは実際の開始σの75%と50%だけが対象。⑦のsparseスイッチには依存しない。
推奨は `foxhunter-fast-cu130`。非対応GPUやCUDAバックエンド無効時（固定版のcu128等）は
`bypass` と理由を記録し、通常のQualityのAttentionを使用。VAEの重複削減と不要な
CPU転送の省略はこの場合も独立して動く。標準H3の因果VAEで17枚単位の尺のときだけ
重複を削減し、適用時は `VAE encode: ... shared=True` と表示する。
通常のEulerで全層が対応した場合、1区間の `attention calls` は
Acceleratedが `CK_INT8=188 Sol=0 PyTorch=12`、Hybridが `CK_INT8=0 Sol=94 PyTorch=106`。
短い系列・非対応の型や形状ではPyTorchの回数が増えることがある。

元絵の参照と音声は5モード共通。再描画の開始σは0.25。顔が変わる場合は⑦の `denoise` を0.20に下げる。
前後を反対側から補い、同一フレーム同士だけを重ねてつなぐ。高速・標準は区間を均等化し、
標準では映像VAE用の前後各17フレームを再描画から除外。対応する音声区間は固定し、出力は元の1周を使用。
処理量の差は実時間の比ではない。`[foxhunter 04] refined window` と `finish before RIFE` で比較する。

⑦の `sparse` は標準の再描画用。ComfyUIのBlockSparseAttentionを追加学習不要のSol-Attnで使用し、
元絵・テキスト・音声への参照を保護。非対応時は `Sparse bypass` と表示し通常処理を使用。
生成用Sparseは別設定（初期OFF）。変更すると元のループも再生成されるので、仕上げ比較中は変更しない。

### 00・01・04の本生成でSol-Attn2を試す

新しいPodのワークフロー一覧から開く。保存済みの旧版には自動追加されない。
各ワークフローの **生成用Sparse** で `method = Sol-Attn2`、`beta = 1.35` から試す（初期値はOFF）。

- **00 #641**：緑の「Start New Gen!」ボタンの上。Preview #1〜#3に適用。
  一括生成は全件のPreview #2に同じ設定を使用し、ダイアログで選択を確認できる。
  Comfy-KitchenはONのままでよい。旧「Use Sparse Attention for 1st Stage」は新設定がOFFのときだけ有効。
  通常処理との比較時は両方OFFにする。HQ・Legacyの仕上げは独立。
- **01 #67**：05列のShift直下。新しく延長する区間だけに適用。仕上げ・継ぎ目補正には適用しない。
- **04 #40**：「02 / 演出と共通モデル」。A/B/C・一括生成に共通。⑦の設定は独立。

どれもアップスケールをOFFにして使用できる。
同じseed・元絵・尺・MPで `OFF`、従来の `Sol-Attn` と比較する。近似計算なので出力は変わり得る。

- 対象はRTX 5090 / RTX PRO 6000 BlackwellなどSM120。cu128・cu130ともにPyTorch 2.10、
  [NVlabsの固定版](https://github.com/NVlabs/Sana/tree/03bd0029455e1295cd9055352c7ea67bc2adfb9d/techniques/sparse_backends/sol_attn2/sm120)
  をビルド時にコンパイル済み。環境変数やPod側での追加インストールは不要。
- 先頭20%のスケジュールと層0・1・45・48・49は通常処理。BF16・12,288トークン以上の対象層だけで使用。
  テキスト・画像・音声の先頭区間はK/V選択に含め、その区間の出力行をBF16の全参照で再計算する。
- ログの `Sol-Attn2 ready` は準備完了のみ。実行時は `Sol-Attn2 active`、終了時は `Sol-Attn2 calls=...` で確認。
  対象外GPUでは従来のSol-Attnを試し、使えなければ通常処理。既存パッチとの競合時は上書きしない。
  OOMや実行中のカーネルエラーは隠さない。高速化・VRAM節約は保証されない。
環境変数は変更不要。80GB機で起動オプションを比較するならPod単位で
`COMFYUI_ARGS="--vram-headroom 2 --disable-fast-disk"`。Dynamic VRAM有効時には固定版の
ComfyUIでは `--lowvram` は無効なので、外すことによる高速化は想定しない。

**A** はI2VAの90枚から最初の8枚を除き、両端でも動いている区間を音ごと選択。
その末尾と冒頭の各39枚・各65音声トークンを固定し、間だけ生成する。
**B** は先頭の画像固定なし。画像を外見の参照に使い、生成とデコードで前後を循環。
`views=2` は音のために半周ずらした推論も使う。2種類の生成を同時実行する設定ではない。
**C** は先頭を固定せず、映像・音声の時間位置を同じ周期で一周させる方式。
元絵とRefModを参照しながら生成し、前後を循環させて1周分をデコードする。Aのマスクや
Bのパディングは併用しない。Bと同名のデコーダーがあるためCの実装は内部モジュールとして分離。
新しいPodで、以前に保存したグラフではなく一覧の最新04を開くこと。

| 完成尺 (24 fps) | A: ブリッジ長 / 抽出枚数 | B/C: 入力長 | 完成枚数 |
|---|---|---|---:|
| 4.25秒 | 141 / 39 | 107 | 102 |
| 5秒 (A専用) | 158 / 40 | – | 120 |
| 6.375秒 | 192 / 39 | 158 | 153 |
| 8.5秒 | 243 / 39 | 209 | 204 |
| 10.625秒 | 294 / 39 | 260 | 255 |
| 12.75秒 | 345 / 39 | 311 | 306 |
| 13.5秒 (A専用) | 362 / 40 | – | 324 |
| 14.875秒 (B/C専用・実験) | – | 362 | 357 |

これは04のプリセット上限。Aは両端の重複を除き、Bは最後の5フレームを除く。Cはサンプリング前に
余分な映像・音声トークンを取り除き、1周に必要な長さだけを生成する。
Bの最長設定は循環計算時にさらに前後各17フレーム相当を使う。長尺はVRAM・ホストRAM負荷も増える。
まず0.35MP、RIFE OFF、拡大OFFで確認し、次に高速から試す。A→B比較は共通尺のみ。

静止画に戻す指定は不要。元画像と同じ最初のコマは残らず、顔や動き、音の連続性は
素材やSeedに依存する。参考：[AV Bridgeの公開例](https://github.com/BuffMcBigHuge/Comfiest/blob/main/workflows/minimaxh3/api/perfect-loop-minimax-h3.api.json)、
[Circular Padding](https://github.com/pxl-pshr/ComfyUI-MiniMaxH3-Loop/tree/e18b1de3d41f5dd8f4ad5fcdc50a72264d2746e6)、
[Circular Time](https://github.com/darkshark9/ComfyUI-H3-Circular-Loop/tree/2dafeae1ad0761247ba8ff5c422f32c6ece7eebe)。

## 00・01・04 共通の本体切り替え

RunPod の環境変数 `H3_FOXHUNTER_MODEL` に下記のどれか1つを指定する。未指定は従来どおり。

| 値 | 本体 | 1段目 Euler / simple | 映像 / 音声 Shift |
|---|---|---:|---:|
| `eros-beta5`（既定） | Eros Max beta5 W4A8 | 8 steps | 12 / 7 |
| `singularity-v3-turbo` | Singularity V3 × 10Eros Max RAW INT8、TurboFusion内蔵 | 8 steps | 12 / 3 |
| `singularity-v3-raw` | 同 INT8、Turboなし | 20 steps | 12 / 3 |

[作者の配布元](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA)
のTurboFusion版には追加のTurbo系LoRAを重ねない。RAWの20 steps・12/3は比較用の初期値。
両方とも2段目のLBH・Euler 4 steps・開始σ 0.35、Mystic V5と既存の追加LoRA設定は維持。
実機での速度・VRAM・画質は未測定。最初は短尺、拡大なしで比較する。

00・01向けには選んだ本体だけを取得し、サイズとSHA256を確認する。上表のモード別容量は
Eros時の値。V3なら `base` 約41.38 GB、`all` 約69.93 GB（任意LoRA・Anime追加分を除く）。
`all` は02専用の公式Ref2VAも取得する。00・01だけなら `H3_FOXHUNTER_MODE=base`。
`swap` / `anime` 単独では00・01の本体は取得しない。
切り替え後は古いタブや保存済みJSONではなく、Podのワークフロー一覧から00・01を開き直す。
延長時は元動画と同一の本体を推奨。

## 03 Anime Studio（任意）

既存のライセンス設定はそのまま、03Aだけ試す場合は以下を指定。既存の
`all` / `base` / `swap` に追加する場合はモードを変えず、2行目だけ指定する。
未指定の既存モードでは03のモデルを追加取得しない。

```dotenv
H3_FOXHUNTER_MODE=anime
H3_ANIME_MODEL=i2v
```

| H3_ANIME_MODEL | 追加するワークフロー | anime単独のモデル合計 |
|---|---|---:|
| `i2v` | 03A：FL2VA。画像が冒頭の構図。FastDerope切替あり | 42.86 GB |
| `r2v` | 03B：Ref2VA。画像はキャラ参照。開始画は自由 | 42.47 GB |
| `both` | 03A＋03B。Qwen・VAEは共用 | 63.83 GB |

1. 線と影の境界が明瞭なセル画を読み込み、映像・環境音・音楽の欄を編集。
   まずは0.5 MP、5秒指定（124フレーム、約5.17秒）、固定Seedで実行する。
   生成サイズは入力比率を基に32の倍数、長さは17n+5フレームに丸める。
2. 一度の本生成（公式INT8 ConvRot、Euler / simple 20 steps、FP16映像VAE）で
   `output/FoxHunter/Anime/` にRAWとFINALの音声付きMP4を保存。
   RAWもH.264圧縮済み。両方24 fps、同じ音声。RIFEと拡大処理は入れていない。
3. FINALは[Anime Cadence](https://github.com/tazmannner/ComfyUI-H3-AnimeCadence)
   のauto・sharpest・followでコマを選び、Satsueiで線・光・粒子を調整する。
   followは初回にRAFT Smallの重みを取得する場合があり、使えない場合はOpenCVに切り替わる。
   動きがカクつく場合はcameraをsmoothに、線や発光が強い場合は撮影ノードをバイパス。
4. 03Aで速い動きがにじむ場合だけ「仕上げ」内のFastDeropeをON。
   [FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope)と
   [MAINodes](https://github.com/matlowai/ComfyUI-MAINodes)で動きの速い区間を広げ、
   DMADで再描画し、元の尺に戻す。専用TAEとDMADは03A起動時に取得、OFFなら補正処理は走らない。
   ONでは全区間が対象になることもあり、長尺や高解像度では時間・VRAM消費に注意。
   Ref2VAにはFL2VA用の再描画を適用しない。

00〜02に両方足すと合計約84.23 GB（別途コンテナ、作業領域、出力、任意LoRA）。
既存の00のAnime Cadenceとは登録名を分離している。

## What is included in 00 / 01

- The exact selected [CivitAI Eros Max beta5 file 3185144](https://civitai.com/api/download/models/3294059?fileId=3185144):
  `10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors`.
  It is fetched from the creator's pinned [Hugging Face copy](https://huggingface.co/TenStrip/10Eros-Max/blob/e4753986789e11aa50dd3eea15a774d4ef773a5a/10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors),
  whose SHA256 matches the selected CivitAI file. Its Turbo delta is baked in,
  so the old Silver Turbo LoRA is not stacked. This W4A8 edition is the exact
  file requested, although its creator recommends the separate INT8 edition
  as the beta5 default; treat output quality as experimental until rendered.
- Qwen3-VL NVFP4 encoder, INT8 video VAE, FP32 audio VAE, and
  `MysticXXX_MMH3-V5-ref2va.safetensors` from the requested private
  `uwgm/illustrious` repository. Mystic V5 starts OFF in 00 and ON at 0.5
  in 04. The first pass is Euler/simple at 8 steps,
  with video/audio sigma shifts 12/7 per the Eros beta5 creator's guidance.
- LBH 2D and 3D latent upscalers v1 BF16, TAE preview weights, and RIFE v4.26 weights.
  LBH moved the same v1 weights to a versioned folder, so the saved widget is
  updated to the **current filename**. Its optional upscale/RIFE nodes remain
  bypassed exactly as they were in the supplied JSON; use its control panel to
  enable them deliberately.
- Pinned AnimeCadence, Fantastic Media Loader, Pixaroma, Prompt IDE, RefMods,
  Use Everywhere, VideoHelperSuite, rgthree, KJNodes, and ComfyUI-VFI. The two
  Easy-Use IDs used by this graph are supplied by a small local compatibility
  package to avoid installing that pack's unrelated inference dependencies.

The default author-character example was replaced by a neutral <Picture 1>
prompt. The first-run duration was reduced from 14 to 5 seconds to avoid an
unintentional long, multi-pass run. The author's local output preview paths
were removed. No model weights or secrets are embedded in the image. All eight
assets total **33,962,725,035 bytes (~31.6 GiB)** and are downloaded at each
ephemeral Pod start with resumable parallel transfers and pinned size/SHA256
validation. Plan for a 150 GB container disk, no persistent volume.

## First run

1. Select the Community CUDA 12.8 image unless the host driver supports CUDA
   13 / r580+. Set `HF_TOKEN` from a RunPod Secret and explicitly confirm the
   MiniMax license/territory flags. `HF_TOKEN` also needs read access to
   `uwgm/illustrious` for 00 / 01. The checkpoint is byte-identical to the requested
   CivitAI file but downloaded from its author's Hugging Face repo, so no
   `CIVITAI_API_TOKEN` is needed for the checkpoint. The optional mosaic detector
   requires that token for its first download.
2. Upload a new image in the Fantastic Media Loader. Replace the neutral
   Prompt IDE text with the desired character/scene. The supplied `lunalovegood.wav`
   audio-upload node is muted; upload your own audio before enabling that branch.
3. Keep the initial 5-second setting and optional latent upscale/RIFE branches
   off for a first render. The saved workflow makes three parallel seed
   candidates, then offers an optional second-pass upscale;
   24/32 GB VRAM is **not** guaranteed. Raise duration or enable optional
   passes one at a time after measuring VRAM and output quality.

The build checks that ComfyUI can register all executable node IDs on CPU and
that the pinned ComfyUI/ComfyKitchen stack recognizes asymmetric W4A8.
That check is **not** a full GPU-generation test; only a live Pod render can
establish image quality and practical VRAM limits.

RunPod examples: `runpod-template.foxhunter-community-cu128.example.json` and
`runpod-template.foxhunter-fast-cu130.example.json`.

## 00 / 01 — HQ（非ループ）と従来方式

更新後のPodで配布版を開き直す。追加モデル・環境変数なし。旧ワークフローや保存済みAPIには
新ノードがないため、一括用テンプレートも再出力する。04のループは変更なし。

- **00**：画像を読み込んで Video Settings (1st Pass) の下の **HQ** を確認。
  FIRST FRAME ONならI2VA、OFFならRef2VA。Seamless LoopはOFF。プレビューから候補を選び、
  Single PassをOFF、Final Upscale PassをONにして実行。プレビューだけではHQ拡大は動かない。
  一括も同じHQスイッチを使用。LOOPを選ぶと両端ガイドの従来経路が優先される。
- **01**：左の Load Video に前の完成MP4、④には必要に応じてキャラ元絵や声の見本を入れる。
  ② MASK_39 + MP4、③ ON、右端 AUTO から試す。新しい映像を冒頭へ戻す循環処理は使わない。
  動作は動画末尾、外見は④の元絵（Picture 2）から引き継ぐ。声だけなら自動RefModなし。
  Handoffは対応するMP4と同じ組み合わせで使う。
- **HQの初期値**：生成0.65MP、Mystic OFF。00はPicture 1、01はPicture 2を
  参照し、ref_strength=1.0で自動RefModを追加する。0で通常の画像参照のみ。
  既に手動RefModが適用されていれば二重適用しない。仕上げはLBH 3D、Euler 2 steps、
  開始σ0.25、対応環境でSol-Attn。1段目の音声を維持し、73枚以下・重複22枚の
  区間を順番に処理する。01のMASK_39は仕上げサイズでも末尾39枚を再設定する。
- **HQのmax_mp**：既定2.60。00は縦横2倍まで、01は元動画の寸法まで（32px丸め）。
  例：672×960 → 1344×1920。01の③にある別のmax_mpはLegacy専用。
  1段目でOOMなら生成MPか秒数、仕上げでOOMならHQのmax_mpを下げる。
  上限を超えた01の素材は最後に通常リサイズする。フレーム全体のCPU RAMも必要。
- **比較**：HQをLegacyへ切り替えると自動RefModと分割仕上げは無効。以下のLBH 2D等の設定を使う。
  生成MP・LoRAは共通の独立設定。以前の初期値を再現するなら00は0.50MP、01は0.60MP、
  どちらもMystic 0.5に戻す。同じSeedでの比較ではこれらを変更しない。
- **01のcheck_join**：ONなら完成版に加え、接続前後の短い一時プレビューと検査結果を出す。
  次の延長には短いプレビューではなく、モザイクOFFなら完成版、ONなら② `private_source` の原版を使う。
  映像の実際の切替と新規動作・音声の開始が
  異なる場合は両地点で、動きの方向・速さ、色、音の段差等を調べる。検査は目安で、
  動きや顔の一致を保証せず、再生成も行わない。検査を省略しても完成MP4は残る。

## 00 — 画像1枚から音声付きループを作る

1. 更新版 `00_FoxFur_Seed_Hunter_v3` を開き、**Normal** のまま Media Loader の
   `Picture 1` に画像を1枚だけ入れる。出力の縦横比を画像に合わせる。
2. `Switch Current Prompt Editor` の下の **Seamless Loop · 画像1枚 → 両端＋音声**
   （#630）を **ON**。手動の FIRST FRAME / LAST FRAME は両方OFFでよい。
   ループ時はこの2つのガイドより #630 が優先される。Picture 2 を足すと別の参照としては残る。
3. まず5秒、固定カメラで、元の姿勢に戻るひと続きの動作を指定する。
   音は一定の環境音をベースにし、目立つ効果音や台詞は境界をまたがせない。
   候補を見てから拡大する場合は **ループONのまま** シードと入力を変えず、
   候補を選び `Enable Upscale Pass` をONにする。拡大する場合は Single Pass はOFF。
   最初の比較は RIFE・Anime-Style Frame Rate ともにOFF推奨。
4. 音声付きの Final Video を繰り返し再生して確認する。Wan、別の音付け工程、
   追加モデル・環境変数は不要。OFFに戻すと従来の手動ガイドと通常出力に戻る。

1段目とLBH拡大後の2段目で、各解像度の先頭・最終フレームを同じ元絵でガイドする。
プレビューも完成版も、各MP4の直前だけで重複する終点を外し、映像の実尺に合わせた音声の
境界を最大30msクロスフェードする。124枚なら24fpsで123枚、RIFE 48fpsで246枚（どちらも5.125秒）。
中央の効果音を時間移動させず、逆再生や無音の挿入もしない。ファイルは1周分。
ガイドは画像の強制置換ではないため、姿勢や動きの速度、音の内容、再生アプリ側の周回の間まで
完全に一致する保証はない。延長・Dialogue専用モードとは併用しない。

## 00・01・04 — 追加LoRAセット（任意）

`H3_FOXHUNTER_EXTRA_LORAS=1` で `base` / `all` の起動時に6本（計753,360,376 bytes）を
`models/loras/MINIMAX/` へ並列取得する。配布先は `manifests/foxhunter_extra_loras.json`。
`MODEL_VERIFY=size` でもこの6本はSHA256必須。全て固定版のHugging Faceから取得し、
取得・照合に失敗した行だけを00・04から外して起動する。ログは成功時 `optional LoRA ready`、
失敗時 `skipping optional LoRA`。この6本にCivitAIトークンは不要。
再起動時には検証済みの必須ファイルを除いた残り容量＋8 GiBで判定する。
必須モデルやMystic V5の取得失敗時は従来どおり起動を停止する。
不要なら未指定または `0` に戻す（既存ファイルは削除しない）。`anime` / `swap` 単独では対象外。

新しいPodで配布版を開き直す。保存済みグラフや古いタブには追加されない。

- **00**：`LoRAs (Applies to both Stage 1 and Stage 2)`（#554）で使う行だけON。Mystic V5は初期OFF。
- **01**：⑤（#19、初期表示は Mystic V5）の `lora_name` で `MINIMAX/` 内から1本を選び、
  `strength_model` を0から変更。00の選択は引き継がない。
- **04**：⑤「LoRA選択」はA/B/C共通。Mystic V5は0.5で初期ON。単体比較ではこれもOFFにする。

追加行は全て初期OFF。既存のLG Slider v1.0 (-1.0)、Furry Physics REF2VA v1.5 (0.6)、
HMPenis v2.0 (0.6) の設定は変更なし。新規3本の強度は比較の出発点で、効果を保証するものではない。

| 配布元・対象版 | ファイル名 | 開始強度 | 試し方 |
|---|---|---:|---|
| [HMNSFW AIO V2.5](https://civitai.red/models/2834417/hmnsfw-aio-sex-lora?modelVersionId=3268303) | `HMNSFW-AIO-V2.5.safetensors` | 0.6 | 作者の目安は0.5〜0.9。I2Vから。V2や最新版とは別。 |
| [H3 Ass Jiggle I2V v1.0](https://civitai.red/models/2880033/h3-ass-jiggle-i2v?modelVersionId=3255024) | `ass_jiggle_H3_i2v_v1.0.safetensors` | 0.8 | FL2VA/I2V向け。00で `<Picture 1> is FIRST FRAME` をON。作者の目安は0.8〜1.0。 |
| [Solo Dildo v1.0-H3](https://civitai.red/models/1707303/solo-dildo?modelVersionId=3378450) | `h3_base_dildo_v1.0_9250.safetensors` | 1.0 | 作者のテスト値は1.0、推奨モデルは10ErosMax。同ページの別モデル用設定と混ぜない。 |

まず00で画像・Seed・本文・尺を固定し、アップスケールを切った状態で全OFF→1本だけONを比較する。
顔や画風が変わるなら0.1ずつ下げる。弱い場合も一度に変えるのは強度か本文の片方だけ。
00・04はトリガーを本文に自動挿入しない。V2.5とSoloの指定H3版にはAPIの登録語なし。
Jiggleは[指定版の trainedWords](https://civitai.com/api/v1/model-versions/3255024)から
動きに合う表現を選び、動作の原因と一緒に本文へ書く。ファイル名やLoRAタグを本文へ入れる必要はない。

## 00 — Legacyの2段目と共通の引き継ぎ

新イメージで配布版の00と01を開き直す。古いタブや保存済みAPIテンプレートの配線は自動更新されない。
00の Final Upscale Pass は従来通り初期OFF。使う場合は候補を選び、ONにする。
初期値は [LBH 2D](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)、
sharpness_2d=1（1〜6）、Euler 4 steps、start sigma=0.35、2段目のSparse AttentionはOFF。
旧denoiseの割合ではなく実際の開始σから0まで。粗い場合は同じSeedで0.25と比較する。
従来のLBH 3Dも選択可（sharpnessは無効）。2Dモデルは約364MB追加。

00の実行されたプレビュー・Single・Final各経路では、01 Handoff がONなら
末尾39枚相当の映像・音声latentを `output/FoxHunter/Handoff` に保存する。
時刻（Pod側）・Preview番号等・解像度とログのファイル名で選ぶ。39枚未満は保存しない。
これは映像・音声を復元可能なデータ。不要ならOFF。別Podへの自動移動はない。
Sample #2専用の一括APIはプレビュー経路を省くため、未加工の完成MP4から延長する。

## 01_FoxHunter_Extend_AB — 前の動画から続きを作る

新しい FoxHunter イメージで 01 を開き直すこと。
旧PodへのJSONのコピーだけでは新しい末尾抽出・連結ノードは入らない。
1回につき1本の連結済み MP4（`output/FoxHunter/Extend_*.mp4`）を出力する。
モザイクONでは再延長用に未加工の原版も別途保存する。

1. 左上の **Load Video** に前の完成動画を1本入れる。20秒を超えても切り抜き不要。
   次の延長は前回のモザイクがOFFなら連結済み MP4 をここに指定し、ONなら② `private_source` で原版を選択。
   動画は元絵欄には入れない。
2. **A：動画だけ**。画像を入れないか、画像の電源を OFF にする。
   **B：同じ動画＋元絵**。右隣の④に元画像を1枚追加し ON にする。
   動画と元絵は別の入力。元絵は開始位置を上書きしない。RefMod ファイルは不要。
   A・B とも、声質を合わせたい場合のみ④に声の見本を追加できる（下記）。
3. ②の `method` と `handoff` を選ぶ。
   - **MASK_39 + MP4（既定）**：末尾39枚（1.625秒）を再エンコードし、生成中に映像と音声の先頭部分を固定。音声トラックがない場合は映像のみ固定。`frames` の表示は無視する。
   - **MASK_39 + 保存ファイル**：同じMP4に対応するHandoffを選ぶ。候補がなければノード一覧を更新。MP4も全編連結・画像参照用に必要。保存サイズに合う段だけ直接利用し、合わない段では同じMP4の末尾を再エンコードする。異なる動画・別の候補・編集済み動画のデータを混ぜない。同じサイズの別動画は判別できない。RIFEや音声差し替え後はMP4推奨。
   - **GUIDE + MP4**：従来のガイド。ここだけ `frames` が有効で、既定22枚。1 / 5 / 22 / 39 / 56から選択。短い素材はこの方法。
   - 01の `save_handoff` がONなら次回は出力MP4と同じExtend番号の保存データが使える。最後の動きの速度・向きまで保証するものではない。
   - **② size_mode=AUTO（既定）**：00の生成情報または新版01のMP4に記録された1段目の幅・高さを使う。例えば00の1段目が704×960、完成が1376×1888なら、前者で続きを生成し、後者で仕上げる。②の `megapixels`（既定0.65）は1段目の上限の目安。情報がない・寸法が不適切・上限超過の場合や `size_mode=MP` の場合は、従来のMP計算を使う。対応する1段目のHandoffを選んだ場合はそちらを優先。ログの `01 base=... from=00/01/MP/handoff` で確認できる。
4. IDE の冒頭行は残して続きの動作を入力。`<Picture 1>` はガイドの先頭（1なら最終画）。
   元絵はローダーの画像1枚目だが、モデルには追加の `<Picture 2>` として渡る。
   比較中は元絵の ON/OFF だけを変え、同じシード・本文・引継ぎ枚数で順に実行する。
5. フレーム数は追加秒数（4〜12秒）×24＋引継ぎ枚数を最も近い H3 の 17k+5 に丸める。
   5秒指定なら1枚時に123枚、22枚・39枚時に119枚を追加する。重複は二重に数えない。
6. 右端 **08 → 継ぎ目補正 → seam_mode** を選択。最初は **AUTO** を推奨。
   - **OFF**：従来の固定位置で連結。元動画の末尾を一切置き換えたくない場合に使う。
   - **AUTO**：元動画の末尾と生成された同時刻のガイドをCPUで比較し、位置・動きの
     差が小さくなる場合だけ、映像の切替位置を重複区間内で前倒しする（1枚時や
     生成サイズが元より小さい場合は固定）。元動画の末尾の一部が生成側の映像に
     入れ替わることがある。位置の補正を最大8枚で徐々に戻す。
   - **STRONG**：位置補正の許容幅を広げ、最大12枚で戻す。動きが境界で急に跳ぶときは
     双方向の光学フローで境界の1枚の置換も試す。対応が悪い場合は補間しない。
   - **color_match=ON**：ガイドの同時刻の重複（推奨39枚）と、その直後の新規動作を別に照合。補正が他のフレームでも有効な場合は、延長側だけで色調を維持する。急なカットや光の変化では補正を抑える。1枚ガイドや短尺では短い補正に戻る。OFFは従来の1枚比較。
   - **階調補正（自動）**：AUTO / STRONG、color_match=ON、FIRST / LOCAL で有効。ガイド5枚以上・追加17枚以上で、新規部分の先頭6枚から、暗部・中間調・明部ごとのずれと小さな色かぶりを測る。続く最大6枚でも改善を確認できた場合だけ、冒頭の数枚の変化に追従したあと、そのショット内で補正を維持する。採用時は検査結果とログに「階調補正」と表示。動きが大きい、照明が変化中、従来補正で十分などの場合は無理に適用しない。追加モデル・環境変数は不要。
   - **color_reference=FIRST**（推奨）：続けて延長するとき、最初の動画の末尾5枚も構図が似ている場合だけ弱く参照する。加工前の連結済みMP4の description に基準位置を記録する。再編集などで記録が消えたら、その入力が新しい基準。**LOCAL** は直前の動画だけ、**PULSE** は旧方式（8枚／STRONG 12枚で色補正も解除）。補正するのは保存する映像で、受け渡す潜在は変更しない。
   - **repair_audio=ON**：前後に音があり、接続点付近で10〜180msだけ途切れた場合に、周囲の静かな音の断片で補う。セリフの復元ではない。意図的な短い無音を残すならOFF。両補正ともCPU処理で、`seam_mode=OFF` では無効。
   - **check_join=ON**：完成MP4で映像切替と新規動作の直後、8枚後、24枚後の色を検査。肌・影・背景などは色と位置による推定で、動きが大きいと「判定外」になる。警告時はプレビューも確認する。検査OFFでも補正は有効。元動画がBT.709の限定レンジなら、保存時の変換とプレビューの色指定も揃える。
   - 元ファイルは上書きしない。どのモードも総尺・音声の接続位置は共通。
     顔やポーズの描き直し、意図的なカットの修復はできない。大きな変形や残像が
     出る場合はOFFと比較する。ログの `cut=19/22` は3枚前倒し、
     `interpolated=1` は補間採用。旧APIで指定を省くとOFF。追加モデル・外部送信なし。

### 01で00と同じ声を参照する（revision 9）

1. ①には前の完成MP4、④には00でも使った短い話し声の WAV / MP3 を入れて ON。
   1人ならBGMや他人の声が混じらない1ファイルを推奨。長い録音は必要な部分に切り詰める。
   ④の画像の有無にかかわらず、有効な音声の順に `<Audio 1>` ～ `<Audio 3>`。
2. I2VAの冒頭行は残す。新しいセリフは `integrated_multimodal_description` の
   `[Shot 1]` 内に、引き継いだ動作に続けて書く。例えば：

   ```text
   She (S1) speaks in the voice of <Audio 1>. <d>[Japanese] おかえり。</d>
   ```

   `overall_soundscape` の `No speech.` は削除。参照しないときは音声をOFFにし、本文の対応タグも外す。

①の音は従来どおり末尾の引継ぎと連結に使う。④は声質の参考であり、録音の貼り付けや
セリフの強制再生ではない。毎回同じ見本を指定しても声の完全一致は保証されない。
声質参照に追加モデルや環境変数は不要。

### 01で00のアップスケール済み動画を延長する

00の **Final Upscale Pass 後のMP4** を①に入れる。01（revision 7以降）の
左端、②の直下に **③ 続きのAIアップスケール** と **00と同じLBH** がある。
古いタブや履歴のグラフではなく、新しいPodに入った01を開く。
環境変数・追加モデルは不要（`H3_FOXHUNTER_MODE=base` または `all`）。

以下はLegacyの場合。HQは上記の設定が優先される。

- 既定ON。② `megapixels=0.6` の例では続き＋重複区間を生成し、③ `max_mp=1.6` を目安に
  元動画の寸法まで拡大する。目標は32px単位、最終MP4は常に元の寸法。
  例：896×1632 → 約0.6MPで続き生成 → LBHで896×1632 → 継ぎ目補正 → 連結。
  既存部分はAI処理せず、連続延長でも出力サイズは増えない。
- 00と同じ方式を選ぶ。初期値はLBH 2D・sharpness_2d=1。3Dではsharpness無効。
  07の2段目はEuler・4 steps・開始σ 0.35。ノイズが出る場合は `denoise` を0.25に下げる。
  GUIDEとMASK_39は2段目のサイズで再設定し、映像・音声・次回Handoffに同じ段の結果を使う。
- ③ OFF、または1段目から拡大不要ならLBHと2段目は実行しない（ログ `Extend LBH=SKIP`）。
  低解像度のプレビューを入れても全編を高解像度に変換する機能ではない。
  元動画が大きくVRAMが厳しい場合は、まず追加秒数か③のmax_mpを下げる。
  足りない分だけ通常のリサイズで元の寸法に合わせる。②だけを下げても2段目の負荷は下がらない。

FoxHunter の固定24fps MP4 推奨。縦横偶数・回転タグなし・4K相当以下。
FFmpeg がガイド用に末尾だけを読み、生成用に既定約0.65MPを上限に32px単位に丸める。新規部分は元の寸法に
戻し、互換性のある H.264 の元映像は再圧縮せず連結。非互換なら24fpsに変換する。
音声は通常、境界直前の20msでクロスフェードする。短い無音を補った場合はフェードを手前に移し、
後続音の時刻を変えずに全編を AAC に再圧縮。入力側に音声がなければ
元の区間は無音。長さに応じた処理時間と一時ディスクは必要だが、元動画全体は
IMAGE テンソルにしない。元動画全体のAI拡大・全自動の連続延長は行わない。

起動時は公開の本体など（aria2）、Qwen・VAE（Xet）、非公開LoRAの3系統を並列取得。
各系統の検証後に全ファイルのサイズを再確認する。環境変数の変更は不要。
`[foxhunter] setup` はコンテナ起動以降の秒数であり、RunPod のイメージ取得時間は含まない。

## 02_FoxHunter_BFS_Character_Swap_v1.1

1. **Load Video** に元動画（固定24fpsのMP4推奨）、**Load Image** に置換したいキャラの画像を1枚指定。
2. まず5秒程度・0.3 MP。開始秒と秒数で区間を選べる。秒数0は開始位置から最後まで。
   1回5〜362枚（最大約15.08秒）。長い動画は区間を指定し、出力はその区間だけ。
3. `character_details` に元絵の外見を英語で記入（例：`woman, blue hair, white jacket`）。
   空欄でも画像は渡るが、特徴を書く方を推奨。`target_in_video` は置換する元動画の人物。
   1人なら既定のまま。複数人なら服と位置を指定（例：`the man on the left in green`）。
   `body_swap:`、Subject と Picture の対応は自動。マスク作業不要。
4. 実行。元動画は Add Guide の0フレーム目に入り、音声付きなら音もガイドへ渡す。
   末尾だけを17k+5枚に補完して推論し、保存前に補完分を除去。元音声付きの結果は
   `output/FoxHunter/BFS_Swap*audio.mp4`。無音素材には新しい音を付けない。

作者の[ガイド](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/docs/character-swap.md)
と[ネイティブ版](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/5a2770de134c2f006790dddcb9ecaad3d88836f2/workflows/minimax_h3_character_swap_workflow_native_nodes_v1.1.json)
に基づく単一パス。公式Ref2VA INT8、FP16動画VAE、DMD 8-stepとBFS v1.1各1.0、Shift 12/3、
Euler/simple、CFG相当1。外見は手入力で、追加の自動記述モデル・Shot Planner・2パス目は使わない。
人物の類似度や背景の保持は素材に依存する。[配布条件](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/LICENSES.md)も確認すること。

### LickingLips_V1_H3

`H3_LICKING_LIPS=auto` が既定。RunPod Secret の `HF_TOKEN` に
`uwgm/nikke-civitai-backup` の読み取り権限が必要。起動時に
[指定LoRA](https://huggingface.co/uwgm/nikke-civitai-backup/resolve/main/LickingLips_V1_H3.safetensors)
のコミット、サイズ、LFS SHA256を解決し、同コミットで取得して照合、safetensorsの構造も検証する。
初回取得不可なら警告して追加LoRAなしで起動。`1` は取得必須、`0` は取得しない。
取得できた場合、02 の追加LoRAノードの強度0＝OFF。まずOFFで比較し、必要なら徐々に上げる。
00・01でも既存のLoRA欄から選択可。BFSやDMDの欄は入れ替えない。

## 画像×プロンプトを一括登録する（サンプル2専用・I2VA / Ref2VA / LOOP）

画像1枚と全文プロンプト1本で、**サンプル2 → latent upscale → 第2パス → 音声付きMP4**を1件だけ実行します。サンプル1・3、低解像度プレビュー保存、RIFEは実行しません。HQは第1パスの音を維持し、Legacyは第2パスの音を使います。元のワークフローは変更しません。

最初に `00_FoxFur_Seed_Hunter_v3` を開き、通常の画像参照モードで **Preview #2 = ON、Final Upscale Pass = ON、Single Pass = OFF** にしてください。解像度・尺・LoRA・シードは普段動いている設定を使います。画像と全文プロンプトはジョブごとに差し替えるため、元の画面で画像を入れ替える必要はありません。専用の動画継続・音声参照モードとの併用は対象外です。

PC・iPhoneともに右下の「画像を一括登録」→「全件の画像の使い方」を選択します。Windows用の別クライアントでも同じ選択ができます。選択は今回の一括分にのみ適用されます。

- **I2VA**：各行の画像を `<Picture 1>` に入れ、00と同じく1段目の `MiniMaxH3AddGuide` でフレーム0にも指定します。2段目は1段目の結果を拡大して処理します。元絵と画角を揃えてください。リサイズ・VAE処理があるためピクセル単位の一致は保証されません。
- **Ref2VA**：画像は参照のみで、開始構図は固定しません。
- **LOOP**：各行の画像1枚で生成・拡大の両方に先頭と末尾を指定し、音の境界も処理します。1件ずつ順番に実行します。
- **自動**（既定）：00の Seamless Loop（#630）がONならLOOP、そうでなければ `<Picture 1> is FIRST FRAME` がONならI2VA、OFFならRef2VAです。WindowsクライアントはAPI JSONの #630 の値と先頭ガイド（#272）の有無で判定します。明示選択が自動判定より優先されます。

例：`001.png`・`001.txt`・`002.jpg`・`002.txt` を一度に選択し「登録した順に生成」。Windows用クライアントの「画像を追加」では画像だけ複数選択すると同じフォルダの同名.txtも読み込みます。

- **現在稼働している従来イメージ（Windows）:** 上の設定をComfyUIで「Export (API)」して保存（通常のワークフローJSONでは不可）。PCで `FoxHunter_Batch.cmd` を開き、PodのComfyUI接続URLとAPI JSONを指定。次に **「② 一覧ファイルを開く」** で下記形式のUTF-8テキストを選び、「③ 未完了の行を順番に生成」を押します。画像と一覧が同じフォルダなら画像を選ぶ作業も不要です。別の場所なら画像フォルダを1回指定します。ファイルの代わりに「コピーした一覧を一括登録」も使えます。従来の個別編集、画像と同名の `.txt` 自動入力にも対応。PCとランチャーは完了まで起動したままにしてください。Python 3.10以降＋Tkが必要で、pip追加・環境変数変更は不要です。認証なしで直接接続できる個人用Pod向けです。
- **iPhone / Safari（Podだけで一括生成）:** 上記のワークフローを開き、画面右下の **「画像を一括登録」** をタップ。「ファイル」で `ラピ.png` と `ラピ.txt` のような画像＋同名UTF-8テキストを、必要な組数まとめて**同時に**選びます（PNG/JPEG/WebP、最大100組。写真アプリではなく「ファイル」を使用）。表示された対応を確認し「登録した順に生成」を1回タップ。テキストはSafari内で読み取り、生成先のPodにだけ送ります。登録完了まではSafariを前面に保ち、**「Pod受付済み」** が出たら画面ロック・タブを閉じても処理は続きます。PC・手動貼り付け・API JSONエクスポートは不要です。デスクトップでもFoxHunterメニューか `H3 Prompt IDE` ノードの右クリックから同じ画面を開けます。進捗は「直近の一括生成の進捗」で確認。Pod自体を停止・再作成すると待機リストは復元されません。

**Windows用の一覧例（prompts.txt）：**

```text
[ラピ.png]
The character turns toward the camera as the wind lifts her hair.

[scene 02.webp]
The character watches a paper boat drift downstream.
Soundscape: running water and distant birds.
```

見出しは実際のファイル名（拡張子込み）。本文は複数行可。空のリストから取り込むと一覧順、すでに画像を登録している場合は画像の登録順で、名前で照合します。画像名の重複や未入力がある場合は反映せず、生成も開始しません。

出力はPodの `ComfyUI/output/foxhunter_batch/<実行ID>/` 配下で、ファイル名に行番号と画像名が入ります。前の行のMP4保存が履歴で確認できるまで次の行を投入しません。キューが空なら行間にComfyUIへキャッシュ・モデルの解放も要求します。1本自体が収まらない設定はOOMになるため、まず実績のある単体設定で試してください。OOM・中断・保存失敗・通信エラー時はそこで停止し、自動で再送しません。通信切断時は二重生成を避けるためPodの履歴を確認してから未完了分を再登録してください。単独利用のPod向けです。
