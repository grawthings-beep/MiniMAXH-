# FoxFurEssence H3 Seed Hunter v3

This is an isolated, first-priority RunPod image for the user-supplied workflow.
It does **not** overwrite the existing stable 04/09 workflows or their Docker
tags. Open `00_FoxFur_Seed_Hunter_v3` from ComfyUI Workflows after the pod starts.

## What is included

- The exact selected [CivitAI Eros Max beta5 file 3185144](https://civitai.com/api/download/models/3294059?fileId=3185144):
  `10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors`.
  It is fetched from the creator's pinned [Hugging Face copy](https://huggingface.co/TenStrip/10Eros-Max/blob/e4753986789e11aa50dd3eea15a774d4ef773a5a/10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors),
  whose SHA256 matches the selected CivitAI file. Its Turbo delta is baked in,
  so the old Silver Turbo LoRA is not stacked. This W4A8 edition is the exact
  file requested, although its creator recommends the separate INT8 edition
  as the beta5 default; treat output quality as experimental until rendered.
- Qwen3-VL NVFP4 encoder, INT8 video VAE, FP32 audio VAE, and
  `MysticXXX_MMH3-V5-ref2va.safetensors` from the requested private
  `uwgm/illustrious` repository. Mystic V5 is enabled at 0.5 strength in the
  visible Pixaroma LoRA loader. The first pass is Euler/simple at 8 steps,
  with video/audio sigma shifts 12/7 per the Eros beta5 creator's guidance.
- LBH 3D latent upscaler v1 BF16, TAE preview weights, and RIFE v4.26 weights.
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
   `uwgm/illustrious`. The checkpoint is byte-identical to the requested
   CivitAI file but downloaded from its author's Hugging Face repo, so no
   `CIVITAI_API_TOKEN` is needed for this profile.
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

## 01_FoxHunter_Extend_AB — 前の動画から続きを作る

通常の 00 はそのまま。新しい FoxHunter イメージで 01 を開き直すこと。
旧PodへのJSONのコピーだけでは新しい末尾抽出・連結ノードは入らない。
1回につき1本の連結済み MP4（`output/FoxHunter/Extend_*.mp4`）を保存する。

1. 左上の **Load Video** に前の完成動画を1本入れる。20秒を超えても切り抜き不要。
   次の延長も前回の連結済み MP4 をここに指定。動画は元絵欄には入れない。
2. **A：動画だけ**。画像を入れないか、画像の電源を OFF にする。
   **B：同じ動画＋元絵**。右隣のキャラ元絵欄に元画像を1枚追加し ON にする。
   動画と元絵は別の入力。元絵は開始位置を上書きしない。RefMod ファイルは不要。
3. `frames` は既定 **22**（約0.92秒）。最終画だけなら **1**。
   1 / 5 / 22 / 39 / 56 のうち入力枚数と指定値を超えない最大値（最低1）へ丸める。
   1では最終画のみ、複数枚では末尾区間の映像と音声をフレーム0にガイドとして渡す。
4. IDE の冒頭行は残して続きの動作を入力。`<Picture 1>` はガイドの先頭（1なら最終画）。
   元絵はローダーの画像1枚目だが、モデルには追加の `<Picture 2>` として渡る。
   比較中は元絵の ON/OFF だけを変え、同じシード・本文・引継ぎ枚数で順に実行する。
5. フレーム数は追加秒数（4〜12秒）×24＋引継ぎ枚数を最も近い H3 の 17k+5 に丸める。
   5秒指定なら1枚時に123枚、22枚時に119枚を追加する。元動画はそのまま先頭に置き、
   生成側の映像・音声から同じ重複時間を除去する。無音素材の先頭には無音を補う。

FoxHunter の固定24fps MP4 推奨。縦横偶数・回転タグなし・4K相当以下。
FFmpeg が末尾だけを読み、生成用に既定約0.5MPに縮小する。新規部分は元の寸法に
戻し、互換性のある H.264 の元映像は再圧縮せず連結。非互換なら24fpsに変換する。
音声は境界直前の20msでクロスフェードし、全編を AAC に再圧縮。入力側に音声がなければ
元の区間は無音。長さに応じた処理時間と一時ディスクは必要だが、元動画全体は
IMAGE テンソルにしない。AI 拡大・光学フロー補正・全自動の連続実行は行わない。

起動時は公開の本体など（aria2）、Qwen・VAE（Xet）、非公開LoRAの3系統を並列取得。
各系統の検証後に全ファイルのサイズを再確認する。環境変数の変更は不要。
`[foxhunter] setup` はコンテナ起動以降の秒数であり、RunPod のイメージ取得時間は含まない。

## 画像×プロンプトを一括登録する（サンプル2専用）

画像1枚と全文プロンプト1本で、**サンプル2 → latent upscale → 第2パス → 音声付きMP4**を1件だけ実行します。サンプル1・3、低解像度プレビュー保存、RIFEは実行しません。映像と音は第2パスから取得します。元のワークフローは変更しません。

最初に `00_FoxFur_Seed_Hunter_v3` を開き、通常の画像参照モードで **Preview #2 = ON、Final Upscale Pass = ON、Single Pass = OFF** にしてください。解像度・尺・LoRA・シードは普段動いている設定を使います。画像と全文プロンプトはジョブごとに差し替えるため、元の画面で画像を入れ替える必要はありません。専用の動画継続・音声参照モードとの併用は対象外です。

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
