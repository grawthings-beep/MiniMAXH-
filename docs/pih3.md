# pi-H3 1.5 / 4-step DWD 比較用Pod

FoxHunterは変更しない。比較用タグは `ghcr.io/grawthings-beep/minimax-h3-i2v:pih3-15-dwd-cu130`。
RunPodでRTX 5090（CUDA 13対応ホスト）を1枚、Container Disk 150 GB、Volume 0、HTTP 8188。
Start Commandは空欄。必要ファイル5本（42.27 GB）はPod起動時に取得、SHA256を確認する。
ベースは公式FL2VA pruned INT8、重みはLakonikの4-step DWD。Hugging Face/CivitAI Secretは不要。
利用条件を確認したうえで `ACCEPT_MINIMAX_H3_LICENSE=1` と、実際に該当する資格フラグを設定する。

1. ComfyUIで `01_piH3_15_4step_DWD_Image_to_AV` を開く。
2. 左の `First frame` に画像をアップロードし、隣の `Full prompt` を置き換える。
3. 最初は約5秒・0.40 MP。縦画像なら `Resolution Selector` を9:16へ。
4. グループではなく右上の実行回数を3にして全体を実行。シードは42, 43, 44へ順送りし、同時ではなく3本順番に生成する。
5. アップスケールなしの音声付きMP4が `ComfyUI/output/piH3_15/` に3本出る。Podを止める前に保存する。

比較するならFoxHunterも同じ画角・尺・入力画像・プロンプトで、アップスケールOFF。
このFL2VAでは画像が**最初のフレーム**になる。FoxHunter側も `<Picture 1> is FIRST FRAME` をONにすると条件を近づけられる。
通常のFoxHunter参照モードと比較するなら、開始構図の自由度の違いも結果として見る。
外部音声入力・Gemma・RefMod・2-step・潜在アップスケールはこの試験に含まない。
最初の1本はモデル読み込みとTritonの初回コンパイルを含むので、2本目以降と区別して測る。

グラフは [Lakonikの公式KJ-Sol版](https://github.com/Lakonik/ComfyUI-piFlow/blob/f259c78d494b16536626617104383ec0d88c0960/workflows/pi-H3-1_5-DWD-KJ-Sol.json)（Apache-2.0）を元に、起動時に4-step・冒頭画像1枚向けに整形する。
CIのCPU起動とノード登録確認は実動画生成やRunPodでの速度・VRAM保証ではない。
