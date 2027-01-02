"""Build 05: apply FoxHunter mosaic to an existing MP4 without loading H3."""
import argparse
import json
from pathlib import Path

from build_foxhunter_extend import add_mosaic_settings, graph_tools

FILENAME = "05_FoxHunter_AutoMosaic.json"


def build():
    nodes, links, groups, column, add, wire = graph_tools()
    column("01   /   元の動画", 484, "#287962")
    add(1, "LoadVideo", "① MP4をアップロード  ·  固定fps", 800, [], ["VIDEO"])
    column("02   /   自動モザイク", 478, "#405876")
    add_mosaic_settings(add, 2, "② モード・検出範囲  ·  既定 Fast", mode="Fast")
    add(3, "MarkdownNote", "使い方  ·  生成モデルは使いません", 446, [
        "### ① にMP4を読み込み、②を調整して実行\n"
        "元ファイルは変更せず、FoxHunter/AutoMosaic に別名保存します。"
        "モード OFF や検出ゼロでは保存しません。\n\n"
        "**loop**：ループ素材のときだけ ON。末尾と冒頭の追跡をつなぎます。尺は変わりません。\n\n"
        "固定fps・偶数寸法・4K以下のSDRに対応。全フレームを処理し、音声はそのままコピーします。"
        "可変fpsは先に固定fpsへ変換してください。\n\n"
        "**公開前に全編を確認してください。** 検出漏れや誤検出の可能性があります。"])
    column("03   /   完成版と検出結果", 536, "#287962")
    add(4, "FoxHunterMosaicVideo", "③ 処理済みMP4を保存  ·  ループ素材のみ ON", 690,
        [False], ["report:STRING"], ["video:VIDEO", "mosaic:FOX_MOSAIC"])
    wire(1, 4, "video")
    wire(2, 4, "mosaic")
    add(5, "PreviewAny", "検出結果  ·  保存後に全編を確認", 310, [], ["STRING"], ["source:STRING"])
    wire(4, 5, "source")
    return dict(id="ef16cdf1-f7cf-4bde-bcb9-e71953a659f6", revision=1, version=0.4,
                nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links),
                extra={"ds": {"scale": 0.72, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    target = args.output_dir / FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(target)
