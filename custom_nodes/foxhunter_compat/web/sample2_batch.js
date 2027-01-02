import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { pairFiles } from "./pair_files.mjs";

const label = "サンプル2 → アップスケール 一括生成";
let dialog;
function el(tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
}
async function json(path, options) {
    const r = await api.fetchApi(path, options);
    if (!r.ok) throw new Error((await r.text()).slice(0, 1800) || r.statusText);
    return r.json();
}

function showBatch() {
    // The same dialog keeps its rows when reopened after editing the canvas.
    const node = dialog.dataset.workflow === "00" && app.graph?.getNodeById(641);
    const note = dialog.querySelector(".fox-seed-attention");
    note.hidden = node?.type !== "FoxHunterSeedAttention";
    if (!note.hidden) {
        const value = name => node.widgets?.find(w => w.name === name)?.value;
        const method = value("method"), beta = value("beta");
        let setting = method === "OFF" ? "OFF（従来の設定）" : method || "入力に従う";
        if (method === "Sol-Attn2" && Number.isFinite(beta)) setting += "（β=" + beta + "）";
        if (node.mode === 4) setting = "バイパス";
        if (node.mode === 2) setting = "無効";
        note.textContent = "00 本生成（Preview #2）：" + setting + "。全件で #641 の設定を使います。仕上げは別設定です。";
    }
    const panel = app.graph?.getNodeById(dialog.dataset.workflow === "04" ? 50 : 642);
    const mosaic = dialog.querySelector(".fox-mosaic");
    mosaic.hidden = panel?.type !== "FoxHunterMosaicSettings";
    if (!mosaic.hidden) {
        const get = name => panel.widgets?.find(w => w.name === name)?.value;
        const setting = get("mode") === "OFF" ? "OFF" : [get("mode"), get("coverage_preset")].join(" / ");
        mosaic.textContent = "全件の自動モザイク（#" + panel.id + "）：" + setting + "。検出漏れがないか保存後に目視確認してください。";
    }
    if (!dialog.open) dialog.showModal();
}

function openBatch() {
    const perfect = app.graph?.getNodeById(3)?.type === "FoxHunterLoopMethod";
    if (dialog && dialog.dataset.workflow !== (perfect ? "04" : "00")) {
        dialog.remove();
        dialog = null;
    }
    if (dialog) return showBatch();
    dialog = el("dialog");
    dialog.dataset.workflow = perfect ? "04" : "00";
    dialog.style.cssText = "width:min(740px,90vw);max-height:82vh;overflow:auto;padding:20px;background:#262a30;color:#eee;border:1px solid #777";
    const title = el("h3", label);
    const help = el("p", "① 00で Preview #2 と Final Upscale Pass をON、Single PassをOFF。② 画像の使い方を選択。③ 001.png と 001.txt などをまとめて選び、生成開始。Pod受付まではこの画面を開いてください。");
    const modeLabel = el("label", "全件の画像の使い方 ");
    const mode = el("select");
    mode.style.cssText = "display:block;width:100%;padding:8px;margin:6px 0 14px;font-size:16px";
    mode.add(new Option("自動：00 の LOOP 優先、OFF なら FIRST FRAME に従う", "auto"));
    mode.add(new Option("I2VA：各画像を最初のフレームに指定", "i2va"));
    mode.add(new Option("Ref2VA：各画像を参照のみに使用", "ref2va"));
    mode.add(new Option("LOOP：各画像を先頭と末尾に指定＋音声ループ", "loop"));
    if (perfect) {
        title.textContent = "04 ループ一括生成";
        help.textContent = "同名の画像と .txt を選択。比較時は同じ画像・本文・Seedで1方式ずつ生成。⑨の周数で完成版だけを保存します。";
        mode.replaceChildren(new Option("自動：04の方式に従う", "auto"),
            new Option("A：AV Bridge", "bridge"), new Option("B：Circular Padding", "circular"),
            new Option("C：Circular Time", "time"),
            new Option("比較：B → C（2本）", "compare_bc"),
            new Option("比較：A → B → C（3本）", "compare_abc"),
            new Option("比較：A → B（2本）", "compare"));
    }
    modeLabel.append(mode);
    const add = el("input"); add.type = "file"; add.multiple = true; add.accept = ".png,.jpg,.jpeg,.webp,.txt";
    const list = el("div"), start = el("button", "登録した順に生成"), close = el("button", "閉じる");
    const status = el("pre"); status.style.whiteSpace = "pre-wrap";
    const last = el("button", "直近の一括生成の進捗");
    const jobs = [];
    let timer, busy = false;
    const setLocked = on => {
        busy = on; add.disabled = start.disabled = mode.disabled = on;
        for (const j of jobs) j.prompt.disabled = j.remove.disabled = on;
    };
    close.onclick = () => dialog.close();
    add.onchange = async () => {
        setLocked(true); last.disabled = true;
        try {
            const pairs = await pairFiles(Array.from(add.files), jobs.map(j => j.file.name));
            for (const {file, text} of pairs) {
                const box = el("section"), name = el("strong", file.name), prompt = el("textarea"), remove = el("button", "外す");
                prompt.rows = 3; prompt.placeholder = "この画像のプロンプト（全文）"; prompt.value = text;
                prompt.style.cssText = "display:block;width:100%;box-sizing:border-box;margin:4px 0 12px";
                const job = {file, prompt, remove};
                remove.onclick = () => { jobs.splice(jobs.indexOf(job), 1); box.remove(); };
                box.append(name, remove, prompt); list.append(box); jobs.push(job);
            }
            status.textContent = pairs.length + "件を追加しました。合計 " + jobs.length + " 件。";
        } catch (err) { status.textContent = err.message; }
        finally { add.value = ""; setLocked(false); last.disabled = false; }
    };
    const observe = async id => {
        clearTimeout(timer);
        const state = await json("/foxhunter/batch/" + id);
        const modeName = {i2va:"I2VA", ref2va:"Ref2VA", loop:"LOOP", bridge:"04 A", circular:"04 B", time:"04 C",
                          compare:"04 A → B", compare_bc:"04 B → C", compare_abc:"04 A → B → C"}[state.mode];
        status.textContent = (modeName ? modeName + "： " : "") +
            (state.running ? "Pod受付済み。タブは閉じても構いません。\n" : "一括処理終了\n") +
            state.rows.map((r, i) => (i+1) + ". " + r.label + "　" + r.state + "　" + r.detail).join("\n");
        if (state.running) {
            setLocked(true);
            timer = setTimeout(() => observe(state.id).catch(err => {
                status.textContent += "\n進捗を取得できません。再送せず「直近の一括生成の進捗」で確認：" + err.message;
            }), 2500);
        } else setLocked(false);
    };
    last.onclick = async () => {
        const wasBusy = busy;
        last.disabled = true; setLocked(true);
        try { await observe("current"); }
        catch (e) { status.textContent = e.message; setLocked(wasBusy); }
        finally { last.disabled = false; }
    };
    start.onclick = async () => {
        if (busy) return;
        if (!jobs.length || jobs.length > 100 || jobs.some(j => !j.prompt.value.trim())) {
            status.textContent = "画像1〜100枚と、それぞれのプロンプトを入力してください。"; return;
        }
        setLocked(true); last.disabled = true;
        let submitted = false;
        try {
            const {output: graph, workflow} = await app.graphToPrompt();
            if (perfect !== (graph["3"]?.class_type === "FoxHunterLoopMethod")) {
                throw new Error("ワークフローを切り替えた場合は一括登録を開き直してください。");
            }
            if (!perfect && (!graph["133:129"] || !graph["135:26"] || !graph["604"])) {
                throw new Error("FoxHunterの Preview #2 と Final Upscale Pass をON、Single PassをOFFにしてください。");
            }
            // A bypassed settings node can disappear entirely from the API prompt.
            const panel = workflow?.nodes?.find(n => n.type === "FoxHunterMosaicSettings");
            if (panel && (graph[panel.id]?.class_type !== panel.type || !graph[panel.id].inputs?.mode)) {
                throw new Error("モザイク設定を確認してください。無効にする場合はバイパスではなく OFF を選んでください。");
            }
            let selected = mode.value;
            if (!perfect && selected === "auto") {
                // Virtual links may hide either control in the API export.
                const loop = workflow?.nodes?.find(n => String(n.id) === "630" && n.type === "FoxHunterLoopToggle");
                const active = graph["630"]?.class_type === "FoxHunterLoopToggle"
                    ? graph["630"].inputs.enabled : loop?.mode === 0 && loop.widgets_values?.[0];
                const guide = workflow?.nodes?.find(n => String(n.id) === "272" && n.type === "MiniMaxH3AddGuide");
                if (active === true) selected = "loop";
                else if (!active && guide?.mode != null) selected = guide.mode === 0 ? "i2va" : "ref2va";
            }
            const rows = [];
            for (const job of jobs) {
                status.textContent = "画像を登録中 " + (rows.length+1) + " / " + jobs.length;
                const body = new FormData();
                body.append("image", job.file, job.file.name);
                body.append("subfolder", "foxhunter_batch/" + crypto.randomUUID());
                const saved = await json("/upload/image", {method:"POST", body});
                rows.push({image:[saved.subfolder, saved.name].filter(Boolean).join("/"),
                           label:job.file.name, prompt:job.prompt.value.trim()});
            }
            const {id} = await json("/foxhunter/batch", {method:"POST", headers:{"Content-Type":"application/json"},
                                                         body:JSON.stringify({rows, graph, mode:selected})});
            submitted = true;
            list.replaceChildren(); jobs.length = 0;
            status.textContent = "Podで開始しました。このタブは閉じても構いません。";
            last.disabled = false;
            await observe(id);
        } catch (e) {
            status.textContent = e.message + "\n通信が途切れた場合は、再登録前に「直近の一括生成の進捗」で確認してください。";
            if (!submitted) setLocked(false);
            last.disabled = false;
        }
    };
    const attention = el("p");
    attention.className = "fox-seed-attention";
    const mosaic = el("p");
    mosaic.className = "fox-mosaic";
    dialog.append(title, help, attention, mosaic, modeLabel, add, list, start, last, close, status);
    document.body.append(dialog); showBatch();
}

app.registerExtension({
    name:"FoxHunter.Sample2Batch",
    setup() {
        if (document.getElementById("fox-batch-open")) return;
        const launch = el("button", "画像を一括登録");
        launch.id = "fox-batch-open";
        launch.style.cssText = "position:fixed;right:12px;bottom:calc(12px + env(safe-area-inset-bottom));z-index:90;padding:10px 14px;border-radius:10px;color:white;background:#384759";
        if (!window.matchMedia("(pointer: coarse)").matches) launch.style.bottom = "76px";
        launch.onclick = openBatch;
        document.body.append(launch);
    },
    commands:[{id:"foxhunter.sample2Batch", label, function:openBatch}],
    menuCommands:[{path:["FoxHunter"], commands:["foxhunter.sample2Batch"]}],
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3PromptIDE") return;
        const previous = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function(canvas, options) {
            const ret = previous?.apply(this, arguments);
            options.unshift({content: label, callback: openBatch});
            return ret;
        };
    }
});
