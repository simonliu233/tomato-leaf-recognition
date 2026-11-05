"use strict";
const $ = (id) => document.getElementById(id);
const element = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
let selectedFile = null, previewURL = null, ready = false, busy = false, lastResult = null, selectionVersion = 0;
const percent = (value) => typeof value === "number" ? `${(value * 100).toFixed(2)}%` : "—";
const scoreText = (value) => `${(value * 100).toFixed(2)}%`;

function syncControls() {
  $("submit").disabled = !ready || !selectedFile || busy;
  $("clear").disabled = busy;
  $("file-input").disabled = busy;
  $("dropzone").setAttribute("aria-disabled", String(busy));
  $("dropzone").tabIndex = busy ? -1 : 0;
  document.querySelectorAll(".sample-button").forEach((button) => { button.disabled = busy; });
  document.body.classList.toggle("busy", busy);
}

function badge(text, state = "") {
  $("result-badge").textContent = text;
  $("result-badge").className = `badge ${state}`;
}

const initialContent = $("result-content").firstElementChild.cloneNode(true);
function resetResult() {
  lastResult = null;
  $("result-content").replaceChildren(initialContent.cloneNode(true));
  badge("等待分析");
}

function message(title, text, kind = "failed") {
  const box = element("div", "result-empty result-message");
  box.append(element("div", "message-icon", "!"), element("h3", "", title), element("p", "", text));
  $("result-content").replaceChildren(box);
  badge(kind === "rejected" ? "未通過輸入檢查" : "暫時無法分析", kind);
}

function showFileError(text) {
  $("file-error").textContent = text;
  $("file-error").hidden = !text;
}

async function selectFile(file) {
  if (busy || !file) return;
  const version = ++selectionVersion;
  showFileError("");
  if (!file.size || file.size > 10 * 1024 * 1024) {
    showFileError("請選擇大小不超過 10 MB 的圖片。");
    return;
  }
  if (file.type && !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showFileError("請選擇 JPG、PNG 或 WebP 格式的圖片。");
    return;
  }
  const url = URL.createObjectURL(file);
  const probe = new Image();
  try {
    probe.src = url;
    await probe.decode();
  } catch {
    URL.revokeObjectURL(url);
    showFileError("圖片無法預覽，請選擇完整有效的圖片檔案。");
    return;
  }
  if (busy || version !== selectionVersion) { URL.revokeObjectURL(url); return; }
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = url;
  selectedFile = file;
  $("preview").src = url;
  $("preview").hidden = false;
  $("upload-empty").hidden = true;
  $("replace-hint").hidden = false;
  $("clear").hidden = false;
  $("filename").textContent = file.name;
  $("filesize").textContent = `${probe.naturalWidth} × ${probe.naturalHeight} · ${(file.size / 1024).toFixed(0)} KB`;
  resetResult();
  syncControls();
}

function clearFile() {
  if (busy) return;
  selectionVersion++;
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  selectedFile = null;
  $("preview").removeAttribute("src");
  $("preview").hidden = true;
  $("upload-empty").hidden = false;
  $("replace-hint").hidden = true;
  $("clear").hidden = true;
  $("file-input").value = "";
  $("filename").textContent = "建議使用清晰、單片葉片的近照";
  $("filesize").textContent = "";
  showFileError("");
  resetResult();
  badge("等待圖片");
  syncControls();
}

function rankRow(prediction, index) {
  const row = element("div", "rank-row");
  row.append(element("span", "rank-number", String(index + 1).padStart(2, "0")),
    element("span", "rank-name", prediction.title), element("span", "rank-value", scoreText(prediction.score)));
  const track = element("div", "rank-track"), bar = element("div", "rank-bar");
  bar.style.width = `${Math.max(0, Math.min(100, prediction.score * 100))}%`;
  track.append(bar);
  row.append(track);
  return row;
}

function showPrediction(data) {
  updateModel(data.model);
  lastResult = { ...data, filename: selectedFile.name, created_at: new Date().toISOString() };
  if (data.status === "rejected") {
    message("請換一張葉片照片", data.message, "rejected");
    return;
  }
  const best = data.predictions[0], content = $("result-content");
  content.replaceChildren();
  const top = element("div", "prediction-top"), ring = element("div", "score-ring");
  ring.style.setProperty("--score", String(best.score * 100));
  const number = element("span", "", (best.score * 100).toFixed(1));
  number.append(element("small", "", "%"));
  ring.append(number);
  ring.setAttribute("aria-label", `最高類別模型分數 ${scoreText(best.score)}`);
  const title = element("div");
  title.append(element("p", "prediction-label", best.healthy ? "模型最傾向的類別" : "模型預測的可能病害"),
    element("h3", "", best.title), element("p", "english", best.english));
  top.append(ring, title);
  const uncertain = best.score < .7 || (best.score - data.predictions[1].score < .15);
  const note = uncertain ? "候選類別的分數較接近，模型無法給出清楚的傾向。請嘗試更清晰的近照，並審慎解讀結果。"
    : best.healthy ? "在這個模型支援的類別中，影像與健康葉片類別最相近；這不代表已排除所有病害。"
    : "在這個模型支援的類別中，影像與此病害類別最相近。下方可比較其他候選結果。";
  const heading = element("div", "rank-heading");
  heading.append(element("span", "", "候選分類 TOP 3"), element("span", "", "模型分數"));
  content.append(top, element("p", "prediction-note", note), heading);
  data.predictions.slice(0, 3).forEach((p, i) => content.append(rankRow(p, i)));
  if (data.predictions.length > 3) {
    const details = element("details", "all-scores");
    details.append(element("summary", "", `查看全部 ${data.predictions.length} 個類別`));
    data.predictions.slice(3).forEach((p, i) => details.append(rankRow(p, i + 3)));
    content.append(details);
  }
  const meta = element("div", "result-meta");
  meta.append(element("span", "", "✓ 已通過番茄葉片檢查"),
    element("span", "", `${data.model.name} · ${data.elapsed_ms} ms`));
  const download = element("button", "download", "↓ 下載本次分析紀錄（JSON）");
  download.addEventListener("click", downloadResult);
  content.append(meta, download);
  badge(uncertain ? "結果需審慎解讀" : "分析完成", "complete");
}

function downloadResult() {
  if (!lastResult) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" }));
  const link = element("a");
  link.href = url;
  link.download = `leaflab-${Date.now()}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function analyze() {
  if (busy || !ready || !selectedFile) return;
  busy = true;
  syncControls();
  showFileError("");
  lastResult = null;
  $("submit-label").textContent = "正在分析葉片…";
  badge("正在分析");
  const loading = element("div", "result-empty");
  loading.append(element("div", "loading-spinner"), element("h3", "", "正在讀取葉片訊號"),
    element("p", "", "先進行番茄葉片輸入檢查，再執行病害分類。"));
  $("result-content").replaceChildren(loading);
  const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 120000);
  try {
    const response = await fetch("/api/predict", { method: "POST", body: selectedFile,
      headers: { "Content-Type": selectedFile.type || "application/octet-stream" }, signal: controller.signal });
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || "分析失敗，請稍後再試。");
    showPrediction(data);
  } catch (error) {
    message("這次分析未能完成", error.name === "AbortError" ? "分析逾時，請確認本機服務仍在執行後重試。" : error.message);
  } finally {
    clearTimeout(timeout);
    busy = false;
    $("submit-label").textContent = "開始分析";
    syncControls();
  }
}

function updateModel(model) {
  $("architecture").textContent = model.architecture === "resnet18" ? "ResNet18" : model.architecture.toUpperCase();
  $("class-count").textContent = `${model.classes.length} 個分類 · ${model.device.toUpperCase()} 推論`;
  $("metric-f1").textContent = percent(model.validation_macro_f1);
  $("metric-recall").textContent = percent(model.validation_macro_recall);
  $("metric-combined").textContent = percent(model.validation_selection_score);
  $("recall-note").textContent = model.validation_macro_recall === null ? "當前權重未記錄" : "各類別召回率平均";
  $("combined-note").textContent = model.validation_selection_score === null ? "當前權重未記錄" : "兩項各佔 50%";
  $("checkpoint-name").textContent = `${model.name} · ${model.selection_mode === "latest" ? "自動載入最新權重" : "固定指定權重"}`;
  $("checkpoint-updated").textContent = model.checkpoint_updated_at
    ? `權重更新：${new Date(model.checkpoint_updated_at).toLocaleString("zh-HK", {timeZone: "Asia/Hong_Kong", hour12: false})}（香港時間）` : "";
  $("model-description").textContent = `${model.image_size ?? "—"} × ${model.image_size ?? "—"} 像素 · ${model.representation === "grayscale" ? "灰階" : "彩色"}影像。使用權重內的類別順序、縮放與正規化設定，直接執行真實模型推論。`;
  $("supported-count").textContent = `（${model.classes.length}）`;
  $("supported-classes").replaceChildren(...model.classes.map((p) => element("span", "", p.title)));
}

async function loadStatus() {
  $("retry").hidden = true;
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("無法取得模型狀態");
    const data = await response.json(), model = data.model;
    ready = data.ready;
    $("connection-text").textContent = ready ? "本機模型已就緒" : "模型尚未就緒";
    $("status-dot").className = `dot ${ready ? "" : "error"}`;
    updateModel(model);
    $("examples").replaceChildren();
    data.examples.forEach((example) => {
      const button = element("button", "sample-button"), img = element("img");
      img.src = example.url;
      img.alt = `${example.title}測試集範例`;
      button.append(img, element("span", "", example.title));
      button.addEventListener("click", async () => {
        if (busy) return;
        button.disabled = true;
        try {
          const sample = await fetch(example.url);
          if (!sample.ok) throw new Error("範例讀取失敗，請嘗試上傳自己的圖片。");
          await selectFile(new File([await sample.blob()], `sample-${example.id}.jpg`, { type: "image/jpeg" }));
        } catch (error) { showFileError(error.message); }
        finally { syncControls(); }
      });
      $("examples").append(button);
    });
    if (!data.examples.length) $("examples").append(element("p", "muted", "本機未找到測試集範例，可直接上傳圖片。"));
    if (!ready) { message("模型尚未就緒", data.message); $("retry").hidden = false; }
    else resetResult();
  } catch {
    ready = false;
    $("connection-text").textContent = "本機服務未連線";
    $("status-dot").className = "dot error";
    $("retry").hidden = false;
    $("examples").replaceChildren(element("p", "muted", "連線後即可使用範例圖片。"));
    message("請先啟動本機服務", "請執行項目中的 start_demo.cmd，待模型載入後按右上角「重新連線」。");
  }
  syncControls();
}

$("dropzone").addEventListener("click", () => { if (!busy) $("file-input").click(); });
$("dropzone").addEventListener("keydown", (event) => {
  if (["Enter", " "].includes(event.key) && !busy) { event.preventDefault(); $("file-input").click(); }
});
$("file-input").addEventListener("change", (event) => {
  selectFile(event.target.files[0]);
  event.target.value = "";
});
for (const name of ["dragenter", "dragover"]) $("dropzone").addEventListener(name, (event) => {
  event.preventDefault();
  if (!busy) $("dropzone").classList.add("dragover");
});
for (const name of ["dragleave", "drop"]) $("dropzone").addEventListener(name, (event) => {
  event.preventDefault();
  $("dropzone").classList.remove("dragover");
});
$("dropzone").addEventListener("drop", (event) => { if (!busy) selectFile(event.dataTransfer.files[0]); });
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
$("clear").addEventListener("click", clearFile);
$("submit").addEventListener("click", analyze);
$("retry").addEventListener("click", loadStatus);
loadStatus();
