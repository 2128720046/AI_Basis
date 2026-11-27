"use strict";

const el = {
  runSelect: document.getElementById("run-select"),
  fileInput: document.getElementById("file-input"),
  dropzone: document.getElementById("dropzone"),
  uploadHint: document.getElementById("upload-hint"),
  fileMeta: document.getElementById("file-meta"),
  preview: document.getElementById("preview"),
  predictButton: document.getElementById("predict-button"),
  repredictButton: document.getElementById("repredict-button"),
  resetButton: document.getElementById("reset-button"),
  alert: document.getElementById("alert"),
  result: document.getElementById("result"),
  resultEmpty: document.getElementById("result-empty"),
  resultEmptyText: document.getElementById("result-empty-text"),
  resultSuccess: document.getElementById("result-success"),
  resultClassId: document.getElementById("result-class-id"),
  resultClassName: document.getElementById("result-class-name"),
  resultConfidence: document.getElementById("result-confidence"),
  confidenceBlock: document.getElementById("confidence-block"),
  confidenceFill: document.getElementById("confidence-fill"),
  groundTruth: document.getElementById("ground-truth"),
  groundTruthVerdict: document.getElementById("ground-truth-verdict"),
  groundTruthId: document.getElementById("ground-truth-id"),
  groundTruthName: document.getElementById("ground-truth-name"),
  groundTruthSource: document.getElementById("ground-truth-source"),
  resultRunId: document.getElementById("result-run-id"),
  resultModel: document.getElementById("result-model"),
  resultEpoch: document.getElementById("result-epoch"),
  resultAccuracy: document.getElementById("result-accuracy"),
  resultF1: document.getElementById("result-f1"),
};

// 单一页面状态：loading → idle → ready → predicting → success | error。
const state = {
  phase: "loading",
  runs: [],
  upload: null,
  file: null,
  previewUrl: null,
  result: null,
  error: null,
  requestSeq: 0,
  controller: null,
};

class UserError extends Error {}

function selectedRunId() {
  return el.runSelect.value || "";
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "未知大小";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${(bytes / 1024 / 1024).toFixed(1)} MiB`;
}

function formatPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function formatMetric(value) {
  return typeof value === "number" && Number.isFinite(value) ? formatPercent(value) : "未记录";
}

// 置信度区间决定指示灯颜色：<60% 红，60–85% 黄，≥85% 绿。
function confidenceLevel(value) {
  if (value >= 0.85) {
    return "high";
  }
  if (value >= 0.6) {
    return "mid";
  }
  return "low";
}

function displayModel(name) {
  if (name === "vgg11") {
    return "VGG11";
  }
  if (name === "resnet18") {
    return "ResNet18";
  }
  return name || "未记录";
}

function renderRunOptions() {
  el.runSelect.textContent = "";
  if (!state.runs.length) {
    const option = document.createElement("option");
    option.textContent = "没有可用运行";
    option.value = "";
    el.runSelect.append(option);
    return;
  }
  for (const run of state.runs) {
    const option = document.createElement("option");
    option.value = run.run_id;
    const epoch = Number.isInteger(run.best_epoch) ? `最佳第 ${run.best_epoch} 轮` : "最佳轮次未记录";
    option.textContent = `${displayModel(run.model_name)} · ${run.run_id} · ${epoch}`;
    el.runSelect.append(option);
  }
  el.runSelect.value = state.runs[0].run_id;
}

function renderAlert() {
  if (state.error) {
    el.alert.textContent = `错误：${state.error}`;
    el.alert.hidden = false;
  } else {
    el.alert.textContent = "";
    el.alert.hidden = true;
  }
}

// 文件名命中测试集清单时，展示标准标签并对照本次预测。
function renderGroundTruth(result) {
  const truth = result ? result.ground_truth : null;
  const valid = truth && Number.isInteger(truth.class_id)
    && typeof truth.class_name === "string";
  el.groundTruth.hidden = !valid;
  if (!valid) {
    return;
  }
  const matched = truth.class_id === result.class_id;
  el.groundTruth.dataset.verdict = matched ? "match" : "mismatch";
  el.groundTruthVerdict.textContent = matched ? "与预测一致" : "与预测不一致";
  el.groundTruthId.textContent = String(truth.class_id);
  el.groundTruthName.textContent = truth.class_name;
  el.groundTruthSource.textContent = typeof truth.relative_path === "string" && truth.relative_path
    ? `标准标签来自测试集清单 · ${truth.relative_path}`
    : "标准标签来自测试集清单";
}

function renderResult() {
  if (state.phase === "success" && state.result) {
    const result = state.result;
    const run = state.runs.find((item) => item.run_id === result.run_id) || {};
    el.resultEmpty.hidden = true;
    el.resultSuccess.hidden = false;
    el.resultClassId.textContent = String(result.class_id);
    el.resultClassName.textContent = result.class_name;
    el.resultConfidence.textContent = formatPercent(result.confidence);
    el.confidenceFill.style.width = `${Math.min(1, Math.max(0, result.confidence)) * 100}%`;
    el.confidenceBlock.dataset.level = confidenceLevel(result.confidence);
    el.resultRunId.textContent = result.run_id;
    el.resultModel.textContent = displayModel(result.model_name || run.model_name);
    el.resultEpoch.textContent = Number.isInteger(run.best_epoch) ? `第 ${run.best_epoch} 轮` : "未记录";
    el.resultAccuracy.textContent = formatMetric(run.val_accuracy);
    el.resultF1.textContent = formatMetric(run.val_macro_f1);
    renderGroundTruth(result);
    return;
  }

  el.resultSuccess.hidden = true;
  el.groundTruth.hidden = true;
  el.resultEmpty.hidden = false;
  if (state.phase === "loading") {
    el.resultEmptyText.textContent = "正在加载运行列表…";
  } else if (state.phase === "predicting") {
    el.resultEmptyText.textContent = "预测中…";
  } else if (state.phase === "error") {
    el.resultEmptyText.textContent = "本次未得到结果，请根据左侧提示处理后重试。";
  } else if (state.phase === "ready") {
    el.resultEmptyText.textContent = "图片已就绪，点击播放键开始预测。";
  } else {
    el.resultEmptyText.textContent = "选择运行和图片后开始预测。";
  }
}

function render() {
  const controlsReady = Boolean(state.upload) && state.runs.length > 0;
  const canPredict = ["ready", "success", "error"].includes(state.phase)
    && Boolean(selectedRunId()) && Boolean(state.file);
  el.runSelect.disabled = state.phase === "loading" || !controlsReady;
  el.fileInput.disabled = state.phase === "loading" || !controlsReady;
  el.dropzone.classList.toggle("disabled", el.fileInput.disabled);
  el.dropzone.setAttribute("aria-disabled", String(el.fileInput.disabled));
  el.predictButton.disabled = !canPredict || state.phase === "predicting";
  el.repredictButton.disabled = !canPredict || state.phase === "predicting";
  el.resetButton.disabled = !(state.phase === "predicting" || state.file || state.result || state.error);
  el.result.setAttribute("aria-busy", String(state.phase === "predicting"));
  renderAlert();
  renderResult();
}

function validateFile(file) {
  if (!(file instanceof File)) {
    return "未获取到有效文件，请重新选择。";
  }
  if (!state.upload) {
    return "页面尚未就绪，请稍后重试。";
  }
  if (file.size === 0) {
    return "图片为空，请重新选择。";
  }
  if (file.size > state.upload.max_bytes) {
    return `图片大小超过 ${formatBytes(state.upload.max_bytes)} 限制。`;
  }
  const allowed = Array.isArray(state.upload.accept) ? state.upload.accept : [];
  const type = (file.type || "").toLowerCase();
  const extensionOk = /\.(png|jpe?g)$/i.test(file.name);
  if (type ? !allowed.includes(type) : !extensionOk) {
    return "仅支持 PNG 或 JPEG 图片。";
  }
  return null;
}

function invalidateRequest() {
  state.requestSeq += 1;
  if (state.controller) {
    state.controller.abort();
    state.controller = null;
  }
}

function acceptFile(file) {
  const problem = validateFile(file);
  if (problem) {
    state.error = problem;
    render();
    return;
  }
  invalidateRequest();
  state.file = file;
  state.result = null;
  state.error = null;
  state.phase = "ready";
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.previewUrl = URL.createObjectURL(file);
  el.preview.src = state.previewUrl;
  el.preview.alt = `已选图片预览：${file.name}`;
  el.dropzone.classList.add("has-file");
  el.fileMeta.hidden = false;
  el.fileMeta.textContent = `${file.name} · ${formatBytes(file.size)}`;
  render();
}

async function predict() {
  if (!["ready", "success", "error"].includes(state.phase) || !state.file) {
    return;
  }
  const runId = selectedRunId();
  if (!runId) {
    return;
  }
  const file = state.file;
  invalidateRequest();
  const sequence = state.requestSeq;
  const controller = new AbortController();
  state.controller = controller;
  state.phase = "predicting";
  state.error = null;
  render();

  const form = new FormData();
  form.append("run_id", runId);
  form.append("file", file, file.name);
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    const payload = await response.json().catch(() => null);
    if (sequence !== state.requestSeq) {
      return;
    }
    if (!response.ok) {
      const message = payload && payload.error && typeof payload.error.message === "string"
        ? payload.error.message
        : `请求失败（HTTP ${response.status}）`;
      throw new UserError(message);
    }
    if (!payload || typeof payload.class_id !== "number" || typeof payload.class_name !== "string"
        || typeof payload.confidence !== "number") {
      throw new UserError("服务端返回了无法识别的结果。");
    }
    state.result = payload;
    state.phase = "success";
    state.error = null;
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.requestSeq) {
      return;
    }
    state.result = null;
    state.phase = "error";
    state.error = error instanceof UserError
      ? error.message
      : "网络请求失败，请确认本地服务仍在运行后重试。";
  } finally {
    if (sequence === state.requestSeq) {
      state.controller = null;
      render();
    }
  }
}

function reset() {
  invalidateRequest();
  state.file = null;
  state.result = null;
  state.error = null;
  state.phase = "idle";
  state.controller = null;
  el.fileInput.value = "";
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
  el.preview.removeAttribute("src");
  el.preview.alt = "已选图片预览";
  el.dropzone.classList.remove("has-file");
  el.fileMeta.hidden = true;
  el.fileMeta.textContent = "";
  render();
}

async function bootstrap() {
  render();
  try {
    const response = await fetch("/api/bootstrap", { headers: { Accept: "application/json" } });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    if (!payload || !Array.isArray(payload.models) || !payload.upload
        || !Array.isArray(payload.upload.accept) || !Number.isFinite(payload.upload.max_bytes)) {
      throw new Error("bootstrap payload invalid");
    }
    state.runs = payload.models.filter(
      (run) => run && typeof run.run_id === "string" && run.run_id
    );
    state.upload = payload.upload;
    el.fileInput.accept = payload.upload.accept.join(",");
    el.uploadHint.textContent = `支持 PNG / JPEG，单个文件最大 ${formatBytes(payload.upload.max_bytes)}`;
    renderRunOptions();
    state.error = null;
    state.phase = "idle";
  } catch (error) {
    state.phase = "error";
    state.error = "页面初始化失败，请确认本地服务已启动后刷新重试。";
  }
  render();
}

el.fileInput.addEventListener("change", () => {
  const file = el.fileInput.files && el.fileInput.files[0];
  if (file) {
    acceptFile(file);
  }
});

el.runSelect.addEventListener("change", () => {
  if (!state.runs.length) {
    return;
  }
  invalidateRequest();
  state.result = null;
  state.error = null;
  state.phase = state.file ? "ready" : "idle";
  render();
});

for (const name of ["dragenter", "dragover"]) {
  el.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    if (!el.fileInput.disabled) {
      el.dropzone.classList.add("dragging");
    }
  });
}

for (const name of ["dragleave", "dragend"]) {
  el.dropzone.addEventListener(name, () => {
    el.dropzone.classList.remove("dragging");
  });
}

el.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  el.dropzone.classList.remove("dragging");
  if (el.fileInput.disabled) {
    return;
  }
  const files = event.dataTransfer ? event.dataTransfer.files : null;
  if (files && files.length) {
    // 多文件拖放固定取第一张，避免一次请求处理多张图片。
    acceptFile(files[0]);
  }
});

el.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    if (!el.fileInput.disabled) {
      el.fileInput.click();
    }
  }
});

document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => event.preventDefault());

el.predictButton.addEventListener("click", predict);
el.repredictButton.addEventListener("click", predict);
el.resetButton.addEventListener("click", reset);

bootstrap();
