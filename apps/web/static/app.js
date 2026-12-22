"use strict";

// el: 页面启动时集中缓存的 DOM 节点，脚本通过它们读取状态和更新界面。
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
// state: 页面唯一状态源；界面只根据这里的状态渲染，不在 DOM 中保存业务真值。
// 阶段流转：loading → idle → ready → predicting → success | error。
const state = {
  // phase: 当前页面阶段，决定按钮可用性、结果区和加载文案。
  phase: "loading",
  // runs: 后端 /api/bootstrap 返回的可用运行数组，每项含 run_id、模型名和验证指标。
  runs: [],
  // upload: 后端下发的上传限制对象 { accept: string[], max_bytes: number }。
  upload: null,
  // file: 当前选中的 File 对象；重置或读取失败后为空。
  file: null,
  // previewUrl: 当前图片预览的 Object URL；替换或重置前必须 revoke 释放。
  previewUrl: null,
  // result: 最近一次成功的预测响应；失败、换图或重置时清空。
  result: null,
  // error: 当前需展示给用户的错误文本；无错误时为 null。
  error: null,
  // requestSeq: 请求序号，用于识别并丢弃已被后来声明作废的旧响应。
  requestSeq: 0,
  // controller: 当前预测请求的 AbortController；新请求或重置时会中止旧请求。
  controller: null,
};

// UserError 表示可由提示直接展示给用户的业务/校验错误，区别于网络或程序异常。
class UserError extends Error {}

/**
 * 读取当前下拉框选中的运行 ID。
 * @returns {string} run_id；尚未选择时返回空字符串。
 */
function selectedRunId() {
  return el.runSelect.value || "";
}

/**
 * 把字节数格式化为带单位的可读文本。
 * @param {number} bytes 文件大小（字节）。
 * @returns {string} B、KiB 或 MiB 文本；非法数值返回“未知大小”。
 */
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

/**
 * 把 0–1 的置信度转成保留两位小数的百分比文本。
 * @param {number} value 0 到 1 之间的数值。
 * @returns {string} 例如 "92.35%"。
 */
function formatPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

/**
 * 格式化运行验证指标；缺省或非法值显示“未记录”。
 * @param {unknown} value 待显示的指标值。
 * @returns {string} 百分比文本或“未记录”。
 */
function formatMetric(value) {
  return typeof value === "number" && Number.isFinite(value) ? formatPercent(value) : "未记录";
}

// 置信度区间决定指示灯颜色：<60% 红，60–85% 黄，≥85% 绿。
/**
 * 将模型置信度映射为前端样式级别（仅用于展示提示，不代表准确率）。
 * @param {number} value 模型返回的 0–1 置信度。
 * @returns {"high"|"mid"|"low"} 对应绿色、黄色或红色指示灯样式。
 */
function confidenceLevel(value) {
  if (value >= 0.85) {
    return "high";
  }
  if (value >= 0.6) {
    return "mid";
  }
  return "low";
}

/**
 * 把后端模型标识转换为界面显示名称。
 * @param {string} name 模型名，如 "resnet18"、"vgg11"。
 * @returns {string} 展示名称；未知模型原样返回，空值显示“未记录”。
 */
function displayModel(name) {
  if (name === "vgg11") {
    return "VGG11";
  }
  if (name === "resnet18") {
    return "ResNet18";
  }
  return name || "未记录";
}

/**
 * 用当前可用运行重绘模型下拉框，并默认选中第一个。
 * 无可用运行时插入禁用的占位选项，防止提交空模型 ID。
 */
function renderRunOptions() {
  // 清空旧选项，随后按 state.runs 顺序重建。
  el.runSelect.textContent = "";
  if (!state.runs.length) {
    // option: 无运行时的占位项，value 为空，避免触发 /api/predict。
    const option = document.createElement("option");
    option.textContent = "没有可用运行";
    option.value = "";
    el.runSelect.append(option);
    return;
  }
  // run: 单个可用运行的元数据；顺序与下拉项顺序一致。
  for (const run of state.runs) {
    const option = document.createElement("option");
    option.value = run.run_id;
    // epoch: 最佳轮次的展示文案；后端未记录时使用说明性占位文字。
    const epoch = Number.isInteger(run.best_epoch) ? `最佳第 ${run.best_epoch} 轮` : "最佳轮次未记录";
    option.textContent = `${displayModel(run.model_name)} · ${run.run_id} · ${epoch}`;
    el.runSelect.append(option);
  }
  el.runSelect.value = state.runs[0].run_id;
}

/**
 * 根据 state.error 更新顶部错误提示条；无错误时隐藏。
 */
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
/**
 * 渲染测试集标准答案对照区；后端未返回有效 ground_truth 时隐藏整块。
 * @param {object|null} result 成功预测响应。
 */
function renderGroundTruth(result) {
  // truth: 服务端返回的标准标签对象；无对照时为 null。
  const truth = result ? result.ground_truth : null;
  // valid: 防御性校验对照对象的必需字段，字段不完整时不展示。
  const valid = truth && Number.isInteger(truth.class_id)
    && typeof truth.class_name === "string";
  el.groundTruth.hidden = !valid;
  if (!valid) {
    return;
  }
  // matched: 标准类别与模型预测类别是否一致，只影响对照区文字和样式。
  const matched = truth.class_id === result.class_id;
  el.groundTruth.dataset.verdict = matched ? "match" : "mismatch";
  el.groundTruthVerdict.textContent = matched ? "与预测一致" : "与预测不一致";
  el.groundTruthId.textContent = String(truth.class_id);
  el.groundTruthName.textContent = truth.class_name;
  el.groundTruthSource.textContent = typeof truth.relative_path === "string" && truth.relative_path
    ? `标准标签来自测试集清单 · ${truth.relative_path}`
    : "标准标签来自测试集清单";
}

/**
 * 根据当前阶段渲染结果区：成功时显示预测详情，其他阶段显示对应空状态提示。
 */
function renderResult() {
  if (state.phase === "success" && state.result) {
    // result: 成功预测响应；run: 在下拉列表中查找同 run_id 的元数据以显示验证指标。
    const result = state.result;
    const run = state.runs.find((item) => item.run_id === result.run_id) || {};
    el.resultEmpty.hidden = true;
    el.resultSuccess.hidden = false;
    el.resultClassId.textContent = String(result.class_id);
    el.resultClassName.textContent = result.class_name;
    el.resultConfidence.textContent = formatPercent(result.confidence);
    // 置信度条宽度限制在 0%–100%，并通过 data-level 切换颜色状态。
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

  // 非成功状态隐藏成功详情和标准答案，只显示与当前阶段匹配的空状态说明。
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

/**
 * 统一渲染所有依赖状态的控件、错误条和结果区。
 * 不直接修改业务状态，确保任何 UI 变化都由同一处规则驱动。
 */
function render() {
  // controlsReady: 页面已取得运行列表和上传配置后，模型/文件控件才允许交互。
  const controlsReady = Boolean(state.upload) && state.runs.length > 0;
  // canPredict: 当前阶段可发起推理，且已选择运行和图片；预测中会再单独禁用按钮。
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

/**
 * 在浏览器端预校验待上传图片，减少无效请求。
 * @param {File} file 用户选择或拖放的文件。
 * @returns {string|null} 校验失败时返回中文提示，合法时返回 null。
 */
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
  // allowed: 后端接受的 MIME 列表；type 为浏览器识别的文件 MIME，extensionOk 为扩展名兜底判断。
  const allowed = Array.isArray(state.upload.accept) ? state.upload.accept : [];
  const type = (file.type || "").toLowerCase();
  const extensionOk = /\.(png|jpe?g)$/i.test(file.name);
  // 有 MIME 时按 MIME 严格判断；MIME 为空（部分系统）时才回退到扩展名。
  if (type ? !allowed.includes(type) : !extensionOk) {
    return "仅支持 PNG 或 JPEG 图片。";
  }
  return null;
}

/**
 * 递增请求序号并中止正在进行的预测请求，使旧请求的响应不再能覆盖新状态。
 */
function invalidateRequest() {
  state.requestSeq += 1;
  if (state.controller) {
    state.controller.abort();
    state.controller = null;
  }
}

/**
 * 接收并应用一个新文件：校验、生成预览、清空旧结果并进入 ready 阶段。
 * @param {File} file 新选择的图片文件。
 */
function acceptFile(file) {
  // problem: 预校验错误；有问题时只更新错误提示，不改动文件或当前结果。
  const problem = validateFile(file);
  if (problem) {
    state.error = problem;
    render();
    return;
  }
  // 先作废旧请求，避免上一张图片的迟到响应写入本次结果。
  invalidateRequest();
  state.file = file;
  state.result = null;
  state.error = null;
  state.phase = "ready";
  // 释放上一张预览的 Object URL，避免浏览器内存泄漏；随后为新文件创建预览 URL。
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

/**
 * 把当前运行和图片以 multipart/form-data 提交到 /api/predict。
 * 使用请求序号与 AbortController 防止旧响应覆盖新选择；无文件或阶段不允许时直接返回。
 */
async function predict() {
  if (!["ready", "success", "error"].includes(state.phase) || !state.file) {
    return;
  }
  // runId/file: 固定本次请求使用的运行与文件；之后即使界面变化也不会混用。
  const runId = selectedRunId();
  if (!runId) {
    return;
  }
  const file = state.file;
  // 作废此前请求并取得新的 sequence 与独立 AbortController。
  invalidateRequest();
  const sequence = state.requestSeq;
  const controller = new AbortController();
  state.controller = controller;
  state.phase = "predicting";
  state.error = null;
  render();

  // form: 携带 run_id 和图片文件的表单体，字段名与 FastAPI 接口参数一致。
  const form = new FormData();
  form.append("run_id", runId);
  form.append("file", file, file.name);
  try {
    // response: 服务端 HTTP 响应；payload 尽量按 JSON 解析，失败则为 null。
    const response = await fetch("/api/predict", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    const payload = await response.json().catch(() => null);
    // 若等待期间发出了更新请求，则直接丢弃本次结果。
    if (sequence !== state.requestSeq) {
      return;
    }
    if (!response.ok) {
      // 错误响应统一从 payload.error.message 取用户文案，缺失时回退到 HTTP 状态码。
      const message = payload && payload.error && typeof payload.error.message === "string"
        ? payload.error.message
        : `请求失败（HTTP ${response.status}）`;
      throw new UserError(message);
    }
    // 防御性检查成功响应是否包含预测必需字段，避免残缺 JSON 破坏结果区。
    if (!payload || typeof payload.class_id !== "number" || typeof payload.class_name !== "string"
        || typeof payload.confidence !== "number") {
      throw new UserError("服务端返回了无法识别的结果。");
    }
    state.result = payload;
    state.phase = "success";
    state.error = null;
  } catch (error) {
    // 主动中止或已过期请求不展示错误；只有当前最新请求的异常才进入 error 阶段。
    if (error.name === "AbortError" || sequence !== state.requestSeq) {
      return;
    }
    state.result = null;
    state.phase = "error";
    state.error = error instanceof UserError
      ? error.message
      : "网络请求失败，请确认本地服务仍在运行后重试。";
  } finally {
    // 只有最新请求负责释放 controller 并触发最终渲染；过期请求不碰当前状态。
    if (sequence === state.requestSeq) {
      state.controller = null;
      render();
    }
  }
}

/**
 * 重置页面：中止请求、清空文件/结果/错误、释放预览 URL 并恢复 idle 阶段。
 */
function reset() {
  invalidateRequest();
  state.file = null;
  state.result = null;
  state.error = null;
  state.phase = "idle";
  state.controller = null;
  el.fileInput.value = "";
  // 有预览 URL 时先 revoke，再移除 img 的 src 属性恢复空状态。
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

/**
 * 页面启动时请求 /api/bootstrap，取得可用运行列表和上传限制并初始化 UI。
 * 初始化失败时保持无运行状态并显示可重试的错误提示。
 */
async function bootstrap() {
  render();
  try {
    // response: 初始化接口响应；payload 为其 JSON 数据。
    const response = await fetch("/api/bootstrap", { headers: { Accept: "application/json" } });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    // 校验 payload 的最外层结构和上传配置，避免异常数据导致后续脚本报错。
    if (!payload || !Array.isArray(payload.models) || !payload.upload
        || !Array.isArray(payload.upload.accept) || !Number.isFinite(payload.upload.max_bytes)) {
      throw new Error("bootstrap payload invalid");
    }
    // 过滤掉没有非空 run_id 的坏项；把上传限制应用到 input accept 和提示文案。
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
    // 初始化失败时保持无运行列表，按钮由 render() 统一禁用。
    state.phase = "error";
    state.error = "页面初始化失败，请确认本地服务已启动后刷新重试。";
  }
  render();
}

// 文件选择框变化：取第一个文件交给 acceptFile；未选择文件时不改变当前状态。
el.fileInput.addEventListener("change", () => {
  // file: 浏览器文件列表中的首项，可能为 undefined。
  const file = el.fileInput.files && el.fileInput.files[0];
  if (file) {
    acceptFile(file);
  }
});

// 运行下拉框变化：作废旧响应，清空旧预测与错误；已选图片时回到 ready，否则 idle。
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

// 拖入与拖过：阻止浏览器默认打开文件行为，并在控件可用时显示拖放高亮。
for (const name of ["dragenter", "dragover"]) {
  // name 依次为 "dragenter"/"dragover"；event 为对应拖放事件。
  el.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    if (!el.fileInput.disabled) {
      el.dropzone.classList.add("dragging");
    }
  });
}

// 拖离与拖放结束：移除拖放高亮样式。
for (const name of ["dragleave", "dragend"]) {
  el.dropzone.addEventListener(name, () => {
    el.dropzone.classList.remove("dragging");
  });
}

// 放置文件：只接受第一张，交给与文件选择相同的校验和预览流程。
el.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  el.dropzone.classList.remove("dragging");
  if (el.fileInput.disabled) {
    return;
  }
  // files: 拖放事件携带的文件列表；不存在时保持当前状态不变。
  const files = event.dataTransfer ? event.dataTransfer.files : null;
  if (files && files.length) {
    // 多文件拖放固定取第一张，避免一次请求处理多张图片。
    acceptFile(files[0]);
  }
});

// 键盘操作：在拖放区按 Enter 或空格时模拟点击文件选择框，保证可访问性。
el.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    if (!el.fileInput.disabled) {
      el.fileInput.click();
    }
  }
});

// 阻止浏览器在页面任意位置拖放文件时跳转到本地文件路径。
document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => event.preventDefault());

// 绑定预测、重新预测和重置按钮；两个预测按钮共用同一个 predict 处理函数。
el.predictButton.addEventListener("click", predict);
el.repredictButton.addEventListener("click", predict);
el.resetButton.addEventListener("click", reset);

// 页面脚本加载后立即拉取初始化数据并渲染初始状态。
bootstrap();
