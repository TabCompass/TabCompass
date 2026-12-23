"use strict";

const jobFields = {
  bootstrap: "wildBoot", confidence: "inferenceConfidence",
  device: "inferenceDevice", seed: "inferenceSeed", timeout_seconds: "inferenceLimit",
};
const jobStates = {
  queued: ["排队中", "Queued"], running: ["运行中", "Running"], cancelling: ["正在取消", "Cancelling"],
  cancelled: ["已取消", "Cancelled"], completed: ["已完成", "Completed"], failed: ["失败", "Failed"],
  timeout: ["已超时", "Timed out"], partial: ["部分完成", "Partially completed"],
};
let jobRows = [], pollTimer, pollVersion = 0, pendingSubmission = false;
let viewVersion = 0, expectedJob = null;
const dismissedJobs = new Set();
try {
  for (const id of JSON.parse(sessionStorage.getItem("tabbench-dismissed-jobs") || "[]")) dismissedJobs.add(id);
} catch {}
const hasJobResult = job => ["completed", "partial"].includes(job.state);
const jobFinished = job => ["completed", "partial", "failed", "cancelled", "timeout"].includes(job.state);
function saveJobNotifications() {
  try { sessionStorage.setItem("tabbench-dismissed-jobs", JSON.stringify([...dismissedJobs].slice(-200))); } catch {}
  renderJobs();
}

function leaveJobView() {
  viewVersion++;
  expectedJob = null;
}

const jobCards = new Map();
let peekKey, sampledAt = 0;

function jobFailureText(job) {
  // Older servers also join per-model failures with a vertical bar.
  const requested = job.settings;
  const issue = job.error || job.archive_error;
  if (!job.error) return diagnostic(issue);
  return issue.split(/ \| (?=[\w.-]+ \(n=\d+\):)/).map(part => {
    const match = /^([\w.-]+) \(n=(\d+)\):\s*([\s\S]*)$/.exec(part);
    const reason = match ? match[3] : part;
    const context = match ? cuqModelName(match[1]) + " · " +
      (isConformal(requested) ? tr("训练样本量 ", "Training size ") : tr("上下文样本量 ", "Context size ")) + match[2] : "";
    let message = (/[^\s'".:]/.test(reason) && diagnostic(reason)) || tr("模型未返回详细原因。请用 CPU 单独运行该模型，并检查回归环境。",
      "No details returned. Try this model alone on CPU and check its regression setup.");
    if (/reached the [\d.]+ s limit|time limit expired|time budget/i.test(reason)) {
      message = tr("本组超过 " + requested.timeout_seconds + " 秒时限。请延长每组时限" +
        (isConformal(requested) ? "或减少训练样本量。" : "或减少重抽样次数 B。"), message);
    } else if (/MPS|Metal command buffer/i.test(reason) && !/CPU retry failed/i.test(reason)) {
      message += tr(" 请在推理设备中选择 CPU 后重试。", " Set Device to CPU and retry.");
    }
    return [message, context].filter(Boolean).join("\n");
  }).join("\n\n");
}

function jobInfo(job) {
  const s = job.settings;
  const names = cuqList(s.model).map(cuqModelName);
  const sizes = cuqList(s.context_size);
  const title = job.source ? studies.sourceName(job.source) :
    s.scenario || tr("历史结果", "Saved result");
  const group = names.length === 1 ? names[0] : tr(names.length + " 个模型", names.length + " models");
  const chosen = s.query_rows && (s.query_rows.length <= 3 ?
    tr("指定行 ", "Rows ") + s.query_rows.join(", ") :
    tr("指定 " + s.query_rows.length + " 行", s.query_rows.length + " selected rows"));
  const details = [intervalName(s), title, job.source && s.target, chosen, "n = " + sizes.join(", "),
    isConformal(s) ? tr("校准 ", "Calibration ") + (job.calibration_rows ?? s.calibration_size) : "B = " + s.bootstrap,
    s.scenario !== "real" && "R = " + s.repetitions, Math.round(s.confidence * 100) + "%"].filter(Boolean);
  const settings = [names.join(" / "), ...details,
    tr("种子 ", "Seed ") + s.seed, s.model === "kernel" ? "CPU" : s.device.toUpperCase(),
    s.timeout_seconds + (names.length * sizes.length > 1 ? tr(" 秒/组", " s each") : " s")];
  return {title, group, details: details.join(" · "), settings: settings.join(" · ")};
}

function jobButton(job) {
  const done = hasJobResult(job);
  const label = done ? tr("查看结果", "View results") : tr("取消任务", "Cancel job");
  const button = action(label, async event => {
    event.preventDefault();
    try {
      if (done) await openJob(job, viewVersion);
      else {
        button.disabled = true;
        await api("/inference/jobs/" + job.id + "/cancel", new FormData());
        await pollJobs();
      }
    } catch (e) {
      button.disabled = false;
      message("任务操作失败。", "Job action failed.", e.message);
    }
  }, "job-action" + (done ? " view-result" : ""));
  button.disabled = done && busy;
  return button;
}

function buildJob(row, job, compact) {
  row.replaceChildren();
  row.dataset.state = job.state;
  const info = jobInfo(job);
  const state = el("span", tr(...jobStates[job.state]), "job-state");
  const description = el("span", undefined, "job-info");
  const label = el("strong", info.group, "job-model");
  description.append(label);
  description.title = info.settings;
  if (compact) description.append(el("span", intervalName(job.settings) + " · " + info.title + " · n = " + cuqList(job.settings.context_size).join(", "), "job-source"));
  else description.append(el("small", info.details, "job-source"));
  row.append(state, description);

  const track = el("span", undefined, "job-track");
  if (job.state === "running" || job.state === "cancelling") {
    const bar = el("progress");
    bar.setAttribute("aria-label", info.title + " · " + info.group);
    track.append(bar, el("span", undefined, "job-percent"));
    if (!compact) track.append(el("small", undefined, "job-steps"));
  } else if (!compact) {
    const steps = job.state === "queued" ? tr("等待先前任务完成", "Waiting for earlier jobs") :
      job.completed + " / " + job.total + tr(" 次推理", " model calls");
    const summary = job.state === "partial" ?
      tr(job.succeeded + " 组成功，" + job.failed + " 组失败", job.succeeded + " succeeded, " + job.failed + " failed") : steps;
    track.append(el("small", summary, "job-steps"));
    if (job.interval_reuse) {
      const {runs, reused, skipped} = job.interval_reuse;
      track.append(el("small", tr("本次运行 " + runs + " 组 · 复用 " + reused + " 组",
        runs + " run · " + reused + " reused") + (skipped ? tr(" · 跳过 " + skipped + " 组", " · " + skipped + " skipped") : ""), "job-steps"));
    }
    if (job.retries) track.append(el("small", tr(job.retries + " 组改用 CPU", job.retries + " retried on CPU"), "job-steps"));
  }
  row.append(track, el("span", undefined, "job-time"));
  if (compact) {
    if (hasJobResult(job)) row.append(jobButton(job));
    return;
  }
  const actions = el("span", undefined, "job-actions");
  if (["queued", "running", "completed", "partial"].includes(job.state)) actions.append(jobButton(job));
  if (jobFinished(job)) {
    const dismiss = action("×", () => {
      dismissedJobs.add(job.id);
      saveJobNotifications();
    }, "job-dismiss");
    dismiss.title = tr("关闭此任务通知", "Dismiss this job notification");
    dismiss.setAttribute("aria-label", dismiss.title + " · " + info.title + " · " + info.group);
    actions.append(dismiss);
  }
  row.append(actions);
  const issue = job.error || job.archive_error;
  if (issue) {
    const error = el("details", undefined, "job-error");
    error.append(el("summary", job.error ? tr("查看原因", "Show reason") : tr("保存失败", "Could not save")),
      el("p", jobFailureText(job)));
    row.append(error);
  }
}

function updateJob(row, job) {
  const bar = row.querySelector("progress");
  if (bar) {
    progressMotion.update(bar, row.querySelector(".job-percent"), job.id, job.completed, job.total,
      job.state === "running");
    const steps = row.querySelector(".job-steps"), c = job.current;
    const current = c && tr("第 " + c.index + " / " + c.combinations + " 组", "Run " + c.index + " of " + c.combinations);
    if (steps) steps.textContent = (c ? current + " · " + cuqModelName(c.model) + " · n = " + c.context_size + " · " : "") +
      job.completed + " / " + job.total + tr(" 次推理", " model calls");
    else if (c) {
      row.querySelector(".job-model").textContent = cuqModelName(c.model);
      row.querySelector(".job-source").textContent = current + " · n = " + c.context_size;
    }
  }
  const waiting = job.state === "queued" || (job.state === "cancelled" && !job.elapsed_seconds);
  const seconds = (waiting ? job.queue_seconds : job.elapsed_seconds) || 0;
  const clock = runClock.start(seconds, waiting, !jobFinished(job));
  if (clock.since !== null) clock.since = sampledAt;
  const node = row.querySelector(".job-time");
  runClock.show(node, clock);
  node.title = tr("排队 ", "Queue ") + runClock.duration(job.queue_seconds || 0, job.state !== "queued") +
    " · " + tr("运行 ", "Run ") + runClock.duration(job.elapsed_seconds || 0, jobFinished(job));
}

function renderJobs() {
  const visible = jobRows.filter(job => !dismissedJobs.has(job.id));
  const panel = $("inferenceJobs");
  panel.hidden = !visible.length;
  const dismissed = jobRows.length - visible.length;
  $("jobHistory").hidden = !dismissed;
  $("jobHistory").textContent = tr("查看已关闭的通知", "Show dismissed notifications") + " (" + dismissed + ")";
  const running = visible.filter(j => j.state === "running" || j.state === "cancelling");
  const waiting = visible.filter(j => j.state === "queued").reverse();
  const finished = visible.filter(jobFinished);
  const ordered = [...running, ...waiting, ...finished];
  const total = ordered.length;
  const ids = new Set(ordered.map(j => j.id));
  for (const [id, row] of jobCards) {
    if (!ids.has(id)) { row.remove(); jobCards.delete(id); }
  }
  if (!total) { panel.open = false; $("jobPeek").replaceChildren(); peekKey = null; return; }
  $("jobCounts").textContent = total;
  $("jobOverview").textContent = [
    running.length && tr(running.length + " 个任务运行中", running.length + " running"),
    waiting.length && tr(waiting.length + " 个任务排队中", waiting.length + " queued"),
    finished.length && tr(finished.length + " 个任务已结束", finished.length + " finished")
  ].filter(Boolean).join(" · ");
  const clear = $("closeJobs");
  clear.hidden = !finished.length;
  clear.title = tr("关闭已结束的任务通知", "Dismiss finished job notifications");
  clear.setAttribute("aria-label", clear.title);
  clear.textContent = tr("关闭已结束的任务通知", "Dismiss finished");
  panel.classList.toggle("has-active", !!(running.length + waiting.length));
  const peek = $("jobPeek"), first = ordered[0];
  const key = job => [job.id,job.state,lang,busy].join("/");
  if (peekKey !== key(first)) {
    buildJob(peek, first, true);
    peekKey = key(first);
  }
  updateJob(peek, first);
  // Keep controls and open error details in place as progress events arrive.
  const list = $("jobList");
  ordered.forEach((job,i) => {
    const row = jobCards.get(job.id) || el("div", undefined, "job-row");
    if (row.dataset.key !== key(job)) {
      buildJob(row, job, false);
      row.dataset.job = job.id;
      row.dataset.key = key(job);
      jobCards.set(job.id, row);
    }
    updateJob(row, job);
    if (list.children[i] !== row) list.insertBefore(row, list.children[i] || null);
  });
}

function bindJobNotifications() {
  $("closeJobs").onclick = event => {
    event.preventDefault();
    for (const job of jobRows.filter(jobFinished)) dismissedJobs.add(job.id);
    saveJobNotifications();
  };
  $("jobHistory").onclick = () => {
    dismissedJobs.clear();
    saveJobNotifications();
    $("inferenceJobs").open = true;
    $("inferenceJobs").scrollIntoView({block: "nearest"});
    $("inferenceJobs").querySelector("summary").focus();
  };
}

async function openJob(job, version) {
  const token = ++openJobRequest;
  const payload = await api("/inference/jobs/" + job.id + "/result");
  if (token !== openJobRequest || busy || version !== viewVersion) return;
  restoreInference(job.settings, payload);
}

function applyCuqSettings(settings) {
  if ($("intervalMethod")) {
    $("intervalMethod").value = settings.method || "tabcuq";
    $("calibrationSize").value = settings.calibration_size ?? "";
  }
  for (const [field, id] of Object.entries(jobFields)) {
    if (settings[field] == null) continue;
    $(id).value = settings[field];
  }
  if (settings.scenario === "real") {
    $("cuqQueryMode").value = settings.query_rows ? "manual" : "random";
    $("cuqQueryRows").value = (settings.query_rows || []).join(", ");
    $("cuqQuerySize").value = settings.query_size || 20;
  }
  modelList.restore("inference", cuqList(settings.model).filter(cuqSupports));
  renderChoices();
  $("contextSize").value = cuqList(settings.context_size).join(", ");
}

function restoreInference(settings, payload = null) {
  if (isConformal(settings) && !$("intervalMethod")) {
    message("请重新启动新版 TabCompass 查看预测区间。", "Restart the updated TabCompass to view prediction intervals.");
    return;
  }
  leaveJobView();
  inferenceResult = payload;
  if (payload) payload._settings = settings;
  $("cuqReuse").checked = true;
  $("evaluation").value = "inference";
  // A finished job can be opened while another table is active. Its
  // source row numbers have no meaning in that table.
  if (settings.scenario === "real" && payload?.source?.fingerprint &&
      payload.source.fingerprint !== profile?.fingerprint) {
    if ($("intervalMethod")) $("intervalMethod").value = settings.method || "tabcuq";
    message("当前数据与已保存的结果不同。原行号未应用到当前数据。如需重新运行，请从历史实验恢复设置。",
      "These results use a different table. Its row selection has not been applied. Restore settings from Experiment history to rerun.");
  } else if (settings.scenario === "real") {
    applyCuqSettings(settings);
    // Older jobs can be retried at the new default without changing their archived settings.
    if (settings.timeout_seconds === 60 && payload?.results?.some(r => r.status === "timeout"))
      $("inferenceLimit").value = $("inferenceLimit").defaultValue;
  }
  syncInferenceMode();
  runEnabled();
  showSection("workbench");
  renderCuq(inferenceResult);
  $("inferenceWorkspace").scrollIntoView({block: "nearest"});
}
let openJobRequest = 0;

async function pollJobs() {
  clearTimeout(pollTimer);
  const version = ++pollVersion;
  try {
    const rows = await api("/inference/jobs");
    if (version !== pollVersion) return;
    sampledAt = performance.now();
    jobRows = rows;
    renderJobs();
    if (expectedJob && !pendingSubmission && !rows.some(j => j.id === expectedJob)) expectedJob = null;
    if (expectedJob && rows.some(j => j.id === expectedJob && ["cancelled","failed","timeout"].includes(j.state))) expectedJob = null;
    const finished = rows.find(j => j.id === expectedJob && hasJobResult(j));
    if (finished && !busy && selectedSection === "workbench" && $("evaluation").value === "inference") {
      expectedJob = null;
      await openJob(finished, viewVersion);
    }
  } catch {
    // Preserve the last snapshot and retry when the local service is reachable.
  } finally {
    if (version === pollVersion) {
      const active = expectedJob || jobRows.some(j => ["running", "queued", "cancelling"].includes(j.state));
      pollTimer = setTimeout(pollJobs, active ? 850 : 5000);
    }
  }
}

async function submitInference() {
  if (pendingSubmission || !checkCuqSelection()) return;
  leaveJobView();
  const version = viewVersion;
  pendingSubmission = true;
  runEnabled();
  message();
  try {
    const body = dataForm();
    const plan = intervalReusePlan();
    if (plan && $("cuqReuse").checked) body.set("reuse_experiment", plan.id);
    const job = await api("/inference/jobs", body);
    if (viewVersion === version) expectedJob = job.id;
    await pollJobs();
  } catch (e) {
    message("未能提交后台任务。", "Could not submit the background job.", e.message);
  } finally {
    pendingSubmission = false;
    runEnabled();
  }
}
