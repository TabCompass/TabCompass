// Progress counts units of work. Only the final score rows represent model outcomes.
const evaluationOutcomes = (() => {
  const names = {
    ok: ["成功", "Successful"],
    timeout: ["超时", "Timed out"],
    unsupported: ["不支持", "Unsupported"],
    error: ["运行错误", "Runtime errors"],
  };
  const label = key => tr(...names[key]);
  const status = row => Object.hasOwn(names, row.status) ? row.status : "error";
  const reports = new WeakMap();
  function summary(payload) {
    if (!payload?.scores?.length) return null;
    if (reports.has(payload.scores)) return reports.get(payload.scores);
    // Keep only short diagnostics for a failed run when the previous results stay on screen.
    const issues = new Map();
    if (payload.folds?.length > 1) {
      for (const fold of payload.folds) {
        for (const row of fold.scores || []) {
          if (row.status === "ok") continue;
          if (!issues.has(row.model)) issues.set(row.model, []);
          issues.get(row.model).push({fold:fold.fold, status:status(row), message:row.message});
        }
      }
    }
    const scores = payload.scores.map(row => ({
      model:row.model, status:status(row), message:row.message, seconds:row.seconds,
      reused:row.reused, splits:row.n_folds, completed:row.successful_folds,
      issues:issues.get(row.model) || [],
    }));
    const report = {task:payload.task, scores};
    reports.set(payload.scores, report);
    return report;
  }

  function reason(message, key) {
    if (message?.trim()) return diagnostic(message);
    if (key === "timeout") return tr("超过模型运行时限。", "The model exceeded its time limit.");
    if (key === "unsupported") return tr("不支持本次评估设置。", "These evaluation settings are unsupported.");
    return tr("本次评估未记录具体原因。", "No further details were recorded.");
  }

  function modelItem(row, task) {
    const item = el("li"), details = el("div");
    const meta = [];
    if (row.reused) meta.push(tr("已复用", "Reused"));
    if (row.splits > 1 && Number.isInteger(row.completed))
      meta.push(tr("成功 " + row.completed + " / " + row.splits + " 轮",
        row.completed + " / " + row.splits + " splits successful"));
    if (Number.isFinite(row.seconds)) meta.push(row.seconds.toFixed(2) + tr(" 秒", " s"));
    item.append(el("strong", modelName(row.model, task)), details);
    if (meta.length) details.append(el("small", meta.join(" · ")));
    if (row.issues.length) {
      for (const issue of row.issues) {
        const line = el("p");
        const state = issue.status === "error" ? tr("运行错误", "Runtime error") : label(issue.status);
        line.append(el("b", tr("第 " + issue.fold + " 轮", "Split " + issue.fold) +
          " · " + state), " — ", reason(issue.message, issue.status));
        details.append(line);
      }
      // Aggregation itself can fail even when some members completed individual splits.
      if (row.message && !row.issues.some(i => i.status === row.status && row.message.includes(i.message)))
        details.append(el("p", diagnostic(row.message)));
    } else if (row.status !== "ok" || row.message) {
      details.append(el("p", reason(row.message, row.status)));
    }
    return item;
  }

  const mounted = new WeakMap();
  function render(box, report) {
    const previous = mounted.get(box);
    if (previous?.report === report && previous?.language === lang) return;
    box.replaceChildren();
    box.hidden = !report;
    if (!report) {
      box.onkeydown = null;
      mounted.delete(box);
      return;
    }
    const state = {report, language:lang, selected:previous?.report === report ? previous.selected : null};
    mounted.set(box, state);
    const choices = el("div", undefined, "outcome-choices");
    const list = el("ul", undefined, "outcome-list");
    list.id = box.id + "List";
    list.tabIndex = 0;
    const n = report.scores.length;
    const title = tr("共 " + n + " 个模型", n === 1 ? "1 model" : n + " models");
    box.setAttribute("aria-label", tr("模型评估状态", "Model evaluation status"));
    choices.append(el("strong", title));
    function select(key) {
      state.selected = key;
      list.hidden = !key;
      list.replaceChildren();
      for (const btn of choices.querySelectorAll("button")) {
        const active = btn.dataset.status === key;
        btn.setAttribute("aria-expanded", String(active));
        if (active) list.setAttribute("aria-labelledby", btn.id);
      }
      if (key) {
        for (const row of report.scores)
          if (row.status === key) list.append(modelItem(row, report.task));
      }
    }
    for (const key of Object.keys(names)) {
      const count = report.scores.filter(row => row.status === key).length;
      const btn = el("button");
      btn.id = box.id + "-" + key;
      btn.type = "button";
      btn.dataset.status = key;
      btn.disabled = !count;
      btn.setAttribute("aria-controls", list.id);
      btn.append(label(key) + " ", el("b", String(count)));
      btn.onclick = () => select(state.selected === key ? null : key);
      choices.append(btn);
    }
    box.onkeydown = event => {
      if (event.key === "Escape" && state.selected) {
        choices.querySelector('[aria-expanded="true"]').focus();
        select(null);
      }
    };
    box.append(choices, list);
    select(state.selected);
  }
  function sync(progress, payload) {
    const active = !$("evaluationProgress").hidden && progress?.report;
    render($("runOutcomes"), active || null);
    render($("resultOutcomes"), active ? null : summary(payload));
  }
  return {summary, sync};
})();
