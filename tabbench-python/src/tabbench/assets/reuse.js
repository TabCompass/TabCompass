"use strict";

// This is a preview, never an authorization to reuse. The engine checks the
// data, exact row assignments, runtime and model inputs before accepting a hit.
const comparisonReuse = (() => {
  let currentId = null;
  function settings(body) {
    return {
      target: body.get("target"), task: body.get("task"), models: body.getAll("model"),
      seed: Number(body.get("seed")), train_fraction: Number(body.get("fraction")),
      timeout_seconds: Number(body.get("timeout_seconds") || 120), device: body.get("device") || "auto",
      split_mode: body.get("split_mode") || "random", split_column: body.get("split_column") || null,
      tail: body.get("tail") || "high", cutoff: body.get("cutoff") || null,
      n_splits: Number(body.get("n_splits") || 5),
      column_roles: JSON.parse(body.get("column_roles") || "{}"),
      primary_metric: body.get("primary_metric") || null,
      ensemble: body.get("ensemble") === "on",
      stacking: body.get("stacking") === "auto" ? "auto" :
        (body.has("stacking") ? body.getAll("stacking") : false),
      tune: body.get("tune") === "auto" ? "auto" : body.get("tune") === "on"
    };
  }
  function matches(cfg, next) {
    const keys = ["seed","train_fraction","timeout_seconds","device","split_mode","split_column","tail","cutoff","n_splits"];
    if (!keys.every(k => cfg[k] === next[k])) return false;
    const roles = cfg.column_roles || {};
    if (Object.keys(roles).length !== Object.keys(next.column_roles).length ||
        !Object.keys(roles).every(k => roles[k] === next.column_roles[k])) return false;
    return true;
  }
  function compatibleModel(id, cfg, next) {
    if (tunableTrees.has(id) && (cfg.tune !== next.tune ||
        (cfg.tune && cfg.primary_metric !== next.primary_metric))) return false;
    return (result.source.weights?.[id] || null) === (weights[id]?.sha256 || null);
  }
  function render(body) {
    const panel = $("reusePanel"), check = $("reuseResults"), note = $("reuseNote");
    panel.hidden = true;
    if ($("evaluation").value !== "performance") return {};
    const run = $("run").firstElementChild;
    run.textContent = tr("运行评估", "Run comparison");
    if (!profile || !result?.experiment_id || !result._settings ||
        profile.fingerprint !== result.source?.fingerprint || tasks() !== result.task ||
        $("target").value !== result.target || $("dataset").value !== result.source.dataset) return {};
    const cfg = result._settings;
    const next = settings(body || dataForm());
    const successful = new Set(result.scores.filter(s => s.status === "ok").map(s => s.model));
    const prior = next.models.filter(m => cfg.models.includes(m) && successful.has(m));
    const changedCombination = Boolean(cfg.ensemble) !== next.ensemble ||
      JSON.stringify(cfg.stacking || false) !== JSON.stringify(next.stacking);
    if (!prior.length || (!changedCombination && prior.length === next.models.length)) return {};
    if (currentId !== result.experiment_id) {
      check.checked = true;
      currentId = result.experiment_id;
    }
    panel.hidden = false;
    $("reuseIndividual").hidden = true;
    const legacy = !result.reuse && result._savedVersion === "0.15.0";
    const compatible = matches(cfg, next);
    const eligible = compatible ? prior.filter(id => compatibleModel(id, cfg, next)) : [];
    const old = eligible.filter(id => legacy || result.reuse?.available?.includes(id));
    const count = next.models.length - old.length;
    check.disabled = !old.length;
    $("reuseChoice").hidden = check.disabled;
    if (check.disabled) {
      note.textContent = eligible.length ?
        tr("之前的预测缓存不完整，本次将重新运行所选模型。", "Saved predictions are incomplete. All selected models will run again.") :
        tr("数据划分或模型设置已改变，本次将重新运行所选模型。", "The split or model settings changed. All selected models will run again.");
      return {};
    }
    $("reuseLabel").textContent = tr("复用 " + old.length + " 个模型的结果",
      "Reuse results for " + old.length + (old.length === 1 ? " model" : " models"));
    if (!check.checked) {
      note.textContent = tr("将重新评估全部 " + next.models.length + " 个模型。",
        "All " + next.models.length + " selected models will run again.");
      return {};
    }
    const groups = selectedStacks(next.models);
    const stacked = stackCandidates(old).filter(id => groups.includes("all") || groups.includes(categoryOf(id)));
    const missing = stacked.filter(id => !result.reuse?.oof_available?.includes(id));
    const legacyGroup = legacy ? old : old.filter(id => result.reuse?.summaries?.includes(id));
    const blocked = legacyGroup.some(id => $("ensemble").checked || stacked.includes(id));
    const added = next.models.filter(m => !cfg.models.includes(m)).length;
    if (!count) run.textContent = tr("更新模型比较", "Update comparison");
    else if (added === count) run.textContent = tr("评估新增的 " + count + " 个模型",
      "Evaluate " + count + (count === 1 ? " new model" : " new models"));
    else run.textContent = tr("评估剩余 " + count + " 个模型", "Run " + count +
      (count === 1 ? " remaining model" : " remaining models"));
    if (blocked) {
      note.textContent = tr("旧记录仅保留了最终预测。可只比较单个模型，或取消复用后重新计算组合。",
        "The saved run has final predictions only. Compare individual models or turn off reuse to refit combinations.");
    } else if (missing.length) {
      note.textContent = tr("堆叠还需为 " + missing.length + " 个已有模型补算训练集内的折外预测。",
        "Stacking also needs out-of-fold predictions for " + missing.length + (missing.length === 1 ? " earlier model." : " earlier models."));
    } else if (groups.length || $("ensemble").checked) {
      note.textContent = tr("组合结果会按这次选择的成员更新。", "Combinations update with the selected members.");
    } else {
      note.textContent = tr("保留上次实验，另存本次比较。", "This comparison is saved separately.");
    }
    if (!blocked && old.length < prior.length) {
      const n = prior.length - old.length;
      note.textContent = tr("另有 " + n + " 个原模型的设置已变或缓存不完整，将一并重算。 ",
        n + (n === 1 ? " earlier model needs" : " earlier models need") + " a new fit after a setting change or cache miss. ") + note.textContent;
    }
    $("reuseIndividual").hidden = !blocked && !missing.length;
    return {blocked, id: result.experiment_id, models:old};
  }
  function report(payload) {
    const reuse = payload.reuse;
    if (!reuse) return;
    if (reuse.requested) {
      const rows = payload.scores.filter(s => !["aggregation", "stacking"].includes(s.fit_mode));
      const count = rows.length - reuse.models.length;
      const parts = [tr("复用 " + reuse.models.length + " 个模型", reuse.models.length + " reused")];
      if (count > 0) parts.push(tr("本次评估 " + count + " 个模型", count + " evaluated this time"));
      if (reuse.crossfits) parts.push(tr("复用 " + reuse.crossfits + " 组折外预测", reuse.crossfits + " sets of out-of-fold predictions reused"));
      $("summary").append(el("br"), parts.join(" · "));
      $("notices").append(el("small", tr("复用的模型保留原始耗时。", "Reused models retain their original times."), "meta"));
    }
    if (reuse.limited) $("notices").append(el("small", tr(
      "部分预测未缓存。完整评估结果仍可查看。","Some predictions were not cached. All evaluation results remain available."), "meta"));
  }
  return {settings, render, report};
})();
