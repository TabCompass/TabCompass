"use strict";

function appendNetworkCheck(parent, model, device, task = "both") {
  const box = el("div", undefined, "network-check");
  const results = el("div");
  results.setAttribute("role","status");
  const button = action(tr("检查下载连接", "Check download access"), async () => {
    if (button.disabled) return;
    button.disabled = true;
    const body = new FormData();
    body.set("model",model);
    body.set("task",typeof task === "function" ? task() : task);
    body.set("device",device || "auto");
    results.textContent = tr("正在检查发布方服务器…", "Checking publisher endpoints…");
    try {
      const result = await api("/models/network",body);
      const roles = {
        index:tr("软件包索引","Package index"),
        packages:tr("安装文件服务器","Package file host"),
        torch:"PyTorch",
        implementation:tr("辅助代码","Support code"),
        both:tr("共用权重","Shared weights"),
        classification:tr("分类文件","Classification file"),
        regression:tr("回归文件","Regression file")
      };
      const status = {
        ok:tr("可访问","Reachable"), redirect:tr("下载跳转","Redirect"),
        access:tr("请核对访问权限","Check access"), proxy:tr("代理需登录","Proxy sign-in"),
        tls:tr("安全连接失败","TLS error"), limited:tr("请求受限","Rate limited"),
        timeout:tr("连接超时","Timed out"), unreachable:tr("连接失败","Unreachable"),
        http_error:tr("请核对来源","Check source"),head_unsupported:tr("不支持此检查","Check unsupported")
      };
      results.replaceChildren();
      const list = el("ul");
      const addNote = value => results.append(el("small",value));
      for (const row of result.checks) {
        const item = el("li");
        const label = el("span",roles[row.kind]);
        label.append(el("small",row.host));
        item.append(label,el("strong",status[row.status]+(row.http?" · "+row.http:""),
          ["ok","redirect"].includes(row.status)?"":"check-warning"));
        list.append(item);
      }
      results.append(list);
      if (result.proxy_configured) addNote(tr("检测到代理配置。此结果不能证明可以直连。",
        "A proxy is configured. This check cannot establish direct access."));
      if (result.custom_index) addNote(tr("安装工具可能另配了镜像。此处只检查官方来源。","Your installer may use a custom index. Only official sources were checked."));
      addNote(tr("只检查代表性地址的响应头。跳转后能否下载完整文件仍取决于网络和账户权限。",
        "Only representative response headers were checked. File transfers after a redirect still depend on network and account access."));
      if (result.checks.some(r => ["access","proxy"].includes(r.status)))
        addNote(tr("请先核对发布方的登录和条款要求，以及所在机构的代理设置。","Check publisher sign-in, terms and your organization’s proxy settings."));
      if (result.checks.some(r => ["timeout","tls","unreachable"].includes(r.status)))
        addNote(tr("请核对网络、代理或证书，或从获准的网络获取官方文件再导入。","Check network, proxy and certificate settings, or import official files obtained on an authorized network."));
    } catch (error) {
      results.textContent = diagnostic(error.message);
    } finally { button.disabled = false; }
  });
  button.title = tr("匿名检查官方地址，不下载权重，不上传数据。", "Check public endpoints anonymously. No weight download or data upload.");
  box.append(button,results);
  parent.append(box);
}

function appendPolicy(parent, access) {
  if (!access) return;
  const text = tr(access.zh,access.en);
  parent.append(el("p",text,["manual","gated"].includes(access.mode) ? "access-policy restricted" : "access-policy"));
  if (access.encoder) appendLink(parent, tr("文本编码器及许可 ↗", "Text encoder and license ↗"), access.encoder);
}

// A preview never schedules work. A confirmed plan is one job in the existing queue.
let setupPreviewId = 0;
async function showModelPlan(card, device, origin, forFineTune = false) {
  const dialog = $("setupDialog"), box = $("setupBody"), id = ++setupPreviewId;
  $("closeSetup").onclick = () => dialog.close();
  $("setupTitle").textContent = card.name;
  box.replaceChildren(el("p", tr("正在检查本机文件…", "Checking local files…")));
  if (!dialog.open) dialog.showModal();
  try {
    const params = new URLSearchParams({model:card.id, device});
    if (forFineTune) params.set("task", origin);
    const plan = await api("/models/plan?" + params);
    const showFiles = plan.separate_weights || forFineTune;
    if (!dialog.open || id !== setupPreviewId) return;
    box.replaceChildren();
    if (forFineTune) {
      box.append(el("p", tr("这里仅准备原版模型和依赖。验证通过后，请回到上传区域导入自己的微调权重。",
        "Set up the original release and dependencies here. After verification, return to the import panel for your fine-tuned weights.")));
      if (plan.packages?.length) box.append(el("small", tr("运行依赖 · ", "Runtime dependencies · ") + plan.packages.join(", ")));
    }
    const checks = new Map();
    const picks = new Map(), panels = new Map();
    const taskFiles = item => plan.files.filter(f => f.tasks.includes(item.task));
    const missing = item => taskFiles(item).filter(f => !f.cached && !picks.has(f));
    const total = el("div", undefined, "storage-total");
    total.setAttribute("aria-live","polite");
    const guidance = el("p");
    const confirm = action("", install, "primary");
    confirm.id = "confirmSetup";
    if (plan.tasks.length > 1) {
      box.append(el("p", tr("默认同时准备分类与回归。如只需要一项，可取消另一项。", 
        "Both tasks are selected by default. Uncheck either task to set up just one.")));
    }
    for (const item of plan.tasks) {
      const row = el("label",undefined,"plan-task");
      const input = el("input");
      input.type = "checkbox";
      input.value = item.task;
      input.checked = item.ready || !item.requirement;
      input.disabled = !!item.requirement || plan.tasks.length === 1;
      input.onchange = update;
      checks.set(item.task,input);
      const note = item.ready ? tr("已就绪，直接复用","Ready to reuse") :
        item.requirement || (showFiles && !missing(item).length ?
          tr("已检测到本地权重","Local weights found") : tr("待准备","To set up"));
      row.append(input, el("strong", taskName(item.task)), el("small", item.device.toUpperCase() + " · " + note));
      box.append(row);
      if (showFiles && !item.ready && !item.requirement) {
        const panel = el("div",undefined,"task-files");
        panels.set(item.task,panel);
        box.append(panel);
        for (const file of taskFiles(item)) {
          const line = el("div",undefined,"task-file");
          const caption = el("small",file.name + (file.size ? " · " + storageBytes(file.size) : ""));
          line.append(caption);
          if (file.cached) {
            line.append(el("span",tr("校验通过","Verified"),"cache-confirmed"));
          } else {
            const pick = filePicker([file],tr("选择文件","Choose file"));
            pick.querySelector("input").setAttribute("aria-label",taskName(item.task) + " · " + file.name);
            line.append(pick);
          }
          panel.append(line);
        }
        if (!plan.access?.manual) appendReleaseLinks(panel,taskFiles(item).filter(f=>!f.cached));
      }
    }
    function filePicker(files, label) {
      const picker = el("div",undefined,"pick-local");
      const input = el("input");
      input.type = "file";
      input.hidden = true;
      input.multiple = files.length > 1;
      const trigger = action(label, () => input.click(),"small-button");
      const status = el("small");
      status.setAttribute("role","status");
      input.onchange = () => {
        const chosen = Array.from(input.files);
        input.value = "";
        if (!chosen.length) return;
        const mapping = files.map(file => [file,chosen.filter(f =>
          files.length === 1 || f.name === file.name.split("/").pop())]);
        if (mapping.some(([file,hits]) => hits.length !== 1 || !hits[0].size ||
            (file.size && hits[0].size !== file.size)) || chosen.length !== files.length) {
          status.textContent = tr("请核对文件名、数量和大小。","Check file names, count and sizes.");
          return;
        }
        for (const [file,[f]] of mapping) picks.set(file,f);
        status.textContent = "";
        update();
      };
      picker.append(input,trigger,status);
      if (files.length === 1) {
        files[0].renderPick = () => {
          const f = picks.get(files[0]);
          trigger.textContent = f ? tr("改选","Replace") : label;
          picked.textContent = f ? tr("已选 ","Selected ") + f.name : "";
          clear.hidden = !f;
        };
        const picked = el("small",undefined,"cache-confirmed");
        const clear = action(tr("清除","Clear"), () => {picks.delete(files[0]);status.textContent="";update();});
        picker.append(clear,picked);
      }
      return picker;
    }
    if (plan.separate_weights) {
      const files = plan.files.filter(f => !f.cached);
      if (files.length > 1 && new Set(files.map(f=>f.name.split("/").pop())).size === files.length) {
        const picker = filePicker(files,tr("一次选择所有文件","Choose all files together"));
        picker.classList.add("pick-both");
        box.append(picker);
      }
    }
    box.append(total, guidance);
    const links = el("div", undefined, "actions");
    const sources = new Set();
    for (const item of plan.tasks) {
      if (!item.source || sources.has(item.source)) continue;
      sources.add(item.source);
      const title = plan.tasks.every(t => t.source === item.source) ? "" : taskName(item.task) + " · ";
      appendLink(links,title + tr("发布方页面 ↗","Publisher ↗"),item.source);
    }
    const termsTitle = plan.implementation ? plan.implementation + tr(" 实现许可 ↗"," implementation license ↗") :
      tr("使用条款 ↗","Terms of use ↗");
    const distinctTerms = new Set(plan.tasks.map(item => item.terms).filter(Boolean));
    if (distinctTerms.size > 1) {
      for (const item of plan.tasks) appendLink(links, taskName(item.task) + " · " + termsTitle, item.terms);
    } else appendLink(links, termsTitle, plan.terms);
    if (plan.install_hint) {
      box.append(el("p", tr(plan.install_hint_zh || "若 macOS 提示缺少 libomp，请在终端运行 brew install libomp，然后重试。", plan.install_hint),
        plan.openmp === "found" ? "muted" : "weight-warning"));
    }
    appendPolicy(box,plan.access);
    if (links.childElementCount) box.append(links);
    if (plan.packages.length || plan.files.length) {
      appendNetworkCheck(box,card.id,device,() => selected().length === 1 ? selected()[0].task : "both");
    }
    if (!plan.access?.manual || showFiles || !plan.manual) box.append(confirm);
    function selected() {
      return plan.tasks.filter(item => checks.get(item.task).checked);
    }
    function update() {
      const active = selected();
      for (const [task,panel] of panels) panel.hidden = !checks.get(task).checked;
      for (const f of plan.files) f.renderPick?.();
      const combined = box.querySelector(".pick-both");
      if (combined) combined.hidden = active.length < 2 || picks.size > 0;
      const needed = plan.files.filter(f => !f.cached && !picks.has(f) && active.some(t => f.tasks.includes(t.task)));
      const incomplete = active.some(item => {
        const left = missing(item);
        return left.length && (plan.access?.manual || taskFiles(item).some(f => picks.has(f)));
      });
      const known = needed.every(f => f.size);
      const value = known ? storageBytes(needed.reduce((n,f)=>n+f.size,0)) : tr("大小未知","Unknown");
      total.hidden = !plan.files.length;
      total.replaceChildren(el("span",plan.access?.manual ? tr("需自行获取的权重","Weights to obtain manually") :
        tr("预计新增权重下载量","Estimated weights to download")),el("strong",value));
      const shared = active.length > 1 && plan.shared_files ? tr("两个任务共用的文件只下载一次。","Shared files download once. ") : "";
      guidance.textContent = shared + tr("已就绪的任务会跳过。依赖和辅助文件另计，首次安装可能需要数 GB 空间。",
        "Ready tasks are skipped. Dependencies and support files may require several GB on first use.");
      if (incomplete) guidance.textContent = tr("请选择所需的官方文件，或取消勾选暂不配置的任务。",
        "Choose the required publisher files or uncheck the task to skip it.");
      setIdleAvailability(confirm, incomplete || active.every(item => item.ready) || pendingSetup(card.id));
      confirm.textContent = !active.length ? tr("请选择任务","Select a task") :
        active.every(item => item.ready) ? tr("已就绪","Already set up") :
        active.length > 1 ? tr("准备分类和回归","Set up both tasks") :
        tr("仅准备","Set up ") + taskName(active[0].task) + tr(""," only");
    }
    function install() {
      if (confirm.disabled || busy || pendingSetup(card.id)) return;
      const tasks = selected().map(t => t.task);
      const body = new FormData();
      body.set("model",card.id);
      body.set("device",device);
      body.set("task",tasks.length > 1 ? "both" : tasks[0]);
      dialog.close();
      if (selected().some(item => taskFiles(item).some(f => picks.has(f)))) {
        // One user confirmation. Keep the per-task upload limits and checks even
        // when the classifier and regressor use exactly the same file names.
        const targets = selected();
        return queueSetup(card,tasks.includes(origin) ? origin : tasks[0],device,async job => {
          const ready = [], errors = [];
          let actual;
          for (const [index,item] of targets.entries()) {
            if (item.ready) {ready.push(item.task);continue;}
            const feedback = event => setupUpdate(job, {...event, task:item.task, total:tasks.length,
              completed:index + (event.type === "prepared" ? 1 : 0)});
            feedback({type:"prepare", phase:taskFiles(item).some(f => picks.has(f)) ? "importing" : "checking"});
            const body = new FormData();
            body.set("model",card.id);
            body.set("device",device);
            for (const f of taskFiles(item)) if (picks.has(f))
              body.append("weights",picks.get(f),f.name.split("/").pop());
            try {
              let state;
              if (body.has("weights")) {
                state = await streamResult("/prepare/"+item.task+"?model="+encodeURIComponent(card.id),body,feedback);
              } else {
                body.set("task",item.task);
                state = await streamResult("/models/setup/stream",body,feedback);
              }
              if (!state.ready) throw Error(state.message || tr("验证失败","Verification failed"));
              ready.push(item.task);
              actual = state.device;
            } catch(e) { errors.push(taskName(item.task) + " · " + e.message); }
          }
          return {ready:ready.length === tasks.length,ready_tasks:ready,device:actual,message:errors.join("\n")};
        },tasks);
      }
      return queueSetup(card,tasks.includes(origin) ? origin : tasks[0],device,job =>
        streamResult("/models/setup/stream", body, event => setupUpdate(job, event)), tasks);
    }
    update();
  } catch (e) {
    if (dialog.open && id === setupPreviewId) box.replaceChildren(el("p", diagnostic(e.message)));
  }
}
