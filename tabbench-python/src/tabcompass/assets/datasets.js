"use strict";

// Headers in source files may differ in case or include padding. Never guess
// between ambiguous target columns, or silently fall back to the last field.
function datasetImportPlan(entry, columns) {
  const key = value => String(value).trim().toLowerCase();
  const targetKey = key(entry?.target || "");
  const matches = columns.filter(column => targetKey && key(column) === targetKey);
  const target = matches.length === 1 ? matches[0] : "";
  const drop = new Set((entry?.drop_cols || "").split(",").map(key).filter(Boolean));
  const excluded = columns.filter(column => column !== target && drop.has(key(column)));
  return {target, excluded};
}

const renderDatasetCards = (() => {
  // Keep the specific subject in each description, grouped into eight browsable domains.
  const domains = new Map();
  for (const [key, names] of Object.entries({
    health: "临床研究 临床诊断 临床细胞学 临床皮肤 临床肾病 临床肿瘤 临床心脏病 临床肝病 临床检验 临床内分泌 临床神经 兽医临床 临床淋巴",
    nature: "植物学 环境监测 食品化学 植物生理 生态学 海洋生物 遥感地理 农业形态 真菌分类 植物病理 林业气象 森林生态",
    engineering: "工业实验 土木材料 建筑仿真 船舶物理 能源工程 控制工程 电力能源 智能建筑 建筑经济 工业制造",
    business: "金融风控 银行营销 房地产 零售定价 企业财务",
    transport: "交通 交通工程 城市交通 汽车工程",
    computing: "模式识别 几何视觉 文档分析 文本特征 计算机硬件 计算性能",
    society: "认知规则 决策评价 社会经济 棋类规则 教育评估 高等教育 社会评估 历史社会 规则博弈 社会犯罪",
    science: "地球科学 流体物理 生物信息 声学探测 法医材料 大气物理 地球物理 天体物理 结构生物 材料物理"
  })) {
    for (const name of names.split(" ")) domains.set(name, key);
  }

  const expanded = new Set(), examples = new Set();
  const taskOf = d => d.task_type === "time_series" ? "time_series" : d.task;
  const sizeOf = d => d.n <= 1000 ? "small" : d.n <= 10000 ? "medium" : "large";
  const number = n => n == null ? "—" : n.toLocaleString(lang === "zh" ? "zh-CN" : "en-US");

  let pending = null, generation = 0, notice = null;
  function refreshLocal(ids) {
    const current = $("dataset").value;
    const keys = new Set(ids);
    let changed = false;
    for (const row of catalog) {
      const cached = row.can_download && keys.has(row.id);
      if (row.cached !== cached) changed = true;
      row.cached = cached;
      row.available = row.access === "bundled" || cached;
    }
    if (!changed) return;
    if (!keys.size && $("dataAccess").value === "cached") $("dataAccess").value = "all";
    if (!keys.has($("dataset").dataset.beforeUq) &&
        catalog.some(d=>d.id===$("dataset").dataset.beforeUq && !d.available)) delete $("dataset").dataset.beforeUq;
    renderDatasetSelector();
    if (current && catalog.some(d=>d.id===current && !d.available)) {
      $("dataset").value = realCuq() ? defaultRegressionDataset() : "iris";
      preview();
    }
    renderDatasetCards();
  }
  async function syncCache() {
    if (pending || busy || selectedSection !== "datasets") return;
    const n = ++generation;
    try {
      const status = await api("/datasets/status");
      if (generation === n && !busy && selectedSection === "datasets") refreshLocal(status.cached);
    } catch { /* A failed refresh must not invalidate a local selection. */ }
  }
  function confirmDeletion(d) {
    if (pending || busy || !d.cached) return;
    const dialog = $("deleteDataDialog");
    $("deleteDataTitle").textContent = tr("删除「" + local(d,"title") + "」的本机副本？",
      "Delete the local copy of " + local(d,"title") + "?");
    $("cancelDataRemoval").onclick = () => dialog.close();
    $("confirmDataRemoval").onclick = () => {
      dialog.close();
      manage(d, true);
    };
    dialog.showModal();
    $("cancelDataRemoval").focus();
  }
  async function manage(d, remove) {
    if (pending || busy || !d.can_download || (remove && !d.cached)) return;
    pending = d.id;
    ++generation;
    const initial = $("dataset").value;
    notice = null;
    renderDatasetCards();
    try {
      const body = new FormData();
      if (remove) body.set("confirm",d.id);
      const status = await api("/datasets/"+encodeURIComponent(d.id)+(remove?"/remove":"/download"),body);
      refreshLocal(status.cached);
      if (remove) notice = () => local(d,"title")+tr(" · 已删除下载副本。"," · Local copy deleted.");
      else if (d.cached && selectedSection === "datasets" && !busy && initial === $("dataset").value) choose(d);
      else notice = () => local(d,"title")+tr(" · 已下载，可在数据集中选择。"," · Downloaded and available in Datasets.");
    } catch (error) {
      expanded.add(d.id);
      const responseLang = lang;
      notice = () => local(d,"title")+" · "+(responseLang===lang ? error.message :
        tr("操作未完成，请重试或查看来源。","Action incomplete. Retry or check the source."));
    } finally {
      pending = null;
      renderDatasetCards();
    }
  }
  function choose(d, manual = false) {
    if (busy) return;
    if (!realCuq() || d.task !== "regression") usePredictionSettings();
    delete $("dataset").dataset.beforeUq;
    const upload = manual || !d.available;
    importEntry = upload ? d : null;
    if (upload) {
      $("file").value = "";
      $("sheet").replaceChildren();
    }
    $("dataset").value = upload ? "upload" : d.id;
    showSection("workbench");
    showView("data");
    preview();
    if (upload) $("file").focus();
  }


  const citationNotes = {
    uci_15: ["发表结果时，请致谢威斯康星大学医院的 William H. Wolberg，并引用来源页所列的至少一篇研究。",
      "For publication, acknowledge William H. Wolberg at University of Wisconsin Hospitals and cite at least one paper listed by the source."],
    uci_174: ["使用本数据时，请引用来源页列出的 Little 等人的语音测量研究。",
      "Please cite the study by Little et al. on dysphonia measurements listed at the source."],
    uci_189: ["使用本数据时，请引用来源页列出的 Tsanas 等人的远程监测研究。",
      "Please cite the telemonitoring study by Tsanas et al. listed at the source."],
    uci_560: ["请引用来源页列出的两篇研究，分别为 Sathishkumar、Park 和 Cho（2020）以及 Sathishkumar 和 Cho（2020）。",
      "Please cite both studies listed at the source, by Sathishkumar, Park and Cho (2020) and by Sathishkumar and Cho (2020)."],
    uci_697: ["发表相关实验结果时，请引用来源页列出的 Martins 等人（2021）的研究。",
      "When publishing experiments, please cite Martins et al. (2021) as listed at the source."],
    palmer_penguins: ["数据采用 CC0。发表前请查阅来源页中的 LTER 数据使用说明和作者的合作建议。",
      "The data are CC0. See the source for LTER guidance and the authors’ publication and collaboration requests."]
  };

  function acquisition(d, panel) {
    const note = text => panel.append(el("p", text));
    if (citationNotes[d.id]) note(tr(...citationNotes[d.id]));
    if (d.access !== "external") return;
    if (d.can_download) {
      note(d.cached ? tr("已保存在本机，选择「使用数据」即可打开。","Saved on this computer. Select Use dataset to open it.") :
        tr("从 UCI 下载并核验文件，自动读取数据表并匹配目标列。","Download from UCI and verify the file. TabCompass reads the table and matches its target."));
      if (d.n > 100000) note(tr("默认随机抽取 10,000 行，种子为 42。可在评估页调整或关闭抽样。","A random sample of 10,000 rows with seed 42 is selected by default. Adjust or disable sampling in Evaluation."));
    }
    if (!d.can_download) {
      note(tr("请在来源页核对使用许可，自行获取获准使用的文件后选择「导入文件」。","Check the terms on the source page. Obtain authorized files yourself, then select Import file."));
    } else {
      const instructions = el("details",undefined,"sample-guide");
      instructions.append(el("summary",tr("如何手动导入？","How do I import a file manually?")));
      instructions.append(el("p",d.download.endsWith(".zip")
        ? tr("自行下载并解压 ZIP，选择含目标列的数据表，保存为带列名的 CSV 后点击「导入文件」。","Download and extract the ZIP. Save the table containing the target as a CSV with headers and select Import file.")
        : tr("下载 CSV 后，点击「导入文件」选择已保存的文件，核对目标列和特征。","Download the CSV and select Import file. Check the target and input columns.")));
      panel.append(instructions);
    }
    if (d.drop_cols) note(tr("建议从预测特征中排除 ", "Suggested exclusions from model inputs · ") + d.drop_cols);
    if (d.n > 10000 && !d.can_download) {
      const guide = sampleGuide();
      guide.open = examples.has(d.id);
      guide.ontoggle = () => guide.open ? examples.add(d.id) : examples.delete(d.id);
      panel.append(guide);
    }
  }

  function featureTypes(d) {
    if (lang === "en") return local(d, "feature_types");
    const names = {Real: "实数", Integer: "整数", Numerical: "数值", Categorical: "类别",
      "Real (unscaled)": "实数（未缩放）", "Ordered categorical": "有序类别"};
    return d.feature_types.split(", ").map(key => names[key] || key).join("、");
  }

  function details(d) {
    const panel = el("div", undefined, "dataset-details");
    panel.append(el("p", local(d, "description"), "dataset-summary"));
    const facts = [
      local(d, "domain"), taskName(d.task), tr("目标列 ", "Target · ") + d.target,
      tr("特征类型 ", "Input types · ") + featureTypes(d),
      tr("缺失单元格 ", "Missing cells · ") + number(d.missing), d.id
    ];
    if (d.suggested_order) facts.push(tr("建议按此列排序 ", "Order by ") + d.suggested_order);
    const meta = el("ul", undefined, "dataset-meta");
    for (const value of facts) meta.append(el("li", value));
    meta.append(el("li", number(d.p) + tr(" 个特征", d.p === 1 ? " feature" : " features"), "dataset-extra-count"));
    panel.append(meta);
    acquisition(d, panel);
    const links = el("div", undefined, "dataset-links");
    if (d.download && d.download !== d.source && (d.access !== "external" || d.can_download)) {
      const type = d.download.split(".").pop().toUpperCase();
      const label = tr("下载 ", "Download ") + (["CSV", "ZIP", "ARFF"].includes(type) ? type : tr("数据", "data"));
      appendLink(links, label + " ↗", d.download);
    }
    if (d.access === "external") {
      links.append(whenIdle(action(tr("导入文件", "Import file") + " →", () => choose(d,true), "small-button dataset-import")));
    }
    appendLink(links, tr("来源", "Source") + " ↗", d.source);
    if (d.doi) appendLink(links, "DOI ↗", "https://doi.org/"+d.doi);
    if (d.license_url) appendLink(links, (d.license || tr("使用条款", "Terms")) + " ↗", d.license_url);
    panel.append(links);
    if (d.creators) panel.append(el("small", tr("作者 ", "Creators · ") + d.creators));
    return panel;
  }

  function rows(d, domain, span) {
    const row = el("tr"), detail = el("tr");
    row.dataset.id = d.id;
    detail.id = "dataset-details-" + d.id;
    detail.className = "dataset-extra";
    const cell = detail.insertCell();
    cell.colSpan = span;
    const title = local(d, "title");
    const task = taskOf(d) === "time_series" ? tr("时序", "Time series") : taskName(d.task);
    const size = d.download_bytes < 1e6 ? Math.ceil(d.download_bytes/1000)+" KB" : (d.download_bytes/1e6).toFixed(1)+" MB";
    const status = d.cached ? tr("已下载","Downloaded") : d.available ? tr("随包可用","Bundled") :
      d.can_download ? size : tr("自行获取","Manual");
    const toggle = action(title, expand, "dataset-toggle");
    toggle.setAttribute("aria-label", tr("详情", "Details") + " · " + title);
    const heading = el("th");
    heading.scope = "row";
    const target = tr("目标列 ", "Target · ") + (d.target || "—");
    const summary = [task, number(d.n) + tr(" 行", " rows"), status];
    heading.append(toggle, el("span", target, "dataset-target"), el("span", summary.join(" · "), "dataset-compact"));
    row.append(heading);
    row.append(el("td", domain, "dataset-domain"));
    const taskCell = el("td", undefined, "dataset-task");
    taskCell.append(el("span", task, "dataset-tag " + taskOf(d)));
    row.append(taskCell, el("td", number(d.n), "dataset-size"), el("td", number(d.p), "dataset-features"));
    const access = el("td", undefined, "dataset-access");
    access.append(el("span", status, "dataset-status" + (d.available ? " ready" : "")));
    const controls = el("td", undefined, "dataset-actions");
    const direct = !d.available && d.can_download;
    const label = pending === d.id ? (direct ? tr("正在下载…","Downloading…") : tr("正在删除…","Deleting…")) :
      d.available ? tr("使用数据", "Use dataset") : direct ? tr("下载并使用","Download & use") : tr("获取数据", "Get data");
    const use = action(label, d.available ? () => choose(d) : direct ? () => manage(d,false) : expand,
      d.available || direct ? "small-button" : "dataset-get");
    if (direct) {
      use.classList.add("dataset-download");
      use.title = "UCI · "+size+" · "+d.license;
    }
    use.disabled = !!pending && (direct || pending === d.id);
    use.setAttribute("aria-label", label + " · " + title);
    controls.append(d.available || direct ? whenIdle(use) : use);
    if (d.cached) {
      const del = deleteLocalButton(tr("删除本机数据副本","Delete local dataset") + " · " + title,
        () => confirmDeletion(d), "dataset-remove");
      del.disabled ||= !!pending;
      controls.append(del);
    }
    row.append(access, controls);
    const toggles = d.available || direct ? [toggle] : [toggle, use];
    for (const button of toggles) button.setAttribute("aria-controls", detail.id);
    function expand(event) {
      if (expanded.has(d.id)) expanded.delete(d.id);
      else expanded.add(d.id);
      sync();
      if (event.isTrusted && !detail.hidden && detail.offsetHeight < window.innerHeight * .75)
        detail.scrollIntoView({block: "nearest"});
    }
    function sync() {
      const open = expanded.has(d.id);
      if (open && !cell.firstChild) cell.append(details(d));
      detail.hidden = !open;
      row.classList.toggle("expanded", open);
      for (const button of toggles) button.setAttribute("aria-expanded", String(open));
    }
    sync();
    return [row, detail];
  }

  function currentFile() {
    const back = action(tr("返回预览", "Open preview") + " →", () => {
      showSection("workbench");
      showView("data");
    }, "small-button");
    const label = tr("当前文件 · ", "Current file · ") + ($("file").files[0]?.name || tr("上传数据", "Uploaded data"));
    const info = [number(profile.n) + tr(" 行", " rows")];
    if ($("target").value) info.push(tr("目标列 ", "Target · ") + $("target").value);
    $("dataCurrent").replaceChildren(el("strong", label), el("span", info.join(" · ")), back);
  }

  const normalize = text => text.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  const index = new Map();
  const filters = ["dataDomain", "dataTask", "dataSize", "dataAccess"];
  // A colspan that includes hidden headers creates empty columns in a
  // fixed-layout table. Keep expanded details aligned at every breakpoint.
  function visibleColumns() {
    return [...$("datasetCards").querySelectorAll("thead th")].filter(th => getComputedStyle(th).display !== "none").length;
  }
  // The catalog keeps its own order within each availability group.
  // Only explicit header choices contribute to the filter count.
  function nextSort(key) {
    const [current, direction] = $("dataSort").value.split("-");
    if (current !== key) return key + "-asc";
    return direction === "asc" ? key + "-desc" : "default";
  }

  function bind() {
    window.addEventListener("focus", syncCache);
    window.addEventListener("tabcompass:datasets", syncCache);
    window.addEventListener("resize", () => {
      const span = visibleColumns();
      for (const cell of $("datasetRows").querySelectorAll(".dataset-extra td"))
        if (cell.colSpan !== span) cell.colSpan = span;
    });
    const headings = new Map([...$("dataDomain").options].map(o => [o.value, o.dataset]));
    for (const d of catalog) {
      const group = headings.get(domains.get(d.domain));
      index.set(d.id, normalize([d.id, d.upstream_id, d.title, d.title_en, d.domain, d.domain_en,
        group?.zh, group?.en, d.task_type, d.target, d.description, d.description_en,
        d.task === "regression" ? "回归" : "分类", taskOf(d) === "time_series" ? "时序 time series" : ""].join(" ")));
    }
    const initial = new Option("", "default", true, true);
    initial.dataset.zh = "默认顺序";
    initial.dataset.en = "Default order";
    $("dataSort").prepend(initial);
    $("dataSort").value = "default";
    $("dataSort").onchange = renderDatasetCards;
    $("dataMore").onclick = () => {
      const button = $("dataMore");
      button.setAttribute("aria-expanded", String(button.getAttribute("aria-expanded") !== "true"));
    };
    for (const button of $("datasetCards").querySelectorAll("[data-sort]")) {
      button.onclick = () => {
        $("dataSort").value = nextSort(button.dataset.sort);
        renderDatasetCards();
      };
    }
    $("localDownloads").onclick = () => {
      const showAll = $("dataAccess").value === "cached";
      $("dataSearch").value = "";
      for (const id of filters) $(id).value = "all";
      if (!showAll) $("dataAccess").value = "cached";
      renderDatasetCards();
    };
    $("resetDataFilters").onclick = () => {
      $("dataSearch").value = "";
      for (const id of filters) $(id).value = "all";
      $("dataSort").value = "default";
      renderDatasetCards();
      $("dataDomain").focus();
    };
  }

  function sort(entries) {
    const [key, direction] = $("dataSort").value.split("-");
    const sign = direction === "asc" ? 1 : -1;
    // entries is a fresh filtered list. Stable sorting preserves the original
    // order for ties, including the local-first default on machines without R.
    const localFirst = (a, b) => Number(b.available) - Number(a.available);
    if (key === "default") entries.sort(localFirst);
    else {
      const collator = new Intl.Collator(lang, {numeric: true, sensitivity: "base"});
      entries.sort((a, b) => {
        const order = key === "name" ? collator.compare(local(a, "title"), local(b, "title"))
          : Number(a[key]) - Number(b[key]);
        return sign * order || localFirst(a, b);
      });
    }
    for (const button of $("datasetCards").querySelectorAll("[data-sort]")) {
      const active = button.dataset.sort === key;
      const heading = button.parentElement;
      if (active) heading.setAttribute("aria-sort", sign > 0 ? "ascending" : "descending");
      else heading.removeAttribute("aria-sort");
      const next = nextSort(button.dataset.sort);
      button.title = next === "default" ? tr("恢复默认顺序", "Restore default order")
        : $("dataSort").querySelector('[value="' + next + '"]').textContent;
      button.setAttribute("aria-label", button.textContent.trim() + " · " + button.title);
    }
  }

  return function renderDatasetCards() {
    if (!index.size) bind();
    $("datasetNotice").hidden = !notice;
    $("datasetNotice").textContent = notice ? notice() : "";
    $("dataSort").options[0].textContent = $("dataSort").options[0].dataset[lang];
    $("dataSearch").placeholder = tr("名称、主题或目标列", "Name, topic or target");
    const query = normalize($("dataSearch").value.trim()).split(/\s+/).filter(Boolean);
    const [domain, task, size, access] = filters.map(id => $(id).value);
    const localCount = catalog.filter(d => d.cached).length;
    const downloads = $("localDownloads");
    downloads.hidden = !localCount;
    downloads.setAttribute("aria-pressed", String(access === "cached"));
    downloads.textContent = access === "cached" ? tr("显示全部数据集", "Show all datasets") :
      tr("管理已下载数据", "Manage downloads") + " (" + localCount + ")";
    const matches = catalog.filter(d =>
      (access === "all" || access === (d.cached ? "cached" : d.access)) &&
      (task === "all" || task === taskOf(d)) &&
      (size === "all" || size === sizeOf(d)) &&
      query.every(term => index.get(d.id).includes(term))
    );
    const names = new Map();
    for (const option of $("dataDomain").options) {
      const count = option.value === "all" ? matches.length
        : matches.filter(d => domains.get(d.domain) === option.value).length;
      names.set(option.value, option.dataset[lang]);
      option.textContent = option.dataset[lang] + " (" + count + ")";
    }
    const entries = domain === "all" ? matches : matches.filter(d => domains.get(d.domain) === domain);
    sort(entries);
    const secondary = [task, size, access].filter(value => value !== "all").length;
    const filtered = query.length > 0 || domain !== "all" || secondary > 0;
    const sorted = $("dataSort").value !== "default";
    const active = secondary + Number(sorted);
    $("dataFilterCount").textContent = active ? "(" + active + ")" : "";
    $("dataCurrent").hidden = !(profile && $("dataset").value === "upload" && !filtered);
    if (!$("dataCurrent").hidden) currentFile();
    else $("dataCurrent").replaceChildren();
    const ready = entries.filter(d => d.available).length;
    $("dataCount").textContent = tr(entries.length + " / " + catalog.length + " 个数据集 · 本机可用 " + ready,
      "Showing " + entries.length + " of " + catalog.length + " · " + ready + " local");
    $("resetDataFilters").hidden = !filtered && !sorted;
    $("dataEmpty").hidden = entries.length > 0;
    $("datasetCards").hidden = !entries.length;
    const span = visibleColumns();
    $("datasetRows").replaceChildren(...entries.flatMap(d => rows(d, names.get(domains.get(d.domain)), span)));
  };
})();
