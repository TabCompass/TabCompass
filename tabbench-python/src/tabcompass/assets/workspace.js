"use strict";

// Each document owns its own token, including duplicated tabs and Shiny frames.
// Never treat a hidden tab or a switch to another application as a close.
(() => {
  const dialog = $("exitDialog"), exit = $("exitWorkspace");
  const stay = $("stayInWorkspace"), confirm = $("confirmExit");
  const title = $("exitTitle"), description = $("exitDescription"), progress = $("exitProgress");
  let ended = false, stopping = false, askedToStop = false, desktopPrompt = false;
  let session, timer, probe, failures = 0, suspended = false, restoring = false;

  function stopChecking() {
    clearTimeout(timer);
    probe?.abort();
    probe = null;
  }

  function finish(heading, detail) {
    ended = true;
    stopChecking();
    ++pollVersion;
    clearTimeout(pollTimer);
    title.textContent = heading;
    description.textContent = detail;
    progress.textContent = "";
    stay.hidden = confirm.hidden = true;
    if (!dialog.open) dialog.showModal();
  }

  function disconnected(restarted) {
    // A normal Safari tab may reject close(). Leave the old workspace inert
    // and never send a stop or leave request to a replacement server.
    for (const job of modelSetups.values()) {
      if (job.phase === "queued") job.cancelled = true;
    }
    finish(restarted ? tr("TabCompass 已重启", "TabCompass restarted") :
      tr("已与 TabCompass 断开连接", "Disconnected from TabCompass"),
      tr("此页面已退出。请关闭此标签页，需要时重新打开 TabCompass。",
         "This session has ended. Close this tab and reopen TabCompass to continue."));
    document.querySelector("main").hidden = true;
    document.querySelector("header").hidden = true;
    if (window === window.top) window.close();
  }

  // Only the local session endpoint decides liveness. A failed model download
  // or job request does not mean that the workbench has stopped.
  async function checkSession() {
    if (ended || suspended || probe) return;
    clearTimeout(timer);
    const controller = new AbortController();
    probe = controller;
    const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch("/_session", {
        cache: "no-store", redirect: "error", signal: controller.signal,
      });
      const current = response.ok && await response.text();
      if (probe !== controller) return;
      if (!/^[0-9a-f]{32}$/.test(current)) throw Error("Session unavailable");
      if (session && current !== session) return disconnected(true);
      session = current;
      failures = 0;
      if (restoring) {
        restoring = false;
        register();
      }
    } catch {
      if (probe !== controller) return;
      if (++failures >= 3) return disconnected(false);
    } finally {
      clearTimeout(timeout);
      if (probe === controller) {
        probe = null;
        timer = setTimeout(checkSession, failures ? 2000 : 5000);
      }
    }
  }

  function foreground() {
    return busy || pendingSubmission || $("interpretForm").inert ||
      [...modelSetups.keys()].some(pendingSetup);
  }

  function request(action) {
    if (ended) return Promise.reject(Error("Session ended"));
    return fetch("/_workspace?action=" + action, {
      method: "POST", keepalive: action === "leave",
      headers: {"X-TabCompass": "1", "X-TabCompass-Page": window.workbenchPage.id, "X-TabCompass-Language": lang},
    }).then(response => {
      if (!response.ok) throw Error("Session unavailable");
      return response.json();
    });
  }

  async function register() {
    const id = Array.from(crypto.getRandomValues(new Uint8Array(16)),
      b => b.toString(16).padStart(2, "0")).join("");
    window.workbenchPage = {id};
    try {
      desktopPrompt = (await request("open")).desktopPrompt;
      exit.hidden = false;
    } catch {
      // An older engine can still use its ordinary idle timeout.
      exit.hidden = true;
    }
  }

  function promptFor(state) {
    if (ended) return;
    askedToStop = Boolean(foreground() || state.jobs);
    const otherTabs = state.others > 0;
    title.textContent = askedToStop ? tr("还有任务正在运行", "Tasks are still running") :
      otherTabs ? tr("退出此页面？", "Leave this page?") : tr("退出 TabCompass？", "Exit TabCompass?");
    description.textContent = askedToStop
      ? tr("退出将取消排队中的任务，并在当前步骤可安全停止时结束运行中的任务。未保存的结果可能会丢失。",
           "Exiting cancels queued tasks and stops running tasks at the next safe point. Unsaved results may be lost.")
      : tr("请先下载需要保留的预测结果。已保存的实验和模型会保留。", "Download any predictions you need first. Saved experiments and models are kept.");
    if (otherTabs) description.textContent += tr(" 其他页面及其任务将继续运行。", " Other pages and their tasks will keep running.");
    stay.textContent = askedToStop ? tr("继续运行", "Keep running") : tr("取消", "Cancel");
    confirm.textContent = askedToStop ? tr("结束任务并退出", "Stop tasks and exit") : tr("退出", "Exit");
    confirm.classList.toggle("stop-tasks", askedToStop);
    progress.textContent = "";
    if (!dialog.open) dialog.showModal();
    stay.focus();
  }

  const wait = () => new Promise(resolve => setTimeout(resolve, 350));
  exit.onclick = async () => {
    try { promptFor(await request("status")); }
    catch { message("无法连接工作台，请检查启动窗口。", "Cannot reach TabCompass. Check the launcher window."); }
  };
  stay.onclick = () => dialog.close();
  dialog.oncancel = event => { if (stopping || ended) event.preventDefault(); };
  confirm.onclick = async () => {
    confirm.disabled = stay.disabled = true;
    try {
      let state = await request("status");
      if (ended) return;
      if (!askedToStop && (state.jobs || foreground())) return promptFor(state);
      if (askedToStop) {
        stopping = true;
        progress.textContent = tr("正在等待任务安全停止…", "Waiting for tasks to stop safely…");
        for (const job of modelSetups.values()) {
          if (job.phase === "queued") { job.cancelled = true; job.phase = "cancelled"; }
        }
        while (pendingSubmission && !ended) await wait();
        state = await request("stop");
        while (foreground() || state.jobs) {
          await wait();
          state = await request("status");
        }
      }
      const {others} = await request("exit");
      if (!ended) finish(others ? tr("已退出此页面", "You left this page") : tr("已退出 TabCompass", "TabCompass closed"),
        tr("现在可以关闭此标签页。", "You can close this tab now."));
    } catch {
      if (!ended) progress.textContent = tr("无法确认退出状态，请检查启动窗口。", "Could not confirm exit. Check the launcher window.");
    } finally {
      stopping = false;
      confirm.disabled = stay.disabled = false;
    }
  };
  window.addEventListener("beforeunload", event => {
    // Queued local file selections cannot survive the browser tab.
    if (desktopPrompt && !pendingSubmission &&
        ![...modelSetups.values()].some(job => job.phase === "queued")) return;
    if (ended || !(foreground() || jobRows.some(job => !jobFinished(job)))) return;
    event.preventDefault();
    event.returnValue = true;
  });
  window.addEventListener("pagehide", () => {
    suspended = true;
    stopChecking();
    if (!ended) request("leave").catch(() => {});
  });
  window.addEventListener("pageshow", event => {
    if (!event.persisted || ended) return;
    suspended = false;
    failures = 0;
    restoring = true;
    checkSession();
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) checkSession();
  });
  register();
  checkSession();
})();
