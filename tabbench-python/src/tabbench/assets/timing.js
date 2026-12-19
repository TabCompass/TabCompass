"use strict";

// Server counts remain exact. Interpolate only the current unfinished step,
// using observed step duration, and never report completion ahead of the result.
const progressMotion = (() => {
  const live = new Map();
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  let timer;
  function paint(bar, state, now) {
    const {completed, total, started, rate, label} = state;
    const elapsed = Math.max(0, (now - started) / 1000);
    const within = .94 * elapsed / (elapsed + rate);
    const target = Math.min(state.ceiling, (completed + within) / total, .995);
    const dt = Math.max(0, now - state.last);
    state.last = now;
    const next = reduce.matches ? target : state.visible + (target - state.visible) * (1 - Math.exp(-dt / 285));
    state.visible = Math.max(state.visible, next);
    bar.value = state.visible;
    const pct = "≈" + (100 * state.visible).toFixed(1) + "%";
    if (label.textContent !== pct) label.textContent = pct;
    const approx = Math.floor(state.visible * 100);
    if (state.readout !== approx) {
      bar.setAttribute("aria-valuetext", completed + " / " + total + " · " + tr("预计 ", "Estimated ") + approx + "%");
      state.readout = approx;
    }
  }
  function tick() {
    const now = performance.now();
    for (const [bar, state] of live) {
      if (!bar.isConnected || bar.hidden) live.delete(bar);
      else paint(bar, state, now);
    }
    if (!live.size) { clearInterval(timer); timer = null; }
  }
  function update(bar, label, key, done, count, running, preparing = false) {
    const total = Math.max(1, Number(count) || 1);
    const completed = Math.min(total, Math.max(0, Number(done) || 0));
    const now = performance.now();
    bar.max = 1;
    if (!running) {
      live.delete(bar);
      bar.value = completed / total;
      label.textContent = Math.floor(100 * bar.value) + "%";
      bar.setAttribute("aria-valuetext", completed + " / " + total);
      return;
    }
    let s = live.get(bar);
    if (!s || s.key !== key) {
      s = {key, started:now, last:now, visible:0, rate:3, total, completed};
      live.set(bar, s);
    } else if (s.completed !== completed || s.total !== total || s.preparing !== preparing) {
      if (completed > s.completed && !s.preparing) {
        const duration = (now - s.started) / (1000 * (completed - s.completed));
        s.rate = Math.min(15, Math.max(.6, .35 * s.rate + .65 * duration));
      }
      s.started = now;
      s.readout = null;
    }
    Object.assign(s, {label, total, completed, preparing, ceiling:preparing ? .025 : .995});
    paint(bar, s, now);
    if (!timer) timer = setInterval(tick, 100);
  }
  return {update, forget:bar => live.delete(bar)};
})();

const runClock = (() => {
  const live = new Map();
  let timer;
  const start = (seconds = 0, waiting = false, running = true) => ({
    seconds, waiting, since: running ? performance.now() : null
  });
  const read = clock => clock.seconds + (clock.since === null ? 0 : (performance.now() - clock.since) / 1000);
  function stop(clock) {
    clock.seconds = read(clock);
    clock.since = null;
  }
  function duration(seconds, finished) {
    const tenths = finished ? Math.round(seconds * 10) : Math.floor(seconds) * 10;
    const whole = Math.floor(tenths / 10);
    const pair = value => String(value).padStart(2, "0");
    const hours = Math.floor(whole / 3600);
    if (finished && seconds > 0 && tenths === 0) return "< 0.1 " + tr("秒", "s");
    return (hours ? hours + ":" : "") + pair(Math.floor(whole / 60) % 60) + ":" +
      pair(whole % 60) + (finished ? "." + tenths % 10 : "");
  }
  function paint(node, clock) {
    const done = clock.since === null;
    const title = clock.waiting ? tr("已等待", "Wait") : done ? tr("用时", "Runtime") : tr("已用", "Elapsed");
    const content = title + " " + duration(read(clock), done);
    if (node.textContent !== content) node.textContent = content;
  }
  function tick() {
    for (const [node, clock] of live) {
      if (!node.isConnected || node.hidden || clock.since === null) live.delete(node);
      else paint(node, clock);
    }
    if (!live.size) { clearInterval(timer); timer = null; }
  }
  function show(node, clock) {
    node.hidden = !clock;
    live.delete(node);
    if (!clock) return;
    node.classList.add("run-clock");
    node.setAttribute("role", "timer");
    paint(node, clock);
    if (clock.since !== null) {
      live.set(node, clock);
      if (!timer) timer = setInterval(tick, 250);
    }
  }
  return {start, stop, show, duration};
})();
