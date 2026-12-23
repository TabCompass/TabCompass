// Run against an isolated TabCompass test server with an empty history.
// node tests/test_outcomes.cjs http://127.0.0.1:PORT/ Python  (or R for Shiny)
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");

async function check() {
  const [url, edition] = process.argv.slice(2);
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/?$/);
  assert.ok(["R", "Python"].includes(edition));
  const browser = await chromium.launch({channel:process.env.TB_BROWSER || undefined, headless:true,
    args:["--disable-gpu","--disable-extensions","--disable-background-networking","--disable-sync"]});
  try {
    const errors = [];
    const host = await browser.newPage({viewport:{width:1370, height:900}});
    host.setDefaultTimeout(15000);
    host.on("pageerror", e => {errors.push(e.message);console.error(e.message);});
    await host.route(/^https?:\/\/(?!127\.0\.0\.1)/, route => route.abort());
    await host.goto(url);
    const p = edition === "R" ? await (await host.waitForSelector('iframe[title="TabCompass R"]')).contentFrame() : host;
    const shot = async name => {
      if (process.env.TB_WORK) await p.locator("#evaluationProgress").screenshot({
        path:path.join(process.env.TB_WORK, edition+"-"+name+".png")});
    };
    await p.waitForSelector("#run:enabled");
    // A real fit with one base model keeps this test local, fast and deterministic.
    const checked = p.locator('input[name=model]:checked');
    const selected = () => checked.evaluateAll(inputs => inputs.map(input => input.value));
    for (const id of await selected()) {
      if (id !== "linear") await p.locator('input[name=model][value="' + id + '"]').uncheck();
    }
    await p.locator('input[name=model][value="linear"]').check();
    assert.deepEqual(await selected(), ["linear"]);
    await p.click("#run");
    await p.waitForSelector("#runOutcomes-ok:enabled", {timeout:30000});
    await p.click("#runOutcomes-ok");
    assert.equal(await p.locator("#runOutcomesList li").count(), 1);
    assert.equal(await p.locator("#runOutcomes-error").isDisabled(), true);
    const base = await p.evaluate(() => ({...result, _settings:undefined}));
    assert.equal(base.scores[0].status,"ok");
    console.log(edition,"real fit",base.task,base.scores[0].model);
    const bad = [
      {model:"tree", status:"timeout", seconds:60, message:"已达到 60 秒时限并终止该模型进程。"},
      {model:"knn", status:"unsupported", seconds:0.01, message:"This adapter provides point predictions only."},
      {model:"random_forest", status:"error", seconds:0.38, message:"GPU memory is insufficient. Close other GPU jobs, use fewer rows or switch to CPU."},
    ];
    // Exercise the normal stream handler. Extra work units must not count as additional models.
    let next = {...base, scores:[...base.scores, ...bad]};
    await host.route("**/run/stream", route => route.fulfill({
      status:200,contentType:"application/x-ndjson",
      body:[{type:"preparing",completed:0,total:9},{type:"finished",completed:9,total:9,sequence:10,
        status:"skipped",failures:3,reused_steps:0},{type:"result",result:next}].map(e=>JSON.stringify(e)).join("\n")+"\n",
    }));
    await p.click("#run");
    await p.waitForSelector("#runOutcomes-error:enabled");
    assert.deepEqual(await p.locator("#runOutcomes button b").allTextContents(), ["1","1","1","1"]);
    assert.match(await p.locator("#progressCounts").innerText(), /9 \/ 9/);
    await p.click("#runOutcomes-timeout");
    assert.match(await p.locator("#runOutcomesList").innerText(), /60-second/);
    await shot("en");
    await p.click("#runOutcomes-unsupported");
    assert.match(await p.locator("#runOutcomesList").innerText(), /point predictions/);
    await p.click("#runOutcomes-error");
    assert.match(await p.locator("#runOutcomesList").innerText(), /GPU memory/);
    await p.selectOption("#language", "zh");
    await p.locator("#runOutcomesList").getByText(/显存不足/).waitFor();
    assert.match(await p.locator("#runOutcomes-error").innerText(), /运行错误/);
    await shot("zh");
    await host.setViewportSize({width:388,height:845});
    await p.click("#runOutcomes-timeout");
    assert.match(await p.locator("#runOutcomesList").innerText(), /60 秒/);
    assert.ok(await p.locator("#evaluationProgress").evaluate(e=>e.scrollWidth <= e.clientWidth+1));
    await shot("narrow");
    await host.setViewportSize({width:1370,height:900});
    await p.click("#closeEvaluation");
    await p.click("#resultOutcomes-unsupported");
    assert.match(await p.locator("#resultOutcomesList").innerText(), /点预测/);
    await p.selectOption("#language", "en");
    await p.locator("#resultOutcomesList").getByText(/point predictions/).waitFor();
    // All failed. The earlier comparison must stay intact and separate.
    next = {...base,scores:[{...bad[0],n_folds:2,successful_folds:0}],
      folds:[{fold:1,scores:[bad[0]]},{fold:2,scores:[{...bad[2],model:"tree",message:"<img src=x>"}]}]};
    await p.click("#run");
    await p.waitForSelector("#runOutcomes-timeout:enabled");
    await p.click("#runOutcomes-timeout");
    const text = await p.locator("#runOutcomesList").innerText();
    assert.match(text,/Split 1.*Timed out/);
    assert.match(text,/Split 2.*Runtime error/);
    assert.match(text,/<img src=x>/);
    assert.equal(await p.locator("#runOutcomesList img").count(),0);
    assert.equal(await p.evaluate(()=>result.scores.length),4);
    await p.locator("#runOutcomes-timeout").press("Escape");
    assert.ok(await p.locator("#runOutcomesList").isHidden());
    await p.click("#closeEvaluation");
    assert.equal(await p.locator("#resultOutcomes li").count(),0);
    await p.click("#historyButton");
    await p.locator("#historyRows .study-row").first().getByRole("button",{name:"View results"}).click();
    await p.waitForSelector("#resultOutcomes-ok:enabled");
    assert.deepEqual(await p.locator("#resultOutcomes button b").allTextContents(), ["1","0","0","0"]);
    await p.click("#resultOutcomes-ok");
    assert.equal(await p.locator("#resultOutcomesList li").count(),1);
    assert.deepEqual(errors,[]);
    console.log("PASS",edition,"EN/ZH, counts, details, narrow view, dismissal, failed splits, previous comparison");
  } finally {
    await browser.close();
  }
}
check().catch(e=>{console.error(e);process.exitCode=1;});
