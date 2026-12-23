// Run against a disposable local Python or R Shiny workbench.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const [url, edition] = process.argv.slice(2);
async function main() {
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/?$/);
  assert.ok(["Python", "R"].includes(edition));
  const browser = await chromium.launch({channel: process.env.TB_BROWSER || undefined,
    headless: true, args: ["--disable-gpu", "--disable-extensions", "--disable-background-networking", "--disable-sync"]});
  try {
    const host = await browser.newPage();
    host.setDefaultTimeout(15000);
    const errors = [];
    host.on("pageerror", e => errors.push(e.message));
    await host.route(/^https?:\/\/(?!127\.0\.0\.1)/, route => route.abort());
    await host.goto(url + "?section=predict#predict");
    const p = edition === "R" ? await (await host.waitForSelector("iframe")).contentFrame() : host;
    async function checkManualPrediction() {
      await p.waitForSelector("#predict-train:enabled");
      await p.waitForSelector("#predict-test:enabled");
      assert.equal(await p.locator("#predictRun").isDisabled(), true);
      assert.equal(await p.locator('#recipeBox,#exitRecipe,#predictRecipeHint,[data-guide="reuse"]').count(), 0);
    }
    await checkManualPrediction();
    assert.deepEqual(await p.locator("[data-section]").evaluateAll(items => items.map(el => el.dataset.section)),
      ["workbench", "predict", "library", "guide"]);
    await p.click('[data-section="workbench"]');
    await p.waitForSelector("#run:enabled");
    await p.click('[data-section="library"]');
    await p.click('[data-library="models"]');
    await p.waitForSelector("#modelSelection button");
    await p.click("#applyModels");
    await p.waitForSelector("#run:enabled");
    await p.selectOption("#language", "zh");
    await p.click('[data-section="guide"]');
    await p.waitForSelector("#onlineGuide:visible");
    assert.equal(await p.getAttribute("#onlineGuide", "href"), "https://tabcompass.github.io/zh/workbench.html");
    assert.equal(await p.getAttribute("#onlineGuide", "target"), "_blank");
    assert.equal(await p.locator('#guide a[href="mailto:nofish@zju.edu.cn"]').count(), 1);
    assert.doesNotMatch(await p.locator("#guide").textContent(), /沿用评估方案|用此方案预测/);
    await p.click('[data-section="workbench"]');
    await p.selectOption("#language", "en");
    assert.equal(await p.getAttribute("#onlineGuide", "href"), "https://tabcompass.github.io/workbench.html");
    await p.waitForSelector("#run:enabled");
    const ids = await p.locator('input[name="model"]:checked').evaluateAll(items => items.map(el => el.value));
    for (const id of ids) {
      if (id !== "linear") await p.locator('input[name="model"][value="' + id + '"]').uncheck();
    }
    await p.locator('input[name="model"][value="linear"]').check();
    await p.click("#run");
    await p.waitForSelector("#addComparisonModel:visible", {timeout: 35000});
    assert.equal(await p.locator("#resultModel,#resultFold").count(), 0);
    assert.doesNotMatch(await p.locator("#resultActions").innerText(), /Use this model for prediction/);
    await p.click('[data-section="predict"]');
    await checkManualPrediction();
    await p.click('[data-section="workbench"]');
    await p.click('[data-view="pred"]');
    await p.waitForSelector("#predTable tbody tr");
    await p.click('[data-section="guide"]');
    await p.locator('[data-guide="interpret"]').evaluate(el => el.closest("details").open = true);
    await p.click('[data-guide="interpret"]');
    await p.waitForSelector("#interpretModel");
    assert.equal(await p.locator("#interpretModel").inputValue(), "linear");
    await p.click("#backFromInterpretation");
    await p.click('[data-section="guide"]');
    const intervals = p.locator('[data-guide="inference"]').filter({hasText: "Open TabCUQ settings"});
    await intervals.evaluate(el => el.closest("details").open = true);
    await intervals.click();
    await p.waitForSelector("#intervalMethod");
    assert.deepEqual(errors, []);
    console.log(edition + " navigation, library, evaluation, row predictions, interpretation and UQ passed");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
