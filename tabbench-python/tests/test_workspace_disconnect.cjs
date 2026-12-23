// Run with Node + Playwright against a disposable Python workbench.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const url = process.argv[2];

async function main() {
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/?$/);
  const browser = await chromium.launch({channel: process.env.TB_BROWSER || undefined, headless: true});
  try {
    const context = await browser.newContext();
    context.setDefaultTimeout(15000);
    await context.route(/^https?:\/\/(?!127\.0\.0\.1)/, route => route.abort());
    const errors = [];
    context.on("page", page => page.on("pageerror", error => errors.push(error.message)));

    // Keep a normal page registered while the other pages exit.
    const host = await context.newPage();
    await host.goto(url);
    await host.locator("#exitWorkspace").waitFor();

    // Simulate a browser that refuses to close a user-opened tab.
    const tab = await context.newPage();
    await tab.addInitScript(() => {
      window.closeAttempts = 0;
      window.close = () => window.closeAttempts++;
    });
    let attempts = 0;
    await tab.route("**/_session", route => {
      attempts++;
      if (attempts === 1 || attempts === 4) return route.continue();
      return route.abort();
    });
    await tab.goto(url);
    await tab.locator("#exitWorkspace").waitFor();
    await tab.waitForFunction(() => window.closeAttempts > 0, null, {timeout: 27000});
    assert.equal(attempts, 7, "a successful check must reset consecutive failures");
    await tab.keyboard.press("Escape");
    assert(await tab.locator("#exitDialog").isVisible());
    assert(await tab.locator("#confirmExit").isHidden());
    assert(await tab.locator("main").isHidden());
    assert.equal(await tab.evaluate(() => window.closeAttempts), 1);

    // A changed process identity on the same port invalidates a restored tab.
    const popup = host.waitForEvent("popup");
    await host.evaluate(() => window.open("about:blank"));
    const old = await popup;
    let replaced = false;
    const actions = [];
    old.on("request", request => {
      if (request.url().includes("/_workspace?")) actions.push(new URL(request.url()).searchParams.get("action"));
    });
    await old.route("**/_session", route => replaced
      ? route.fulfill({body: "a".repeat(32)}) : route.continue());
    const initial = old.waitForResponse("**/_session");
    await old.goto(url);
    await initial;
    await old.locator("#exitWorkspace").waitFor();
    const closed = old.waitForEvent("close");
    await old.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pagehide", {persisted: true})));
    replaced = true;
    await old.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow", {persisted: true})));
    await closed;
    assert.deepEqual(actions, ["open", "leave"]);

    await host.locator("#exitWorkspace").click();
    await host.locator("#stayInWorkspace").click();
    assert(await host.locator("#exitDialog").isHidden());
    assert.deepEqual(errors, []);
    console.log("Passed retry, blocked close, session replacement, popup close and exit cancellation");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
