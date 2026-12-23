// Run with Node + Playwright against a disposable local test workbench.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const path = require("node:path");
const [url,edition] = process.argv.slice(2);
async function main(){
  assert.match(url,/^http:\/\/127\.0\.0\.1:\d+\/?$/);
  const browser=await chromium.launch({channel:process.env.TB_BROWSER || undefined,headless:true,
    args:["--disable-gpu","--disable-extensions","--disable-background-networking","--disable-sync"]});
  try {
    const host=await browser.newPage({viewport:{width:1410,height:970}});
    host.setDefaultTimeout(12000);
    const errors=[];
    host.on("pageerror",error=>{errors.push(error.message);console.error(error.message)});
    await host.route(/^https?:\/\/(?!127\.0\.0\.1)/,r=>r.abort());
    await host.goto(url+"?section=predict#predict");
    const p=edition==="R" ? await (await host.waitForSelector("iframe")).contentFrame() : host;
    const shot=async name=>{
      if(process.env.TB_WORK) await p.locator("#predict").screenshot({path:path.join(process.env.TB_WORK,edition+"-"+name+".png")});
    };
    async function upload(cls){
      const file=(name,lines)=>({name:name+".csv",mimeType:"text/csv",buffer:Buffer.from("x,y\n"+lines.join("\n"))});
      const y=i=>cls ? (i%2?"yes":"no") : (10+i/2+Math.sin(i)).toFixed(3);
      await p.setInputFiles("#predict-train",file("train",Array.from({length:90},(_,i)=>i+","+y(i))));
      await p.waitForFunction(t=>document.getElementById("predictTask").value===t && document.getElementById("predictTarget").value==="y",cls?"classification":"regression");
      await p.setInputFiles("#predict-test",file("test",Array.from({length:12},(_,i)=>i*3+","+(i===0?"":i===5&&!cls?53:y(i*3)))));
      await p.waitForSelector("#predictRun:enabled");
      await p.evaluate(model=>{
        for(const el of [...document.querySelectorAll("#predictSelected input[type=checkbox]")]){
          modelList.setChecked("predict",el.value,el.value===model);
        }
        predictionPage.render();
      },cls?"linear":"knn");
      await p.waitForSelector("#predictRun:enabled");
    }
    async function run(){
      await p.click("#predictRun");
      try{await p.waitForSelector("#predictResults:not([hidden])",{timeout:26000});}
      catch(e){console.log(await p.locator("#predictSummary").innerText(),await p.locator("#predictOutcomes").innerText());throw e;}
      console.log((await p.locator("#predictTable thead").innerText()).slice(0,280));
    }
    await upload(false);
    assert.equal(await p.isChecked("#wantPI"),false);
    await p.check("#wantQuantiles");
    assert.ok(await p.isVisible("#predictConfidence"));
    for (const [value,range] of [["0.90","P5–P95"],["0.99","P0.5–P99.5"],["0.95","P2.5–P97.5"]]) {
      await p.selectOption("#predictConfidence",value);
      assert.ok((await p.locator("#predictQuantileLevels").innerText()).includes(range));
    }
    await p.check("#wantPI");
    await p.check("#wantCI");
    await p.fill("#predictRows","2, 5-7");
    await p.fill("#predictContext","40");
    await p.fill("#predictBoot","5");
    await run();
    assert.match(await p.locator("#predictTable thead").innerText(),/P90/);
    assert.match(await p.locator("#predictTable thead").innerText(),/95% · P2[.]5\s+P10\s+P50\s+P90\s+95% · P97[.]5/);
    assert.match(await p.locator("#predictTable thead").innerText(),/mean CI lower/);
    assert.match(await p.locator("#predictStats").innerText(),/\/11/);
    await shot("table");
    await p.click("#predictVisualView");
    assert.equal(await p.locator(".forecast-lane.ci").count(),4);
    assert.equal(await p.locator(".forecast-lane.pi").count(),12);
    assert.match(await p.locator(".forecast-key .quantiles").innerText(),/95% · P2[.]5–P97[.]5/);
    await p.selectOption("#language","zh");
    await p.waitForSelector("#predictPlot .forecast-line");
    await shot("chart");
    for(const ext of ["xlsx","csv"]){
      await p.selectOption("#predictFormat",ext);
      const [download]=await Promise.all([host.waitForEvent("download"),p.click("#predictExport")]);
      assert.ok(download.suggestedFilename().endsWith(ext));
      if(process.env.TB_WORK)await download.saveAs(path.join(process.env.TB_WORK,edition+"-reg."+ext));
    }
    await upload(true);
    await p.check("#wantProb");
    await p.check("#wantThreshold");
    await p.selectOption("#positiveClass","yes");
    await p.fill("#decisionThreshold","0.65");
    await p.check("#wantSet");
    await run();
    assert.match(await p.locator("#predictTable thead").innerText(),/预测集合/);
    assert.match(await p.locator("#predictTable thead").innerText(),/P\(yes\)/);
    await p.click("#predictVisualView");
    await p.waitForSelector("#predictPlot select");
    await shot("class");
    await p.selectOption("#language","en");
    await p.click("#predictRowsView");
    assert.match(await p.locator("#predictTable thead").innerText(),/prediction set/);
    await host.setViewportSize({width:402,height:840});
    await shot("mobile");
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2));
    assert.deepEqual(errors,[]);
    console.log("PASS",edition,"EN/ZH, PI, quantiles, TabCUQ, sets, threshold, charts and both exports");
  } finally{await browser.close();}
}
main().catch(err=>{console.error(err);process.exitCode=1;});
