import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {createRequire} from "node:module";
import {mkdir, writeFile} from "node:fs/promises";
import {resolve, join} from "node:path";
import {setTimeout as pause} from "node:timers/promises";

const tooling = process.env.RISK_FRONTEND_TOOLING;
assert.ok(tooling, "Set RISK_FRONTEND_TOOLING to the installed tooling package directory");
const require = createRequire(resolve(tooling, "package.json"));
const {chromium} = require("playwright");
const {AxeBuilder} = require("@axe-core/playwright");
const output = resolve("runs/browser");
const port = 8766;
const base = "http://127.0.0.1:" + port;
const server = spawn(process.env.RISK_PYTHON || "python", [
  "-m", "uvicorn", "risk.api:configured_app", "--factory", "--host", "127.0.0.1",
  "--port", String(port), "--no-access-log",
], {stdio:"inherit", windowsHide:true});

async function waitForServer() {
  for (let attempt = 0; attempt < 100; attempt++) {
    try {
      if ((await fetch(base + "/api/metrics")).ok) return;
    } catch {
      if (server.exitCode !== null) throw Error("Replay server stopped.");
    }
    await pause(150);
  }
  throw Error("Replay server did not become ready.");
}

function summarizeAxe(results) {
  return {passes:results.passes.length, violations:results.violations.map(({id, impact, nodes}) =>
    ({id, impact, targets:nodes.map((node) => node.target)}))};
}

async function responsive(page) {
  return page.evaluate(() => ({viewport:window.innerWidth, document:document.documentElement.scrollWidth,
    reducedMotion:matchMedia("(prefers-reduced-motion: reduce)").matches}));
}

async function recordDemo(context) {
  const ffmpeg = process.env.RISK_FFMPEG;
  if (!ffmpeg) return null;
  const frames = join(output, "frames");
  await mkdir(frames, {recursive:true});
  const page = await context.newPage();
  await page.goto(base);
  await page.locator(".record-id").waitFor();
  const cdp = await context.newCDPSession(page);
  const captured = [];
  const pending = [];
  cdp.on("Page.screencastFrame", (event) => {
    const name = "frame-" + captured.length + ".jpg";
    captured.push({name, time:event.metadata.timestamp ?? Date.now() / 1000});
    pending.push(writeFile(join(frames, name), Buffer.from(event.data, "base64")));
    void cdp.send("Page.screencastFrameAck", {sessionId:event.sessionId}).catch(() => {});
  });
  await cdp.send("Page.startScreencast", {format:"jpeg", quality:88, maxWidth:1440, maxHeight:900});
  await pause(2700);
  await page.locator("#scope").selectOption("connected");
  await pause(2500);
  await page.locator("#depth").selectOption("2");
  await pause(2000);
  await page.locator("#ask-button").click();
  await page.locator("#answer li").first().waitFor({timeout:45000});
  const demoAnswer = await page.locator("#answer > p").textContent();
  await pause(3500);
  await page.getByRole("link", {name:"Research"}).click();
  await page.getByRole("heading", {name:"Research evaluation"}).waitFor();
  if (process.env.RISK_VERIFY_REPLAY) {
    await page.getByRole("heading", {name:"Sequential review allocation"}).scrollIntoViewIfNeeded();
  }
  await pause(4400);
  await cdp.send("Page.stopScreencast");
  await Promise.all(pending);
  assert.ok(captured.length >= 5);
  const concat = captured.flatMap(({name,time}, index) => {
    const next = captured[index + 1]?.time ?? Date.now() / 1000;
    return ["file " + name, "duration " + Math.max(.04, next - time).toFixed(3)];
  });
  concat.push("file " + captured.at(-1).name);
  await writeFile(join(frames, "sequence.txt"), concat.join("\n") + "\n");
  const video = join(output, "investigation-demo.mp4");
  const encoded = spawnSync(ffmpeg, ["-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
    "-safe", "1", "-i", join(frames, "sequence.txt"), "-r", "25", "-c:v", "libx264",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart", video], {encoding:"utf8", windowsHide:true});
  assert.equal(encoded.status, 0, encoded.stderr);
  await page.close();
  return {frames:captured.length, answer:demoAnswer};
}

let browser;
try {
  await mkdir(output, {recursive:true});
  await waitForServer();
  browser = await chromium.launch({channel:"chrome", headless:true, chromiumSandbox:true});
  const desktop = await browser.newContext({viewport:{width:1440, height:900}, reducedMotion:"reduce"});
  await desktop.tracing.start({screenshots:true, snapshots:true});
  const page = await desktop.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(base);
  await page.locator(".record-id").waitFor();
  const first = await page.locator(".queue tbody button").first().textContent();
  await page.keyboard.press("Tab");
  assert.equal(await page.locator(":focus").textContent(), "Skip to workspace");
  await page.keyboard.press("Enter");
  await page.locator(".queue tbody button").nth(1).focus();
  await page.keyboard.press("Enter");
  await page.waitForFunction((id) => document.querySelector(".record-id").textContent !== "TX " + id, first);
  assert.equal(await page.locator(":focus").getAttribute("aria-pressed"), "true");
  await page.locator("#scope").selectOption("connected");
  await page.waitForFunction(() => document.querySelector("#queue-count").textContent.includes("connected"));
  await page.locator("#step").selectOption("35");
  await page.waitForFunction(() => document.querySelector("#graph-caption").textContent.endsWith("35"));
  await page.locator("#depth").selectOption("2");
  const relations = page.locator("#relations button");
  await relations.first().waitFor();
  const peer = await relations.first().textContent();
  await relations.first().focus();
  await page.keyboard.press("Enter");
  await page.waitForFunction((id) => document.querySelector(".record-id").textContent === "TX " + id, peer);
  const aria = await page.getByRole("main").ariaSnapshot();
  assert.match(aria, /Visible relationships/);
  await writeFile(join(output,"desktop-aria.txt"), aria);
  const lookup = page.getByRole("textbox", {name:"Transaction ID"});
  await lookup.fill("999999999999");
  await page.getByRole("button", {name:"Find"}).click();
  await page.getByText("Transaction not found").waitFor();
  await lookup.fill(peer);
  await page.getByRole("button", {name:"Find"}).click();
  await page.waitForFunction(() => document.querySelector("#notice").hidden);
  await page.locator("#ask-button").click();
  await page.locator("#answer li").first().waitFor({timeout:45000});
  const answer = await page.locator("#answer > p").textContent();
  assert.match(answer, /^qwen3:4b/);
  const citation = await page.locator("#answer a").first().getAttribute("href");
  assert.equal((await page.request.get(base + citation)).status(), 200);
  await page.locator("#step").selectOption("36");
  await page.waitForFunction(() => document.querySelector("#graph-caption").textContent.endsWith("36"));
  await page.locator("#ask-button").click();
  await page.locator("#answer li").first().waitFor({timeout:45000});
  await page.screenshot({path:join(output, "desktop.png"), fullPage:true});
  const wideAudit = summarizeAxe(await new AxeBuilder({page}).analyze());
  await page.getByRole("link", {name:"Research"}).click();
  await page.getByRole("heading", {name:"Research evaluation"}).waitFor();
  if (process.env.RISK_VERIFY_REPLAY) {
    await page.getByRole("heading", {name:"Sequential review allocation"}).waitFor();
    await page.getByRole("heading", {name:"Streaming inference benchmark"}).waitFor();
    await page.getByRole("heading", {name:"Distribution monitoring"}).waitFor();
  }
  await page.screenshot({path:join(output, "research.png"), fullPage:true});
  const researchAudit = summarizeAxe(await new AxeBuilder({page}).analyze());
  assert.deepEqual(errors, []);
  const cdp = await desktop.newCDPSession(page);
  await cdp.send("Profiler.enable");
  await cdp.send("Profiler.start");
  const timings = [];
  for (let i = 0; i < 5; i++) {
    const tick = performance.now();
    await page.goto(base, {waitUntil:"load"});
    await page.locator(".record-id").waitFor();
    const navigation = await page.evaluate(() => {
      const nav = performance.getEntriesByType("navigation")[0];
      return {load_ms:nav.loadEventEnd, dom_ms:nav.domContentLoadedEventEnd, bytes:nav.transferSize};
    });
    timings.push({...navigation, record_ready_ms:performance.now()-tick});
  }
  const {profile} = await cdp.send("Profiler.stop");
  await writeFile(join(output,"load.cpuprofile"), JSON.stringify(profile));
  await desktop.tracing.stop({path:join(output,"desktop-trace.zip")});

  const mobile = await browser.newContext({viewport:{width:390, height:844},
    isMobile:true, hasTouch:true, deviceScaleFactor:1, reducedMotion:"reduce"});
  const narrowPage = await mobile.newPage();
  await narrowPage.goto(base);
  await narrowPage.locator(".record-id").waitFor();
  await narrowPage.locator("#scope").selectOption("connected");
  await narrowPage.locator("#step").selectOption("36");
  await narrowPage.waitForFunction(() => document.querySelector("#graph-caption").textContent.endsWith("36"));
  const layout = await responsive(narrowPage);
  assert.equal(layout.viewport, layout.document);
  await narrowPage.screenshot({path:join(output,"mobile.png"), fullPage:true});
  const mobileAudit = summarizeAxe(await new AxeBuilder({page:narrowPage}).analyze());
  await narrowPage.getByRole("link", {name:"Research"}).tap();
  await narrowPage.getByRole("heading", {name:"Research evaluation"}).waitFor();
  if (process.env.RISK_VERIFY_REPLAY) {
    await narrowPage.getByRole("heading", {name:"Streaming inference benchmark"}).waitFor();
  }
  assert.equal((await responsive(narrowPage)).document, layout.viewport);
  await narrowPage.screenshot({path:join(output,"research-mobile.png"), fullPage:true});
  await mobile.close();

  const demo = process.env.RISK_RECORD_DEMO ? await recordDemo(desktop) : null;
  const report = {browser:browser.version(), playwright:require("playwright/package.json").version,
    viewport:{desktop:[1440,900], mobile:[390,844]}, keyboard:true, citation, answer, layout, errors,
    wideAudit, mobileAudit, researchAudit, timings, cpuNodes:profile.nodes.length, demo};
  await writeFile(join(output,"report.json"), JSON.stringify(report,null,2));
  console.log(JSON.stringify(report));
  assert.equal(wideAudit.violations.length + mobileAudit.violations.length + researchAudit.violations.length,0);
} finally {
  await browser?.close();
  server.kill();
}
