const assert = require("node:assert/strict")
const {readFile} = require("node:fs/promises")
const {resolve} = require("node:path")
const {pathToFileURL} = require("node:url")
const {chromium} = require("playwright")

const url = pathToFileURL(resolve(process.argv[2] || "out/synthesis/delivery/listen.html")).href

async function votes(page) {
  const download = page.waitForEvent("download")
  await page.locator("#export").click()
  const file = await download
  assert.match(file.suggestedFilename(), /^listening-[a-f0-9]{16}\.json$/)
  return JSON.parse(await readFile(await file.path(), "utf8"))
}

async function exercise(browser) {
  const context = await browser.newContext({offline:true, acceptDownloads:true})
  const page = await context.newPage()
  page.setDefaultTimeout(12000)
  const errors = []
  page.on("pageerror", error => errors.push(error.message))
  page.on("request", request => {
    if (!request.url().startsWith("data:") && request.url() !== url) errors.push(request.url())
  })
  await page.goto(url)
  const press = key => page.keyboard.press(key)
  const ready = () => page.waitForFunction(() => document.querySelector("[data-choice]").disabled === false)
  const label = () => page.locator("#count").innerText()
  assert.equal(await label(), "Pair 1 of 16")
  for (const width of [320, 390, 728, 1120]) {
    await page.setViewportSize({width, height:850})
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    if (process.env.SYNTHESIS_LISTEN_CAPTURE) {
      await page.emulateMedia({colorScheme:width === 390 ? "dark" : "light"})
      await page.screenshot({path:resolve(process.env.SYNTHESIS_LISTEN_CAPTURE, "listen-" + width + ".png")})
    }
  }
  await press("a")
  await press("ArrowRight")
  assert.equal(await label(), "Pair 1 of 16")
  await press("1")
  await page.locator("#playA.playing").waitFor()
  await press("Escape")
  await page.locator(".playing").waitFor({state:"detached"})
  await press("2")
  await page.waitForFunction(() => document.getElementById("status").textContent === "Listen to A to vote")
  await press("1")
  await ready()
  await press("a")
  const first = await votes(page)
  assert.equal(first.responses.length, 1)
  assert.deepEqual(first.responses[0].plays, {A:1,B:1})
  assert.equal(first.responses[0].choice, "A")
  await page.reload()
  assert.equal(await label(), "Pair 2 of 16")
  await press("ArrowLeft")
  assert.equal(await page.locator("[aria-pressed=true]").getAttribute("data-choice"), "A")
  await press("b")
  await page.evaluate(() => {
    const play = HTMLMediaElement.prototype.play
    HTMLMediaElement.prototype.play = function () {
      this.playbackRate = 6
      return play.call(this)
    }
  })
  for (let i = 1; i < 16; ++i) {
    assert.equal(await label(), "Pair " + (i + 1) + " of 16")
    await press("r")
    await ready()
    await press("abtu"[i % 4])
  }
  await page.locator("#finish").waitFor()
  assert.equal(await label(), "Complete")
  const all = await votes(page)
  assert.equal(first.study, all.study)
  assert.deepEqual(all.responses.map(row => row.choice).join(""), "BBTUABTUABTUABTU")
  assert.equal(new Set(all.responses.map(row => row.id)).size, 16)
  for (const row of all.responses) assert.deepEqual(row.plays, {A:1,B:1})
  await page.reload()
  await page.locator("#review").click()
  assert.equal(await label(), "Pair 1 of 16")
  await page.addInitScript(() => {
    Object.defineProperty(window, "localStorage", {get() { throw new Error("Storage denied") }})
  })
  await page.reload()
  await page.locator("#save.warn").waitFor()
  assert.equal(await label(), "Pair 1 of 16")
  await page.locator("#replay").click()
  await ready()
  await page.locator("[data-choice=U]").click()
  assert.equal((await votes(page)).responses[0].choice, "U")
  assert.deepEqual(errors, [])
  await context.close()
  console.log("Offline playback, stop, review, all 16 keyboard votes, browser reload, denied storage and JSON exports passed")
}

async function run() {
  const browser = await chromium.launch({
    headless:true,
    args:["--disable-gpu", "--disable-background-networking", "--disable-sync", "--mute-audio", "--renderer-process-limit=1"]
  })
  try {
    await exercise(browser)
  } finally {
    await browser.close()
  }
}

run().catch(error => {
  console.error(error)
  process.exitCode = 1
})
