// Run against a DGX gateway with the LFM deployment and an English test WAV.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function main() {
  const base = process.env.SPEECH_LAB_URL || "http://127.0.0.1:18000";
  const key = process.argv.includes("--key-stdin") ? require("node:fs").readFileSync(0, "utf8").trim()
    : process.env.LLM_PLATFORM_API_KEY || "";
  const wav = process.env.SPEECH_TEST_WAV;
  assert.ok(wav, "Set SPEECH_TEST_WAV to a synthetic spoken WAV containing 'purple elephant'.");
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = [];
    const starts = [];
    const transcriptions = [];
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === "/v1/audio/transcriptions") transcriptions.push(request.url());
    });
    page.on("websocket", (socket) => {
      if (new URL(socket.url()).pathname !== "/v1/audio/realtime") return;
      socket.on("framesent", ({ payload }) => {
        if (typeof payload !== "string") return;
        const frame = JSON.parse(payload);
        if (frame.type === "start") starts.push(frame.capability);
      });
    });
    page.on("pageerror", (error) => errors.push(error.message));
    await page.addInitScript(() => {
      window.playedSpeechBuffers = 0;
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function (...args) {
        if (this.buffer?.getChannelData(0).some((sample) => sample !== 0)) window.playedSpeechBuffers++;
        return start.apply(this, args);
      };
    });
    await page.goto(`${base}/ui/#fleet`);
    if (key) {
      await page.getByRole("button", { name: "API access" }).evaluate((button) => {
        if (!document.getElementById("credentials").open) button.click();
      });
      await page.locator("#api-key").fill(key);
      await page.getByRole("button", { name: "Connect", exact: true }).click();
    }
    const row = page.locator("#inventory tr").filter({ hasText: "LFM2.5-Audio-1.5B" });
    await row.getByRole("button", { name: "Try speech model" }).waitFor();
    const action = page.getByLabel("Filter by action");
    const run = page.getByRole("button", { name: "Run", exact: true });
    await action.selectOption("transcription");
    await row.getByRole("button", { name: "Try speech model" }).click();
    assert.equal(await page.locator("#speech-operation").inputValue(), "transcription");
    await page.locator("#speech-attachment").setInputFiles(wav);
    await run.click();
    await page.locator("#speech-result").getByText(/purple elephant/i).waitFor({ timeout: 30000 });
    for (const [capability, input] of [["speech_synthesis", "text"], ["spoken_reply", "audio"]]) {
      await page.locator("#speech-operation").selectOption(capability);
      if (input === "text") {
        assert.ok(await page.getByRole("button", { name: "Streaming input" }).isDisabled());
        await page.locator("#speech-text").fill("Hello from the DGX.");
      } else await page.locator("#speech-attachment").setInputFiles(wav);
      const previous = await page.evaluate(() => window.playedSpeechBuffers);
      await run.click();
      const status = page.locator("#speech-session-status");
      try {
        await status.filter({ hasText: "Session complete." }).waitFor({ timeout: 45000 });
      } catch (error) {
        throw new Error(`${capability}: ${await status.textContent()}; ${await page.locator("#realtime-events").textContent()}; ${errors.join(", ")}`, { cause: error });
      }
      assert.ok(await page.evaluate(() => window.playedSpeechBuffers) > previous, `No non-silent ${capability} playback`);
    }
    const beforeTranscriptions = transcriptions.length;
    await page.getByRole("link", { name: /Playground/ }).click();
    await page.getByRole("link", { name: "LFM native voice" }).click();
    await page.getByRole("heading", { name: "LFM native voice conversation" }).waitFor();
    assert.equal(await page.locator("#speech-operation").inputValue(), "spoken_reply");
    await page.locator("#speech-attachment").setInputFiles(wav);
    const previous = await page.evaluate(() => window.playedSpeechBuffers);
    await run.click();
    await page.locator("#speech-session-status").filter({ hasText: "Session complete." }).waitFor({ timeout: 45000 });
    assert.equal(starts.at(-1), "spoken_reply");
    assert.equal(transcriptions.length, beforeTranscriptions);
    assert.ok(await page.evaluate(() => window.playedSpeechBuffers) > previous, "Playground produced no audible PCM");

    await page.getByRole("link", { name: "Chat model" }).click();
    await page.locator("#chat-form").waitFor();
    await page.getByRole("link", { name: /Fleet/ }).click();
    await action.selectOption("all");
    await row.getByRole("button", { name: "Try speech model" }).click();
    await page.waitForURL("**/#playground-voice");
    assert.equal(await page.locator("#speech-operation").inputValue(), "spoken_reply");
    assert.deepEqual(errors, []);
    console.log("LFM2.5-Audio: deployment filter, transcription, TTS, and spoken reply passed in Chrome.");
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
