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
    const inspectedStt = JSON.parse(await page.locator("#speech-request-json").textContent());
    assert.equal(inspectedStt.route, "/v1/audio/transcriptions");
    assert.equal(inspectedStt.capability, "transcription");
    assert.match(inspectedStt.payload.audio.url, /attachment bytes omitted/);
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
    const inspectedVoice = JSON.parse(await page.locator("#speech-request-json").textContent());
    assert.equal(inspectedVoice.transport, "WebSocket");
    assert.equal(inspectedVoice.start_frame.capability, "spoken_reply");
    assert.equal(inspectedVoice.start_frame.api_key, "[credential omitted]");
    assert.equal(inspectedVoice.frames_sent.find((frame) => frame.type === "audio").data, "[PCM bytes omitted]");
    assert.ok(inspectedVoice.audio_frame_count > 0);
    assert.equal(inspectedVoice.ready_route.deployment_id, inspectedVoice.start_frame.deployment_id);
    assert.equal(transcriptions.length, beforeTranscriptions);
    assert.ok(await page.evaluate(() => window.playedSpeechBuffers) > previous, "Playground produced no audible PCM");

    await page.getByRole("link", { name: "Chat model" }).click();
    await page.locator("#chat-form").waitFor();
    await page.locator('a[data-view="fleet"]').click();
    await action.selectOption("all");
    await row.getByRole("button", { name: "Try speech model" }).click();
    await page.waitForURL("**/#playground-voice");
    assert.equal(await page.locator("#speech-operation").inputValue(), "spoken_reply");
    const userMessage = page.locator("#lfm-user-message");
    const systemPrompt = page.locator("#lfm-system-prompt");
    await userMessage.waitFor();
    await page.waitForFunction(() => !document.getElementById("lfm-prompt-status").textContent.includes("Checking"));
    if (process.env.LFM_REQUIRE_PROMPTS === "1") {
      assert.equal(await userMessage.isEnabled(), true);
      assert.equal(await systemPrompt.isEnabled(), true);
      await page.locator("#speech-attachment").setInputFiles([]);
      await userMessage.fill("What is ten plus two?");
      await systemPrompt.fill("Give a short spoken answer.");
      const previous = await page.evaluate(() => window.playedSpeechBuffers);
      await run.click();
      await page.locator("#speech-session-status").filter({ hasText: "Session complete." }).waitFor({ timeout: 45000 });
      const sent = JSON.parse(await page.locator("#speech-request-json").textContent());
      assert.equal(sent.start_frame.system_prompt, "Give a short spoken answer.");
      assert.equal(sent.frames_sent.find((item) => item.type === "text").text, "What is ten plus two?");
      assert.equal(sent.audio_frame_count, 0);
      assert.equal(transcriptions.length, beforeTranscriptions);
      assert.ok(await page.evaluate(() => window.playedSpeechBuffers) > previous, "Typed question produced no playable audio");
    } else if (!(await userMessage.isEnabled())) {
      assert.equal(await systemPrompt.isDisabled(), true);
      assert.match(await page.locator("#lfm-prompt-status").textContent(), /still record or upload audio/);
    }
    assert.deepEqual(errors, []);
    console.log("LFM2.5-Audio: deployment filter, transcription, TTS, and spoken reply passed in Chrome.");
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
