// Browser smoke test. Requires Playwright and a running gateway.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function main() {
  const base = process.env.SPEECH_LAB_URL || "http://127.0.0.1:18000";
  const key = process.argv.includes("--key-stdin") ? require("node:fs").readFileSync(0, "utf8").trim()
    : process.env.LLM_PLATFORM_API_KEY || "";
  const headers = key ? { Authorization: `Bearer ${key}` } : {};
  const response = await fetch(`${base}/v1/console/overview`, { headers });
  assert.equal(response.status, 200);
  const inventory = await response.json();
  const turnModels = new Set(inventory.models.filter((model) => model.capabilities.includes("turn_completion")).map((model) => model.id));
  const wav = process.env.SPEECH_TURN_TEST_WAV;
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE, args: wav ? [
    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${wav}`,
  ] : [] });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, permissions: wav ? ["microphone"] : [] });
    const errors = [];
    const starts = [];
    const clipCalls = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === "/v1/audio/vad") clipCalls.push(request.url());
    });
    page.on("websocket", (socket) => {
      if (new URL(socket.url()).pathname !== "/v1/audio/realtime") return;
      socket.on("framesent", ({ payload }) => {
        if (typeof payload !== "string") return;
        const event = JSON.parse(payload);
        if (event.type === "start") starts.push([event.capability, event.deployment_id]);
      });
    });
    let hideTurn = true;
    await page.route("**/v1/console/overview", (route) => route.fulfill({ json: {
      ...inventory,
      deployments: inventory.deployments.filter((entry) => !hideTurn || !turnModels.has(entry.model_id)),
    } }));
    await page.goto(`${base}/ui/#speech`);
    if (key) {
      await page.getByRole("button", { name: "API access" }).evaluate((button) => {
        if (!document.getElementById("credentials").open) button.click();
      });
      await page.locator("#api-key").fill(key);
      await page.getByRole("button", { name: "Connect", exact: true }).click();
    }
    await page.locator("#speech-model:enabled").waitFor();
    const turn = page.getByRole("button", { name: "LiveKit Turn Detector v1.1-mini", exact: true });
    const capability = page.locator("#speech-operation");
    const deployment = page.locator("#speech-model");
    assert.ok(await turn.isDisabled());
    assert.equal(await deployment.locator("option").filter({ hasText: "LiveKit Turn Detector" }).count(), 0);
    const before = await capability.inputValue();
    await turn.evaluate((button) => button.click());
    assert.equal(await capability.inputValue(), before);
    hideTurn = false;
    await page.getByRole("button", { name: "Refresh", exact: true }).click();
    await page.locator('button[data-ready-speech]').filter({ hasText: "LiveKit Turn Detector v1.1-mini" }).first().waitFor();
    await page.getByRole("link", { name: "Deployments" }).click();
    await page.getByLabel("Filter by action").selectOption("turn_completion");
    assert.match(await page.locator("#inventory").textContent(), /LiveKit Turn Detector/);
    assert.doesNotMatch(await page.locator("#inventory").textContent(), /FireRedVAD/);
    await page.locator("#inventory tr").filter({ hasText: "LiveKit Turn Detector" }).getByRole("button", { name: "Try speech model" }).click();
    assert.equal(await capability.inputValue(), "turn_completion");
    for (const name of ["LiveKit Turn Detector v1.1-mini", "Easy Turn"]) {
      const model = inventory.models.find((entry) => entry.name === name);
      const target = inventory.deployments.find((entry) => entry.model_id === model?.id && entry.status === "ready" && entry.lifecycle !== "FAILED");
      const candidate = page.getByRole("button", { name, exact: true });
      if (!target) {
        assert.ok(await candidate.isDisabled());
        continue;
      }
      await candidate.click();
      assert.equal(await capability.inputValue(), "turn_completion");
      assert.equal(await deployment.inputValue(), target.deployment_id);
      assert.ok(await page.locator("#speech-workspace").isVisible());
      if (wav) {
        await page.locator("#speech-attachment").setInputFiles(wav);
        await page.getByRole("button", { name: "Run", exact: true }).click();
        await page.locator("#speech-session-status").filter({ hasText: "Session complete." }).waitFor({ timeout: 45000 });
        assert.match(await page.locator("#speech-result").textContent(), /Turn: /);
        assert.deepEqual(starts.at(-1), ["turn_completion", target.deployment_id]);
      }
      await page.getByRole("button", { name: "Streaming input" }).click();
      assert.ok(await page.locator("#speech-workspace").isHidden());
      assert.ok(await page.locator("#realtime-start").isEnabled());
      assert.equal(await deployment.inputValue(), target.deployment_id);
      if (!wav) continue;
      await page.getByRole("button", { name: "Start session", exact: true }).click();
      await page.getByRole("button", { name: "Start microphone" }).click();
      await page.getByRole("button", { name: "Stop microphone" }).waitFor();
      await page.waitForTimeout(3600);
      await page.getByRole("button", { name: "End input" }).click();
      await page.locator("#speech-session-status").filter({ hasText: "Session complete." }).waitFor({ timeout: 45000 });
      assert.deepEqual(starts.at(-1), ["turn_completion", target.deployment_id]);
      assert.match(await page.locator("#realtime-events").textContent(), /"type":"turn"/);
      console.log(`${name}: single-file and streaming microphone input returned a turn event.`);
    }
    assert.deepEqual(clipCalls, []);
    if (wav && inventory.models.some((model) => model.name === "FireRedVAD")) {
      const candidate = page.getByRole("button", { name: "FireRedVAD", exact: true });
      if (await candidate.isEnabled()) {
        await candidate.click();
        await page.locator("#speech-attachment").setInputFiles(wav);
        await page.getByRole("button", { name: "Run", exact: true }).click();
        await page.locator("#speech-result").getByText(/voiced interval|No speech detected/).waitFor({ timeout: 30000 });
        assert.equal(clipCalls.length, 1);
        console.log("FireRedVAD: single input used the native VAD endpoint.");
      }
    }
    const tts = page.getByRole("button", { name: "Kyutai Pocket TTS", exact: true });
    if (await tts.isEnabled()) {
      await tts.click();
      assert.ok(await page.locator("#speech-clip-input").isHidden());
      await page.locator("#speech-text").fill("Hello from Speech Lab.");
      await page.getByRole("button", { name: "Run", exact: true }).click();
      await page.locator("#speech-session-status").filter({ hasText: "Session complete." }).waitFor({ timeout: 45000 });
      assert.match(await page.locator("#speech-result").textContent(), /Playing generated audio/);
      assert.equal(starts.at(-1)[0], "low_latency_tts");
      console.log("Kyutai Pocket TTS: single text input returned playable audio.");
    }
    assert.deepEqual(errors, []);
    console.log("Speech Lab disabled unavailable candidates and opened the exact Ready turn deployment.");
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
