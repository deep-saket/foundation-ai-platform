"use strict";

const $ = (id) => document.getElementById(id);
const state = { key: "", models: [], deployments: [], events: [], messages: [], sending: false, running: false, refreshing: false };
const views = ["fleet", "playground", "escalation"];
const view = () => views.includes(location.hash.slice(1)) ? location.hash.slice(1) : "fleet";

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function notice(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

async function api(path, body) {
  const headers = state.key ? { Authorization: `Bearer ${state.key}` } : {};
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { headers, cache: "no-store", method: body ? "POST" : "GET", body: body ? JSON.stringify(body) : undefined });
  const data = await response.json();
  if (!response.ok) {
    const message = Array.isArray(data.detail) ? data.detail.map((item) => item.msg).join("; ") : data.detail;
    throw Object.assign(new Error(message || `HTTP ${response.status}`), { status: response.status });
  }
  return data;
}

function showView() {
  for (const name of views) $(name).hidden = name !== view();
  for (const item of document.querySelectorAll("[data-view]")) {
    if (item.dataset.view === view()) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  for (const [scope, name] of [["chat", "playground"], ["lab", "escalation"]]) {
    if (view() !== name && voice[scope]) {
      cancelVoice(scope);
      refreshVoiceControls(scope);
    }
  }
  stopReading();
}

const modelOf = (deployment) => state.models.find((model) => model.id === deployment?.model_id);
const find = (id) => state.deployments.find((deployment) => deployment.deployment_id === id);
const ready = () => state.deployments.filter((deployment) => {
  const model = modelOf(deployment);
  return deployment.status === "ready" && deployment.lifecycle !== "FAILED" &&
    ["registered", "deployed"].includes(model?.status) && model.capabilities.length > 0;
});
const short = (id) => id ? id.slice(0, 8) : "—";
const ms = (value) => Number.isFinite(value) ? `${Math.round(value).toLocaleString()} ms` : "—";
const labelOf = (deployment) => deployment ? `${modelOf(deployment)?.name || "Unknown model"} · ${short(deployment.deployment_id)}` : "Unavailable deployment";
const inputsOf = (deployment) => [...new Set((deployment?.modalities?.inputs || [["text"]]).flat())].sort((a, b) => {
  const order = ["text", "image", "audio"];
  return order.indexOf(a) - order.indexOf(b);
});
const supportsAttachment = (deployment, modality) =>
  (deployment?.modalities?.outputs || ["text"]).includes("text") &&
  (deployment?.modalities?.inputs || []).some((inputs) => inputs.includes("text") && inputs.includes(modality));
const mediaTypes = {
  image: ["image/png", "image/jpeg"],
  audio: ["audio/wav", "audio/x-wav", "audio/wave"],
};
const attachments = { chat: null, lab: null };
const voice = { chat: null, lab: null };
let reading = null;
const recordLimitMs = 29_000;
const spokenPrompt = "Respond to the user's spoken message.";
const mediaPart = (part) => part.type === "image_url" || part.type === "audio_url";
const canRecord = () => Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder && window.AudioContext);

function encodeWav(buffer) {
  const frames = Math.min(buffer.length, buffer.sampleRate * 30);
  const wav = new ArrayBuffer(44 + 2 * frames);
  const header = new DataView(wav);
  for (const [offset, label] of [[0, "RIFF"], [8, "WAVE"], [12, "fmt "], [36, "data"]]) {
    for (let i = 0; i < label.length; i++) header.setUint8(offset + i, label.charCodeAt(i));
  }
  header.setUint32(4, wav.byteLength - 8, true);
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, buffer.sampleRate, true);
  header.setUint32(28, buffer.sampleRate * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  header.setUint32(40, frames * 2, true);
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
  for (let i = 0; i < frames; i++) {
    const sample = channels.reduce((sum, channel) => sum + channel[i], 0) / channels.length;
    header.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true);
  }
  return new Blob([wav], { type: "audio/wav" });
}

function dataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

function showAttachment(scope, part, label) {
  const remove = node("button", "Remove attachment");
  remove.type = "button";
  remove.addEventListener("click", () => resetAttachment(scope));
  $(`${scope}-preview`).replaceChildren(mediaPreview(part), node("span", label), remove);
}

function releaseMic(session) {
  clearTimeout(session.timer);
  session.stream?.getTracks().forEach((track) => track.stop());
}

function cancelVoice(scope) {
  const session = voice[scope];
  if (!session) return;
  voice[scope] = null;
  if (session.recorder?.state === "recording") session.recorder.stop();
  releaseMic(session);
}

function showVoiceControls(scope, allowed, locked) {
  const button = $(`${scope}-record`);
  const status = $(`${scope}-voice-status`);
  const active = voice[scope];
  button.disabled = locked || !allowed || !canRecord() || Boolean(active && active.phase !== "recording");
  button.textContent = active?.phase === "recording" ? "Stop recording" : "Record voice";
  button.setAttribute("aria-pressed", String(active?.phase === "recording"));
  status.textContent = active ? {
    opening: "Waiting for microphone access...",
    recording: "Recording. Stops after 29 seconds.",
    processing: "Preparing audio...",
  }[active.phase] : allowed && !canRecord() ? "Microphone requires a supported browser on localhost or HTTPS. Upload a WAV instead."
    : allowed && scope === "chat" && state.messages.some((message) => hasPart(message, "audio_url"))
      ? "A new attachment replaces older audio in model context." : "";
  $(scope === "chat" ? "send" : "run-lab").disabled ||= Boolean(active);
}

function refreshVoiceControls(scope) {
  if (scope === "chat") updateChatControls();
  else updateLabControls();
}

async function toggleVoice(scope) {
  const active = voice[scope];
  if (active?.recorder?.state === "recording") {
    active.recorder.stop();
    releaseMic(active);
    active.phase = "processing";
    refreshVoiceControls(scope);
    return;
  }
  if (active || $(`${scope}-record`).disabled) return;
  const session = { phase: "opening" };
  voice[scope] = session;
  refreshVoiceControls(scope);
  try {
    session.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 }, video: false });
    if (voice[scope] !== session) { releaseMic(session); return; }
    const recorder = new MediaRecorder(session.stream);
    const chunks = [];
    session.recorder = recorder;
    recorder.ondataavailable = ({ data }) => { if (data.size) chunks.push(data); };
    recorder.onerror = () => {
      if (voice[scope] !== session) return;
      cancelVoice(scope);
      notice("Could not record microphone audio. You can upload a WAV instead.");
      refreshVoiceControls(scope);
    };
    recorder.onstop = async () => {
      releaseMic(session);
      if (voice[scope] !== session) return;
      session.phase = "processing";
      refreshVoiceControls(scope);
      let audioContext;
      try {
        audioContext = new AudioContext({ sampleRate: 16000 });
        const bytes = await new Blob(chunks, { type: recorder.mimeType }).arrayBuffer();
        const audio = await audioContext.decodeAudioData(bytes);
        const url = await dataUrl(encodeWav(audio));
        if (voice[scope] !== session) return;
        const part = { type: "audio_url", audio_url: { url } };
        resetAttachment(scope);
        attachments[scope] = { part, modality: "audio" };
        showAttachment(scope, part, "Voice recording");
      } catch {
        if (voice[scope] === session) notice("Could not prepare the recording. Try a longer clip or upload a WAV.");
      } finally {
        if (audioContext) void audioContext.close();
        if (voice[scope] === session) {
          voice[scope] = null;
          refreshVoiceControls(scope);
        }
      }
    };
    recorder.start();
    notice();
    session.phase = "recording";
    session.timer = setTimeout(() => { if (voice[scope] === session) void toggleVoice(scope); }, recordLimitMs);
    refreshVoiceControls(scope);
  } catch (error) {
    if (voice[scope] !== session) return;
    cancelVoice(scope);
    notice(error.name === "NotAllowedError" ? "Microphone access was denied. Allow it in browser settings or upload a WAV." : "Could not open the microphone. Check the input device or upload a WAV.");
    refreshVoiceControls(scope);
  }
}

function resetAttachment(scope) {
  $(`${scope}-attachment`).value = "";
  attachments[scope] = null;
  $(`${scope}-preview`).replaceChildren();
}

function configureAttachment(scope, deployments, locked) {
  const control = $(`${scope}-attachment`);
  const allowed = Object.keys(mediaTypes).filter((modality) =>
    deployments.length && deployments.every((deployment) => supportsAttachment(deployment, modality)));
  control.accept = allowed.flatMap((modality) => mediaTypes[modality]).join(",");
  const selected = attachments[scope];
  if (selected && !allowed.includes(selected.modality)) resetAttachment(scope);
  if (voice[scope] && !allowed.includes("audio")) cancelVoice(scope);
  control.disabled = locked || !allowed.length || Boolean(voice[scope]);
  showVoiceControls(scope, allowed.includes("audio"), locked);
}

function mediaPreview(part) {
  const image = part.type === "image_url";
  const preview = node(image ? "img" : "audio");
  preview.src = image ? part.image_url.url : part.audio_url.url;
  if (image) preview.alt = "Attached image";
  else { preview.controls = true; preview.preload = "none"; }
  return preview;
}

for (const scope of ["chat", "lab"]) {
  const input = $(`${scope}-attachment`);
  $(`${scope}-record`).addEventListener("click", () => void toggleVoice(scope));
  input.addEventListener("change", () => {
    attachments[scope] = null;
    const output = $(`${scope}-preview`);
    output.replaceChildren();
    const file = input.files[0];
    if (!file) return;
    const modality = Object.keys(mediaTypes).find((kind) => mediaTypes[kind].includes(file.type));
    if (!modality || !input.accept.split(",").includes(file.type) || file.size < 1 || file.size > 4 * 1024 * 1024) {
      resetAttachment(scope);
      notice("Choose a supported PNG, JPEG or PCM WAV file up to 4 MiB.");
      return;
    }
    const reader = new FileReader();
    output.textContent = "Reading attachment...";
    reader.addEventListener("load", () => {
      if (input.files[0] !== file || !input.accept.split(",").includes(file.type)) return;
      const type = `${modality}_url`;
      const part = { type, [type]: { url: reader.result } };
      attachments[scope] = { modality, part };
      showAttachment(scope, part, file.name);
    });
    reader.addEventListener("error", () => { resetAttachment(scope); notice("Could not read the selected file."); });
    reader.readAsDataURL(file);
  });
}

function messageContent(scope, text) {
  const attachment = attachments[scope];
  const control = $(`${scope}-attachment`);
  if (control.files.length && !attachment) {
    throw new Error("Wait for the attachment preview before sending.");
  }
  if (!text && !attachment) throw new Error("Enter a prompt or attach a recording, audio file, or image.");
  const prompt = text || (attachment?.modality === "audio" ? spokenPrompt : "Describe this image.");
  return attachment ? [attachment.part, { type: "text", text: prompt }] : text;
}

function hasPart(message, type) {
  return Array.isArray(message.content) && message.content.some((part) => part.type === type);
}

function chatHistory() {
  // The gateway accepts at most one media part per request. Keep the previous
  // clip available in the UI, and send the newest one when the user adds media.
  const latestMedia = attachments.chat ? -1
    : state.messages.findLastIndex((message) => hasPart(message, "audio_url") || hasPart(message, "image_url"));
  return state.messages.map((message, index) => hasPart(message, "audio_url") && index !== latestMedia
    ? { ...message, content: message.content.filter((part) => part.type === "text").map((part) => part.text)
      .filter((text) => text !== spokenPrompt).join("\n") || "[Earlier voice message not included]" }
    : message);
}

function displayRequest(body) {
  return JSON.stringify(body, (key, value) =>
    key === "url" && typeof value === "string" && value.startsWith("data:")
      ? value.split(",")[0] + ",[attachment bytes omitted]"
      : value, 2);
}

function options(select, list, empty) {
  const previous = select.value;
  select.replaceChildren(...(list.length ? list : [["", empty]]).map(([value, label]) => new Option(label, value)));
  if (list.some(([value]) => value === previous)) select.value = previous;
  select.disabled = !list.length;
}

function stat(label, value) {
  const container = node("div", undefined, "stat");
  container.append(node("span", label), node("strong", value));
  return container;
}

function emptyRow(table, columns, message) {
  const row = table.insertRow();
  const cell = row.insertCell();
  cell.colSpan = columns;
  cell.className = "empty";
  cell.textContent = message;
}

function renderFleet() {
  const active = ready();
  $("fleet-stats").replaceChildren(
    stat("Registered models", state.models.length),
    stat("Deployment records", state.deployments.length),
    stat("Ready deployments", active.length),
    stat("In-flight requests", active.reduce((total, deployment) => total + deployment.in_flight, 0)),
  );
  const filter = $("state-filter").value;
  const search = $("search").value.trim().toLowerCase();
  const tbody = $("inventory");
  tbody.replaceChildren();
  for (const model of state.models) {
    if (!`${model.name} ${model.family} ${model.engine} ${model.capabilities.join(" ")}`.toLowerCase().includes(search)) continue;
    const deployments = state.deployments.filter((deployment) => deployment.model_id === model.id);
    for (const deployment of deployments.length ? deployments : [null]) {
      const status = deployment?.status || "registered";
      if (filter !== "all" && status !== filter) continue;
      const row = tbody.insertRow();
      row.insertCell().append(node("strong", model.name), node("span", `${model.engine} / ${short(model.version)} / ${short(deployment?.deployment_id)}`, "subline"));
      row.insertCell().append(node("span", [status, deployment?.lifecycle].filter(Boolean).join(" · "), `pill ${status}`));
      row.insertCell().textContent = model.capabilities.join(", ") || "—";
      row.insertCell().textContent = deployment
        ? `${inputsOf(deployment).join(", ")} → ${(deployment.modalities?.outputs || ["text"]).join(", ")}` : "—";
      row.insertCell().textContent = deployment ? deployment.in_flight : "—";
      const action = row.insertCell();
      if (active.includes(deployment)) {
        const button = node("button", "Try model");
        button.type = "button";
        button.addEventListener("click", () => {
          if (state.sending) return;
          if ($("chat-model").value !== deployment.deployment_id) clearChat();
          $("chat-model").value = deployment.deployment_id;
          updateChatControls();
          location.hash = "playground";
        });
        action.append(button);
      } else action.textContent = "—";
    }
  }
  $("inventory-count").textContent = `${tbody.rows.length} matching records · Current worker request counts`;
  if (!tbody.rows.length) emptyRow(tbody, 6, "No matching models or deployments.");
}

function updateChatControls() {
  const deployment = find($("chat-model").value);
  const available = ready().includes(deployment);
  options($("chat-capability"), (modelOf(deployment)?.capabilities || []).map((capability) => [capability, capability]), "No capability");
  $("chat-model").disabled = state.sending || !ready().length;
  $("chat-capability").disabled = state.sending || !available;
  $("send").disabled = !available || state.sending;
  $("clear-chat").disabled = state.sending;
  const hasImage = state.messages.some((message) => hasPart(message, "image_url"));
  configureAttachment("chat", available && !hasImage ? [deployment] : [], state.sending);
  $("endpoint-info").replaceChildren(
    node("p", "Gateway chat endpoint"),
    node("code", `${location.origin}/v1/chat/completions`),
    node("p", "Registered backend"),
    node("code", deployment?.endpoint || "—"),
  );
}

function updateLabControls() {
  const primary = find($("lab-primary").value);
  const models = ready();
  const capabilities = modelOf(primary)?.capabilities || [];
  const secondary = models.filter((deployment) => deployment !== primary && modelOf(deployment).capabilities.some((capability) => capabilities.includes(capability)));
  options($("lab-secondary"), secondary.map((deployment) => [deployment.deployment_id, labelOf(deployment)]), "No compatible secondary");
  const mode = $("lab-mode").value;
  const secondaryCaps = modelOf(find($("lab-secondary").value))?.capabilities || [];
  const shared = mode === "single" ? capabilities : capabilities.filter((capability) => secondaryCaps.includes(capability));
  options($("lab-capability"), shared.map((capability) => [capability, capability]), "No shared capability");
  for (const option of $("lab-mode").options) option.disabled = option.value !== "single" && !secondary.length;
  if (!secondary.length && mode !== "single") {
    $("lab-mode").value = "single";
    updateLabControls();
    return;
  }
  $("lab-secondary").disabled = state.running || mode === "single" || !secondary.length;
  $("lab-hint").textContent = secondary.length ? "Comparison runs both deployments. Escalation retries backend unavailability only." : "A second compatible Ready deployment is required for comparison or escalation.";
  $("run-lab").disabled = state.running || !shared.length;
  configureAttachment("lab", mode === "single" ? [primary] : [primary, find($("lab-secondary").value)], state.running);
}

function refreshSelectors() {
  const deployments = ready().map((deployment) => [deployment.deployment_id, labelOf(deployment)]);
  const previous = $("chat-model").value;
  options($("chat-model"), deployments, "No ready deployments");
  if (previous && previous !== $("chat-model").value) clearChat();
  options($("lab-primary"), deployments, "No ready deployments");
  options($("event-model"), [["all", "All models"], ...[...new Set(state.events.map((event) => event.model_name))].sort().map((name) => [name, name])]);
  updateChatControls();
  updateLabControls();
}

const escalated = (event) => Boolean(event.escalated_from || /^fallback\b/i.test(event.reason || ""));
function filteredEvents() {
  const selectedModel = $("event-model").value;
  const kind = $("event-kind").value;
  return state.events.filter((event) => (selectedModel === "all" || event.model_name === selectedModel) &&
    (kind === "all" || (kind === "escalated" ? escalated(event) : Boolean(event[kind]))));
}

function renderEvents() {
  const events = filteredEvents();
  const values = events.map((event) => event.latency_ms).filter(Number.isFinite).sort((a, b) => a - b);
  $("event-count").textContent = `${events.length} of ${state.events.length} recent events · last 100 gateway requests`;
  $("event-stats").replaceChildren(
    stat("Mean latency", ms(values.length ? values.reduce((a, b) => a + b, 0) / values.length : null)),
    stat("P95 latency", ms(values[Math.ceil(values.length * 0.95) - 1])),
    stat("Escalations / fallbacks", events.filter(escalated).length),
    stat("Errors", events.filter((event) => event.error).length),
  );
  const chart = $("latency-chart");
  const chartEvents = events.filter((event) => Number.isFinite(event.latency_ms)).slice(0, 8).reverse();
  const peak = Math.max(1, ...chartEvents.map((event) => event.latency_ms));
  chart.replaceChildren();
  if (chartEvents.length) chart.append(node("p", "Latency of the latest matching requests"));
  for (const event of chartEvents) {
    const bar = node("div", undefined, "bar-row");
    const track = node("span", undefined, "bar-track");
    const fill = node("span", undefined, escalated(event) || event.error ? "bar-fill flagged" : "bar-fill");
    fill.style.width = `${Math.max(0, event.latency_ms) / peak * 100}%`;
    bar.title = `${event.model_name} · ${event.reason || event.error || "Gateway request"}`;
    track.append(fill);
    bar.append(node("span", short(event.request_id)), track, node("span", ms(event.latency_ms)));
    chart.append(bar);
  }
  const tbody = $("events");
  tbody.replaceChildren();
  for (const event of events) {
    const row = tbody.insertRow();
    const stamp = /(?:Z|[+-]\d\d:\d\d)$/.test(event.timestamp) ? event.timestamp : event.timestamp + "Z";
    const flags = [escalated(event) && "Escalated", event.cold_start && "Cold start", event.error].filter(Boolean);
    const task = [event.capability, event.input_modalities?.join(", ")].filter(Boolean).join(" / ");
    for (const value of [new Date(stamp).toLocaleString(), event.model_name, task || "—", [event.reason, ...flags].filter(Boolean).join(" · ") || "—", ms(event.latency_ms)]) {
      row.insertCell().textContent = value;
    }
  }
  $("export").disabled = !events.length;
  if (!events.length) emptyRow(tbody, 5, "No recorded requests match these filters.");
}

async function refresh(quiet = false) {
  if (state.refreshing) return;
  state.refreshing = true;
  try {
    Object.assign(state, await api("/v1/console/overview"));
    $("connection").textContent = "Gateway connected";
    $("connection-dot").classList.add("online");
    if (!quiet) notice();
    refreshSelectors();
    renderFleet();
    renderEvents();
  } catch (error) {
    $("connection-dot").classList.remove("online");
    $("connection").textContent = error.status === 401 ? "API key required" : "Gateway unavailable";
    notice(error.status === 401 ? "Enter your gateway API key to load deployment and request data." : error.message);
    if (error.status === 401 && !quiet && !$("credentials").open) $("credentials").showModal();
  } finally {
    state.refreshing = false;
  }
}

function resetReading() {
  if (!reading) return;
  reading.button.textContent = "Read aloud";
  reading = null;
}

function stopReading() {
  if (!reading) return;
  resetReading();
  window.speechSynthesis.cancel();
}

function readAloudButton(text) {
  const synth = window.speechSynthesis;
  if (!text || !synth || !window.SpeechSynthesisUtterance) return null;
  const button = node("button", "Read aloud", "read-aloud");
  button.type = "button";
  button.addEventListener("click", () => {
    const wasReading = reading?.button === button;
    stopReading();
    if (wasReading) return;
    const language = document.documentElement.lang || navigator.language;
    const localVoices = synth.getVoices().filter((voice) => voice.localService);
    const selected = localVoices.find((voice) => voice.lang === language)
      || localVoices.find((voice) => voice.lang.split("-")[0] === language.split("-")[0]) || localVoices[0];
    if (!selected) {
      notice("No local read-aloud voice is available. Install a system voice or try another browser.");
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.voice = selected;
    utterance.lang = selected.lang;
    reading = { button, utterance };
    utterance.onend = () => { if (reading?.utterance === utterance) resetReading(); };
    utterance.onerror = () => {
      if (reading?.utterance !== utterance) return;
      resetReading();
      notice("The browser could not play the reply. Try another local system voice or browser.");
    };
    button.textContent = "Stop reading";
    synth.speak(utterance);
  });
  return button;
}

function renderChat() {
  const container = $("conversation");
  if (reading && container.contains(reading.button)) stopReading();
  container.replaceChildren();
  if (!state.messages.length) container.append(node("p", "Start a conversation with a ready deployment.", "empty"));
  for (const message of state.messages) {
    const card = node("div", undefined, `message ${message.role}`);
    card.append(node("span", message.role === "user" ? "YOU" : "MODEL", "subline"));
    if (Array.isArray(message.content)) {
      const parts = node("div", undefined, "attachment-preview");
      for (const part of message.content) {
        if (mediaPart(part)) parts.append(mediaPreview(part));
        else if (part.text !== spokenPrompt) parts.append(node("div", part.text));
      }
      card.append(parts);
    } else {
      card.append(node("div", message.content));
      const read = message.role === "assistant" && readAloudButton(message.content);
      if (read) card.append(read);
    }
    container.append(card);
  }
  container.scrollTop = container.scrollHeight;
}

function clearChat() {
  state.messages = [];
  cancelVoice("chat");
  resetAttachment("chat");
  $("request-json").textContent = "Send a message to inspect the request.";
  $("response-json").textContent = "Waiting for a response.";
  renderChat();
}

$("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const content = $("chat-prompt").value.trim();
  if (state.sending || voice.chat || $("send").disabled) return;
  let user;
  try { user = { role: "user", content: messageContent("chat", content) }; }
  catch (error) { notice(error.message); return; }
  const body = { primary_id: $("chat-model").value, request: {
    capability: $("chat-capability").value, messages: [...chatHistory(), user],
    temperature: Number($("temperature").value), max_tokens: Number($("max-tokens").value || 256),
  } };
  state.sending = true;
  updateChatControls();
  notice();
  $("send").textContent = "Generating...";
  $("request-json").textContent = displayRequest(body);
  try {
    const result = await api("/v1/console/runs", body);
    $("response-json").textContent = JSON.stringify(result, null, 2);
    if (result.attempts[0].error) throw new Error(result.attempts[0].error);
    state.messages.push(user, { role: "assistant", content: result.attempts[0].message });
    resetAttachment("chat");
    $("chat-prompt").value = "";
    renderChat();
  } catch (error) {
    notice(error.message);
    $("response-json").textContent = JSON.stringify({ error: error.message }, null, 2);
  } finally {
    state.sending = false;
    $("send").textContent = "Send message";
    updateChatControls();
    void refresh(true);
  }
});

$("lab-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const content = $("lab-prompt").value.trim();
  if (state.running || voice.lab || $("run-lab").disabled) return;
  const mode = $("lab-mode").value;
  let labContent;
  try { labContent = messageContent("lab", content); }
  catch (error) { notice(error.message); return; }
  const body = { primary_id: $("lab-primary").value, secondary_id: mode === "single" ? null : $("lab-secondary").value,
    mode, request: { capability: $("lab-capability").value, messages: [{ role: "user", content: labContent }], max_tokens: 256, temperature: 0 } };
  state.running = true;
  stopReading();
  notice();
  updateLabControls();
  $("lab-results").replaceChildren(node("p", "Running live inference..."));
  try {
    const result = await api("/v1/console/runs", body);
    $("lab-results").replaceChildren(...result.attempts.map((attempt, index) => {
      const card = node("article", undefined, "attempt");
      card.append(node("h2", index === 0 ? "Primary" : result.escalated ? "Escalation target" : "Comparison target"),
        node("span", `${labelOf(find(attempt.deployment_id))} · ${ms(attempt.latency_ms)}`, "subline"),
        node("p", attempt.error || attempt.message || "(Empty response)"),
        node("span", `Request ${attempt.request_id}`, "subline"));
      const read = !attempt.error && readAloudButton(attempt.message);
      if (read) card.append(read);
      return card;
    }));
  } catch (error) {
    $("lab-results").replaceChildren(node("p", error.message, "notice"));
  } finally {
    state.running = false;
    updateLabControls();
    void refresh(true);
  }
});

function exportEvents() {
  const columns = ["timestamp", "request_id", "model_name", "deployment_id", "capability", "input_modalities", "reason", "latency_ms", "error", "escalated_from", "cold_start"];
  const csvValue = (value) => {
    const text = String(value ?? "");
    return `"${(/^[\s]*[=+@-]/.test(text) ? "'" + text : text).replaceAll('"', '""')}"`;
  };
  const csv = [columns.join(","), ...filteredEvents().map((event) => columns.map((key) => csvValue(event[key])).join(","))].join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = node("a");
  link.href = url;
  link.download = "foundation-request-events.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

window.addEventListener("hashchange", showView);
window.addEventListener("pagehide", () => {
  stopReading();
  for (const scope of ["chat", "lab"]) {
    cancelVoice(scope);
    refreshVoiceControls(scope);
  }
});
$("access").addEventListener("click", () => $("credentials").showModal());
$("cancel-access").addEventListener("click", () => $("credentials").close());
$("access-form").addEventListener("submit", (event) => {
  event.preventDefault();
  state.key = $("api-key").value.trim();
  $("api-key").value = "";
  $("credentials").close();
  void refresh();
});
$("refresh").addEventListener("click", () => void refresh());
$("search").addEventListener("input", renderFleet);
$("state-filter").addEventListener("change", renderFleet);
$("chat-model").addEventListener("change", () => { clearChat(); updateChatControls(); });
$("clear-chat").addEventListener("click", () => { clearChat(); updateChatControls(); });
$("sample").addEventListener("click", () => { $("chat-prompt").value = "What is 7 times 6? Reply briefly."; $("chat-prompt").focus(); });
for (const id of ["lab-primary", "lab-secondary", "lab-mode"]) $(id).addEventListener("change", updateLabControls);
for (const id of ["event-model", "event-kind"]) $(id).addEventListener("change", renderEvents);
$("export").addEventListener("click", exportEvents);
showView();
renderChat();
refreshSelectors();
renderFleet();
renderEvents();
void refresh();
setInterval(() => { if (!document.hidden && !state.sending && !state.running && !$("credentials").open) void refresh(true); }, 15000);
