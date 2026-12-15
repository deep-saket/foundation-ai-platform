"use strict";

const $ = (id) => document.getElementById(id);
const state = { key: "", models: [], deployments: [], events: [], messages: [], sending: false, running: false, speaking: false, refreshing: false, speechCatalog: null };
const views = ["fleet", "playground", "escalation", "speech"];
const mediaViews = { chat: "playground", lab: "escalation", speech: "speech" };
const submitButtons = { chat: "send", lab: "run-lab", speech: "run-speech" };
const nativeVoiceView = () => location.hash === "#playground-voice";
const view = () => nativeVoiceView() ? "playground" : views.includes(location.hash.slice(1)) ? location.hash.slice(1) : "fleet";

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
  const native = nativeVoiceView();
  for (const name of views) $(name).hidden = name !== view();
  $("playground-chat").hidden = native;
  $("playground-native-voice").hidden = !native;
  for (const [id, active] of [["playground-chat-mode", !native], ["playground-lfm-mode", native]]) {
    if (active) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
  const destination = $("playground-voice-workspace");
  const moved = $("speech-workspace").parentElement === destination;
  if (moved !== native) {
    if (realtime) disconnectRealtime();
    if (voice.speech) cancelVoice("speech");
    (native ? destination : $("speech-single-home")).append($("speech-workspace"));
    (native ? destination : $("speech-output-home")).append($("speech-output-panel"));
  }
  if (native) updatePlaygroundVoice();
  for (const item of document.querySelectorAll("[data-view]")) {
    if (item.dataset.view === view()) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  for (const [scope, name] of Object.entries(mediaViews)) {
    if ((view() !== name || (scope === "chat" && native)) && !(scope === "speech" && native) && voice[scope]) {
      cancelVoice(scope);
      refreshVoiceControls(scope);
    }
  }
  stopReading();
  if (view() !== "speech" && !native && realtime) disconnectRealtime();
}

const modelOf = (deployment) => state.models.find((model) => model.id === deployment?.model_id);
const find = (id) => state.deployments.find((deployment) => deployment.deployment_id === id);
const ready = () => state.deployments.filter((deployment) => {
  const model = modelOf(deployment);
  return deployment.status === "ready" && deployment.lifecycle !== "FAILED" &&
    ["registered", "deployed"].includes(model?.status) && model.capabilities.length > 0;
});
const speechEngine = "speech-http";
const chatReady = () => ready().filter((deployment) => deployment.engine !== speechEngine);
const speechActions = {
  voice_activity_detection: { label: "Voice activity detection", clip: "voice_activity_detection", stream: "streaming_vad", endpoint: "/v1/audio/vad" },
  transcription: { label: "Speech to text", clip: "transcription", stream: "streaming_asr", endpoint: "/v1/audio/transcriptions" },
  turn_completion: { label: "Turn completion", stream: "turn_completion" },
  turn_projection: { label: "Turn projection", stream: "turn_projection" },
  streaming_tts: { label: "Speech synthesis", stream: "streaming_tts" },
  low_latency_tts: { label: "Low-latency speech synthesis", stream: "low_latency_tts" },
  full_duplex_speech: { label: "Speech-to-speech", stream: "full_duplex_speech" },
  speech_synthesis: { label: "Speech synthesis (single prompt)", stream: "speech_synthesis", singleOnly: true },
  spoken_reply: { label: "Spoken reply (turn-based)", stream: "spoken_reply" },
};
const actionFor = (capability) => Object.keys(speechActions).find((key) =>
  speechActions[key].clip === capability || speechActions[key].stream === capability) || capability;
const actionLabel = (action) => Object.hasOwn(speechActions, action) ? speechActions[action].label : action.replaceAll("_", " ");
const modelActions = (model) => [...new Set((model?.capabilities || []).map(actionFor))];
const labDeployment = () => find($("speech-model").value);

function speechRoutes(deployment, action) {
  const spec = Object.hasOwn(speechActions, action) ? speechActions[action] : {};
  const caps = modelOf(deployment)?.capabilities || [];
  const clip = caps.includes(spec.clip) ? spec.endpoint : null;
  const profile = caps.includes(spec.stream) ? state.speechCatalog?.realtime[spec.stream] : null;
  // A one-shot session needs only the audio or text the deployed adapter actually consumes.
  const input = clip || profile?.inputs.includes("audio") ? "audio" : profile?.inputs.includes("text") ? "text" : null;
  return { clip, profile, input, capability: spec.stream, canStream: Boolean(profile) && !spec.singleOnly };
}

function selectSpeechPanel(panel) {
  if (state.speaking || realtime || $(`${panel}-workspace-toggle`).disabled) return;
  if (panel === "realtime" && voice.speech) {
    cancelVoice("speech");
  }
  showSpeechPanel(panel);
  updateSpeechControls();
  updateRealtimeControls();
}

function showSpeechPanel(panel) {
  for (const name of ["speech", "realtime"]) {
    const active = panel === name;
    $(`${name}-workspace`).hidden = !active;
    $(`${name}-workspace-toggle`).setAttribute("aria-pressed", String(active));
  }
}

function playgroundVoiceDeployments() {
  return ready().filter((deployment) => deployment.engine === speechEngine &&
    modelOf(deployment)?.family === "liquid-audio" && speechRoutes(deployment, "spoken_reply").input === "audio");
}

function updatePlaygroundVoice() {
  const selector = $("playground-lfm-model");
  const available = playgroundVoiceDeployments();
  const locked = Boolean(realtime) || state.speaking;
  if (!locked) options(selector, available.map((item) => [item.deployment_id, labelOf(item)]), "No Ready LFM voice deployment");
  selector.disabled = locked || !available.length;
  $("playground-voice-workspace").hidden = !available.length;
  $("playground-lfm-notice").textContent = available.length ? "" :
    "No Ready LFM deployment advertises spoken replies on this gateway.";
  if (locked || !available.length) return;
  $("speech-model").value = selector.value;
  showSpeechPanel("speech");
  updateSpeechControls("spoken_reply");
}

function openSpeech(action, deploymentId) {
  if (!action || state.speaking || realtime || !ready().includes(find(deploymentId))) return;
  if (action === "spoken_reply" && playgroundVoiceDeployments().some((item) => item.deployment_id === deploymentId)) {
    options($("playground-lfm-model"), playgroundVoiceDeployments().map((item) => [item.deployment_id, labelOf(item)]));
    $("playground-lfm-model").value = deploymentId;
    location.hash = "playground-voice";
    return;
  }
  const deployment = $("speech-model");
  deployment.value = deploymentId;
  updateSpeechControls(action);
  if (!$("speech-workspace-toggle").disabled) showSpeechPanel("speech");
  updateRealtimeControls();
  location.hash = "speech";
  requestAnimationFrame(() => {
    if (view() !== "speech" || deployment.closest("[hidden]")) return;
    deployment.focus({ preventScroll: true });
    deployment.closest(".panel").scrollIntoView({ block: "start" });
  });
}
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
const attachments = { chat: null, lab: null, speech: null };
const voice = { chat: null, lab: null, speech: null };
let reading = null;
const recordLimitMs = 29_000;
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
  remove.addEventListener("click", () => {
    resetAttachment(scope);
    if (scope === "speech") updateSpeechControls();
  });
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
  $(submitButtons[scope]).disabled ||= Boolean(active);
}

function refreshVoiceControls(scope) {
  if (scope === "chat") updateChatControls();
  else if (scope === "lab") updateLabControls();
  else updateSpeechControls();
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
  const allowed = scope === "speech" ? (deployments.length ? ["audio"] : []) :
    Object.keys(mediaTypes).filter((modality) =>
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

for (const scope of Object.keys(mediaViews)) {
  const input = $(`${scope}-attachment`);
  $(`${scope}-record`).addEventListener("click", () => void toggleVoice(scope));
  input.addEventListener("change", () => {
    attachments[scope] = null;
    if (scope === "speech") updateSpeechControls();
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
      if (scope === "speech") updateSpeechControls();
    });
    reader.addEventListener("error", () => {
      resetAttachment(scope);
      if (scope === "speech") updateSpeechControls();
      notice("Could not read the selected file.");
    });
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
  return attachment ? [attachment.part, ...(text ? [{ type: "text", text }] : [])] : text;
}

function hasPart(message, type) {
  return Array.isArray(message.content) && message.content.some((part) => part.type === type);
}

function chatHistory() {
  // The gateway accepts at most one media part per request. Keep the previous
  // clip available in the UI, and send the newest one when the user adds media.
  const latestMedia = attachments.chat ? -1
    : state.messages.findLastIndex((message) => hasPart(message, "audio_url") || hasPart(message, "image_url"));
  return state.messages.flatMap((message, index) => {
    if (index === latestMedia || !Array.isArray(message.content)) return [message];
    const textParts = message.content.filter((part) => part.type === "text");
    return textParts.length ? [{ ...message, content: textParts }] : [];
  });
}

function displayRequest(body) {
  return JSON.stringify(body, function (key, value) {
    if (["api_key", "authorization", "access_token"].includes(key.toLowerCase())) return "[credential omitted]";
    if (key === "url" && typeof value === "string" && value.startsWith("data:"))
      return value.split(",")[0] + ",[attachment bytes omitted]";
    if (key === "data" && ["audio", "audio_output"].includes(this?.type)) return "[PCM bytes omitted]";
    return value;
  }, 2);
}

const runtimeUnknown = "Worker templates and model-side transformations are not shown unless reported by the gateway.";
const browserTts = "Read aloud (when available) uses browser speech synthesis separately; it is not backend audio output.";

function showHttpRequest(id, path, capability, body, note) {
  $(id).textContent = displayRequest({ transport: "HTTP", method: "POST", route: path, capability,
    authorization: state.key ? "Bearer [credential omitted]" : "No bearer key",
    payload: body, input_preparation: note, worker_runtime: runtimeUnknown, playback: browserTts });
}

const runtimeTraceRevisions = new Map();

function inspectRuntime(id, deploymentId, capability, catalogGeneration = state.key) {
  const output = $(id);
  const revision = (runtimeTraceRevisions.get(id) || 0) + 1;
  runtimeTraceRevisions.set(id, revision);
  output.textContent = "Checking for worker-reported runtime settings…";
  void api(`/v1/deployments/${encodeURIComponent(deploymentId)}/runtime-metadata`).then((report) => {
    if (runtimeTraceRevisions.get(id) !== revision || state.key !== catalogGeneration) return;
    const operation = report.deployment_id === deploymentId && report.operations?.[capability];
    output.textContent = operation?.status === "verified"
      ? displayRequest({ deployment_id: deploymentId, capability, ...operation })
      : "No verified worker runtime settings were reported for this operation.";
  }).catch(() => {
    if (runtimeTraceRevisions.get(id) === revision && state.key === catalogGeneration) {
      output.textContent = "Worker runtime settings are unavailable from this gateway.";
    }
  });
}

function options(select, list, empty) {
  const previous = select.value;
  select.replaceChildren(...(list.length ? list : [["", empty, true]]).map(([value, label, disabled]) => {
    const option = new Option(label, value);
    option.disabled = Boolean(disabled);
    return option;
  }));
  const enabled = list.filter(([, , disabled]) => !disabled);
  select.value = enabled.some(([value]) => value === previous) ? previous : enabled[0]?.[0] ?? "";
  select.disabled = !enabled.length;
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
  const actions = [...new Set(state.models.flatMap(modelActions))].sort((a, b) => actionLabel(a).localeCompare(actionLabel(b)));
  options($("action-filter"), [["all", "All actions"], ...actions.map((action) => [action, actionLabel(action)])]);
  const actionFilter = $("action-filter").value;
  const search = $("search").value.trim().toLowerCase();
  const tbody = $("inventory");
  tbody.replaceChildren();
  for (const model of state.models) {
    const supported = modelActions(model);
    if (actionFilter !== "all" && !supported.includes(actionFilter)) continue;
    if (!`${model.name} ${model.family} ${model.engine} ${model.capabilities.join(" ")}`.toLowerCase().includes(search)) continue;
    const deployments = state.deployments.filter((deployment) => deployment.model_id === model.id);
    for (const deployment of deployments.length ? deployments : [null]) {
      const status = deployment?.status || "registered";
      if (filter !== "all" && status !== filter) continue;
      const row = tbody.insertRow();
      row.insertCell().append(node("strong", model.name), node("span", `${model.engine} / ${short(model.version)} / ${short(deployment?.deployment_id)}`, "subline"));
      row.insertCell().append(node("span", [status, deployment?.lifecycle].filter(Boolean).join(" · "), `pill ${status}`));
      row.insertCell().textContent = supported.map(actionLabel).join(", ") || "—";
      row.insertCell().textContent = deployment
        ? `${inputsOf(deployment).join(", ")} → ${(deployment.modalities?.outputs || ["text"]).join(", ")}` : "—";
      row.insertCell().textContent = deployment ? deployment.in_flight : "—";
      const action = row.insertCell();
      if (active.includes(deployment)) {
        const speech = deployment.engine === speechEngine;
        const button = node("button", speech ? "Try speech model" : "Try model");
        const speechAction = (actionFilter === "all" ? ["spoken_reply", ...supported] : [actionFilter]).find((key) => speechRoutes(deployment, key).input);
        button.type = "button";
        if (speech) button.disabled = !speechAction || state.speaking || Boolean(realtime);
        if (speech && speechAction) button.dataset.readySpeech = "";
        button.addEventListener("click", () => {
          if (speech) {
            openSpeech(speechAction, deployment.deployment_id);
            return;
          }
          if (state.sending) return;
          if ($("chat-model").value !== deployment.deployment_id) clearChat();
          $("chat-model").value = deployment.deployment_id;
          updateChatControls();
          if (actionFilter !== "all" && model.capabilities.includes(actionFilter)) $("chat-capability").value = actionFilter;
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
  const deployments = chatReady();
  const available = deployments.includes(deployment);
  options($("chat-capability"), (modelOf(deployment)?.capabilities || []).map((capability) => [capability, capability]), "No capability");
  $("chat-model").disabled = state.sending || !deployments.length;
  $("chat-capability").disabled = state.sending || !available;
  $("send").disabled = !available || state.sending;
  $("clear-chat").disabled = state.sending;
  const hasImage = state.messages.some((message) => hasPart(message, "image_url"));
  configureAttachment("chat", available && !hasImage ? [deployment] : [], state.sending);
  $("endpoint-info").replaceChildren(
    node("p", "This panel sends an exact deployment request"),
    node("code", "POST /v1/console/runs"),
    node("p", "General application chat endpoint"),
    node("code", "POST /v1/chat/completions"),
  );
}

function updateLabControls() {
  const primary = find($("lab-primary").value);
  const models = chatReady();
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

function renderSpeechRoutes(deployment) {
  const details = $("speech-route-details");
  const list = $("speech-route-list");
  const entry = state.speechCatalog?.deployments?.find((item) => item.deployment_id === deployment?.deployment_id);
  details.hidden = !entry;
  const routes = Object.entries(entry?.routes || {});
  list.replaceChildren(...routes.map(([capability, route]) => {
    const item = node("li");
    item.append(node("strong", `${actionLabel(actionFor(capability))}: `),
      node("code", `${route.method} ${route.path}`),
      node("span", ` (${capability}; ${route.inputs.join(" / ")} → ${route.output})`));
    return item;
  }));
}

let lfmPromptDiscovery = null;

function lfmPromptSettings(deployment) {
  if (!deployment) return null;
  const id = deployment.deployment_id;
  if (lfmPromptDiscovery?.id === id && lfmPromptDiscovery.key === state.key) return lfmPromptDiscovery;
  const selected = { id, key: state.key, loading: true, operation: null };
  lfmPromptDiscovery = selected;
  $("lfm-user-message").value = "";
  $("lfm-system-prompt").value = "";
  void api(`/v1/deployments/${encodeURIComponent(id)}/runtime-metadata`).then((report) => {
    const operation = report.deployment_id === id && report.operations?.spoken_reply;
    if (operation?.status === "verified") selected.operation = operation;
  }).catch(() => {}).finally(() => {
    selected.loading = false;
    if (lfmPromptDiscovery === selected && labDeployment()?.deployment_id === id) updateSpeechControls();
  });
  return selected;
}

function updateSpeechControls(preferredAction) {
  const operation = $("speech-operation");
  const locked = state.speaking || Boolean(realtime);
  const deployment = labDeployment();
  renderSpeechRoutes(deployment);
  if (!locked) {
    const actions = modelActions(modelOf(deployment)).map((action) => [action, actionLabel(action), !speechRoutes(deployment, action).input]);
    options(operation, actions, "No supported actions");
    if (typeof preferredAction === "string" && actions.some(([key, , disabled]) => key === preferredAction && !disabled)) {
      operation.value = preferredAction;
    }
  }
  const routes = speechRoutes(deployment, operation.value);
  if (!locked && !routes.canStream) showSpeechPanel("speech");
  const clip = routes.input === "audio";
  $("speech-model").disabled = locked || !ready().some((item) => item.engine === speechEngine);
  operation.disabled = locked || !routes.input;
  $("speech-clip-input").hidden = !clip;
  $("speech-text-box").hidden = routes.input !== "text";
  $("speech-text").disabled = locked;
  const nativePrompts = nativeVoiceView() && operation.value === "spoken_reply";
  const settings = nativePrompts ? lfmPromptSettings(deployment) : null;
  const prompt = settings?.operation;
  $("lfm-prompt-controls").hidden = !nativePrompts;
  $("lfm-user-message").disabled = locked || !prompt?.supports_text_input;
  $("lfm-system-prompt").disabled = locked || !prompt?.supports_custom_system_prompt;
  $("lfm-system-prompt").placeholder = prompt?.system_prompt || "Leave blank to use the worker default";
  $("lfm-prompt-status").textContent = settings?.loading ? "Checking the selected worker…" :
    prompt?.supports_text_input && prompt?.supports_custom_system_prompt
      ? "Text, audio, or both. Leave the system field empty to use the worker default shown above. This route returns native audio, not a transcript."
      : !prompt?.supports_text_input && !prompt?.supports_custom_system_prompt
        ? "This deployment hasn’t advertised editable prompts. You can still record or upload audio."
        : !prompt?.supports_text_input ? "Typed user messages are not supported. Record or upload audio."
          : "System prompt overrides are unavailable; the worker default will be used.";
  $("speech-single-stop").hidden = !realtime?.single;
  configureAttachment("speech", clip ? [deployment] : [], locked);
  $("run-speech").disabled = locked || Boolean(voice.speech) || !(clip ? attachments.speech || (nativePrompts && prompt?.supports_text_input && $("lfm-user-message").value.trim()) : routes.input === "text" && $("speech-text").value.trim());
  const routeHint = routes.clip ? `POST ${routes.clip}` : "WebSocket /v1/audio/realtime";
  const operationHint = routes.clip ? operation.value : routes.capability;
  $("speech-hint").textContent = !routes.input ? "Select a Ready deployment and supported action." :
    `${actionLabel(operation.value)} (${operationHint}) · ${routeHint}. ${clip ? "Upload a WAV or record one utterance." : "Enter the text to synthesize."}`;
  syncSpeechActions();
  if (nativeVoiceView()) $("playground-lfm-model").disabled = locked || !playgroundVoiceDeployments().length;
}

function refreshSelectors() {
  const deployments = chatReady().map((deployment) => [deployment.deployment_id, labelOf(deployment)]);
  const previous = $("chat-model").value;
  options($("chat-model"), deployments, "No ready deployments");
  if (previous && previous !== $("chat-model").value) clearChat();
  options($("lab-primary"), deployments, "No ready deployments");
  options($("event-model"), [["all", "All models"], ...[...new Set(state.events.map((event) => event.model_name))].sort().map((name) => [name, name])]);
  if (!realtime && !state.speaking) options($("speech-model"), ready().filter((deployment) => deployment.engine === speechEngine)
    .map((deployment) => [deployment.deployment_id, labelOf(deployment)]), "No Ready speech deployments");
  updateChatControls();
  updateLabControls();
  if (nativeVoiceView()) updatePlaygroundVoice();
  else updateSpeechControls();
  updateRealtimeControls();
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
    if (!state.speechCatalog || state.speechCatalog.deployments) {
      try {
        state.speechCatalog = await api("/v1/audio/capabilities");
      } catch (error) {
        if (error.status !== 404) throw error;
        state.speechCatalog = null;
      }
    }
    $("connection").textContent = "Gateway connected";
    $("connection-dot").classList.add("online");
    if (!quiet) notice();
    refreshSelectors();
    renderFleet();
    if (state.speechCatalog) renderSpeechCatalog();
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
        else if (part.type === "text") parts.append(node("div", part.text));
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
  runtimeTraceRevisions.set("chat-runtime-json", (runtimeTraceRevisions.get("chat-runtime-json") || 0) + 1);
  $("chat-runtime-json").textContent = "No runtime metadata requested yet.";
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
  showHttpRequest("request-json", "/v1/console/runs", body.request.capability, body,
    "Shows exact sent messages. A new attachment replaces any prior media in the request; the transcript still displays it. Microphone audio is mono 16 kHz PCM WAV; uploaded files retain their encoding.");
  void inspectRuntime("chat-runtime-json", body.primary_id, body.request.capability);
  try {
    const result = await api("/v1/console/runs", body);
    $("response-json").textContent = displayRequest(result);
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
  showHttpRequest("lab-request-json", "/v1/console/runs", body.request.capability, body,
    "Microphone input is mono 16 kHz PCM WAV; uploads retain their encoding. The secondary deployment is used according to the selected mode.");
  $("lab-response-json").textContent = "Waiting for gateway attempts.";
  inspectRuntime("lab-primary-runtime-json", body.primary_id, body.request.capability);
  $("lab-secondary-runtime-json").hidden = !body.secondary_id;
  if (body.secondary_id) inspectRuntime("lab-secondary-runtime-json", body.secondary_id, body.request.capability);
  try {
    const result = await api("/v1/console/runs", body);
    $("lab-response-json").textContent = displayRequest(result);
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
    $("lab-response-json").textContent = displayRequest({error: error.message});
    $("lab-results").replaceChildren(node("p", error.message, "notice"));
  } finally {
    state.running = false;
    updateLabControls();
    void refresh(true);
  }
});

$("speech-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const capability = $("speech-operation").value;
  if ($("speech-workspace").hidden || $("run-speech").disabled) return;
  const deployment = labDeployment();
  const routes = speechRoutes(deployment, capability);
  if (!ready().includes(deployment) || !routes.input) return;
  if (!routes.clip) {
    const prompt = nativeVoiceView() && capability === "spoken_reply" ? lfmPromptSettings(deployment)?.operation : null;
    const payload = routes.input === "audio" ? {
      audio: attachments.speech?.part.audio_url.url,
      text: prompt?.supports_text_input ? $("lfm-user-message").value.trim() : "",
      systemPrompt: prompt?.supports_custom_system_prompt ? $("lfm-system-prompt").value : "",
    } : { text: $("speech-text").value.trim() };
    startRealtime(routes, deployment.deployment_id, payload);
    return;
  }
  const asr = capability === "transcription";
  const input = attachments.speech.part.audio_url;
  const preview = $("speech-preview").querySelector("audio");
  state.speaking = true;
  stopReading();
  notice();
  updateSpeechControls();
  const resultView = $("speech-result");
  resultView.replaceChildren(node("p", "Analyzing audio..."));
  $("realtime-events").textContent = "Waiting for a response.";
  $("speech-session-status").textContent = "";
  const body = { audio: input, deployment_id: deployment.deployment_id };
  showHttpRequest("speech-request-json", routes.clip, capability, body,
    "Microphone input is mono 16 kHz PCM WAV. Uploaded WAVs are sent as-is; the browser does not resample them for this route.");
  inspectRuntime("speech-runtime-json", deployment.deployment_id, capability);
  try {
    const data = await api(routes.clip, body);
    $("realtime-events").textContent = displayRequest(data);
    resultView.replaceChildren(node("span", labelOf(find(data.route.deployment_id)), "subline"));
    if (asr) {
      resultView.append(node("p", data.result.text || "No speech transcribed.", "transcript"));
      if (data.result.language) resultView.append(node("span", `Language: ${data.result.language}`, "subline"));
      const read = readAloudButton(data.result.text);
      if (read) resultView.append(read);
    } else {
      const segments = data.result.segments;
      resultView.append(node("p", segments.length ? `${segments.length} voiced interval(s)` : "No speech detected."));
      const list = node("ol", undefined, "speech-segments");
      for (const { start, end } of segments) {
        const item = node("li");
        const jump = node("button", `${start.toFixed(2)} s to ${end.toFixed(2)} s`);
        jump.type = "button";
        jump.addEventListener("click", () => {
          if (!preview?.isConnected) { notice("The original clip is no longer attached."); return; }
          preview.currentTime = start;
          void preview.play().catch(() => notice("Could not play the attached clip."));
        });
        item.append(jump);
        list.append(item);
      }
      resultView.append(list);
    }
  } catch (error) {
    $("realtime-events").textContent = displayRequest({error: error.message});
    resultView.replaceChildren(node("p", error.message, "notice"));
  } finally {
    state.speaking = false;
    updateSpeechControls();
    updateRealtimeControls();
    void refresh(true);
  }
});

let realtime = null;

function syncSpeechActions() {
  const routes = speechRoutes(labDeployment(), $("speech-operation").value);
  $("speech-workspace-toggle").disabled = state.speaking || Boolean(realtime) || !routes.input;
  $("realtime-workspace-toggle").disabled = state.speaking || Boolean(realtime) || !routes.canStream;
  for (const button of document.querySelectorAll("button[data-ready-speech]")) {
    button.disabled = state.speaking || Boolean(realtime);
  }
}

function renderSpeechCatalog() {
  const catalog = state.speechCatalog;
  const tbody = $("speech-candidates");
  tbody.replaceChildren();
  for (const group of catalog.groups) {
    const row = tbody.insertRow();
    row.insertCell().append(node("strong", group.name), node("span", group.capabilities.join(" · "), "subline"));
    for (const kind of ["primary", "alternative"]) {
      const name = group[kind];
      const cell = row.insertCell();
      if (!name) {
        cell.textContent = "—";
        continue;
      }
      const target = group.capabilities.map((capability) => {
        const action = actionFor(capability);
        return { action, deployment: ready().find((deployment) => deployment.engine === speechEngine &&
          modelOf(deployment).name === name && modelOf(deployment).capabilities.includes(capability) &&
          speechRoutes(deployment, action).input) };
      }).find(({ deployment }) => deployment);
      const label = node("button", name);
      label.type = "button";
      label.disabled = !target || state.speaking || Boolean(realtime);
      if (target) {
        label.dataset.readySpeech = "";
        label.addEventListener("click", () => openSpeech(target.action, target.deployment.deployment_id));
      }
      cell.append(label, node("span", target ? "Ready in registry" : "Not ready for this action", "subline"));
      cell.append(node("span", group[`${kind}_note`], "subline"));
    }
  }
  if (!catalog.groups.length) emptyRow(tbody, 3, "No candidates configured.");
}

function updateRealtimeControls(status) {
  const { profile, input, capability, canStream } = speechRoutes(labDeployment(), $("speech-operation").value);
  const live = Boolean(realtime?.ready);
  const canSend = live && !realtime.ended && !realtime.single;
  const text = input === "text";
  $("realtime-start").disabled = Boolean(realtime) || state.speaking || !canStream;
  $("realtime-stop").disabled = !realtime;
  $("realtime-mic").disabled = !canSend || !profile?.inputs.includes("audio") ||
    !navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode || Boolean(realtime?.openingMic);
  $("realtime-mic").textContent = realtime?.mic ? "Stop microphone" : "Start microphone";
  $("realtime-end").disabled = !canSend;
  $("realtime-interrupt").disabled = !live;
  $("realtime-text-box").hidden = !text;
  $("realtime-send").hidden = !text;
  $("realtime-send").disabled = !canSend;
  if (status || !realtime) $("realtime-status").textContent = status ||
    (profile ? `Ready: ${labelOf(labDeployment())}` : "Streaming input is not available for this action.");
  if (status) $("speech-session-status").textContent = status;
  $("realtime-hint").textContent = profile?.output === "turn_signal" ?
    "Start a session, start your microphone, and speak a full phrase. Select End input; some detectors return only one final label." :
    capability === "spoken_reply" ? "Speak, then select End input to generate your reply. This is not a full-duplex call." : "";
  syncSpeechActions();
}

function sendRealtime(event) {
  if (!realtime?.ready || realtime.socket.readyState !== WebSocket.OPEN) return;
  if (realtime.socket.bufferedAmount > 64 * 1024) {
    disconnectRealtime("Disconnected: worker could not keep up with input.");
    return;
  }
  realtime.socket.send(JSON.stringify(event));
  if (event.type === "audio") {
    realtime.audioFrames = (realtime.audioFrames || 0) + 1;
    if (realtime.audioFrames === 1) realtime.sentFrames.push({ ...event, data: "[PCM bytes omitted]" });
  } else {
    realtime.sentFrames.push(event);
  }
  if (event.type !== "audio" || realtime.audioFrames === 1) renderSpeechTrace(realtime);
}

function stopRealtimeMic(session) {
  session.mic?.stream.getTracks().forEach((track) => track.stop());
  session.mic?.worklet.port.close();
  session.mic?.source.disconnect();
  session.mic?.worklet.disconnect();
  session.mic = null;
}

function stopRealtimePlayback(session) {
  for (const source of session.sources) source.stop();
  session.sources.clear();
  session.playUntil = 0;
}

function disconnectRealtime(status = "Disconnected.") {
  if (!realtime) return;
  const session = realtime;
  realtime = null;
  stopRealtimeMic(session);
  stopRealtimePlayback(session);
  session.socket.close();
  if (session.context) void session.context.close();
  updateSpeechControls();
  updateRealtimeControls(status);
}

function playRealtime(session, data) {
  const context = session.context;
  const decoded = Uint8Array.from(atob(data), (character) => character.charCodeAt(0));
  const samples = new DataView(decoded.buffer);
  const audio = context.createBuffer(1, decoded.length / 2, 16000);
  const mono = audio.getChannelData(0);
  for (let i = 0; i < mono.length; i++) mono[i] = samples.getInt16(i * 2, true) / 32768;
  if (session.playUntil - context.currentTime > 5) {
    disconnectRealtime("Disconnected: output exceeded the playback buffer.");
    return;
  }
  const source = context.createBufferSource();
  source.buffer = audio;
  source.connect(context.destination);
  session.sources.add(source);
  source.onended = () => {
    session.sources.delete(source);
    if (session.done && !session.sources.size && realtime === session) disconnectRealtime("Session complete.");
  };
  const start = Math.max(context.currentTime + 0.04, session.playUntil);
  source.start(start);
  session.playUntil = start + audio.duration;
}

$("realtime-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if ($("realtime-workspace").hidden || realtime || $("realtime-start").disabled) return;
  const deployment = labDeployment();
  if (!ready().includes(deployment)) return;
  startRealtime(speechRoutes(deployment, $("speech-operation").value), deployment.deployment_id);
});

async function sendSingleInput(session, input) {
  if (input.text) sendRealtime({ type: "text", text: input.text });
  if (input.audio) {
    const context = new AudioContext({ sampleRate: 16000 });
    try {
      if (context.sampleRate !== 16000) throw new Error("Browser could not prepare 16 kHz audio.");
      const bytes = await (await fetch(input.audio)).arrayBuffer();
      const clip = encodeWav(await context.decodeAudioData(bytes));
      const pcm = new Uint8Array(await clip.arrayBuffer(), 44);
      // Pace file input like a microphone to preserve backpressure and audio playback.
      for (let offset = 0; offset < pcm.length && realtime === session; offset += 1280) {
        sendRealtime({ type: "audio", data: btoa(String.fromCharCode(...pcm.subarray(offset, offset + 1280))) });
        if (offset + 1280 < pcm.length) await new Promise((resolve) => setTimeout(resolve, 40));
      }
    } finally {
      await context.close();
    }
  }
  if (realtime === session) {
    session.ended = true;
    sendRealtime({ type: "end_input" });
    if (realtime === session) updateRealtimeControls("Input sent. Waiting for final output...");
  }
}

function renderSpeechTrace(session) {
  $("speech-request-json").textContent = displayRequest({ ...session.trace,
    frames_sent: session.sentFrames, audio_frame_count: session.audioFrames || 0,
    ...(session.readyRoute ? { ready_route: session.readyRoute } : {}) });
}

function startRealtime({ capability, profile }, deploymentId, single = null) {
  if (!profile || realtime) return;
  const dispatch = { type: "start", capability, deployment_id: deploymentId, api_key: state.key,
    ...(single?.systemPrompt?.trim() ? { system_prompt: single.systemPrompt } : {}) };
  let context;
  if (profile.output === "audio") {
    if (!window.AudioContext) { notice("This browser does not support audio playback."); return; }
    context = new AudioContext({ sampleRate: 16000 });
    void context.resume().catch(() => notice("Audio playback could not start."));
  }
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  const route = `${scheme}//${location.host}/v1/audio/realtime`;
  const protocol = "foundation.speech.v1";
  const trace = { transport: "WebSocket", route, subprotocol: protocol, start_frame: { ...dispatch, api_key: state.key ? "[credential omitted]" : "" },
    input_preparation: profile.inputs.includes("audio") ?
      "Audio is captured or decoded at 16,000 Hz, converted to mono raw PCM16 little-endian, and sent as base64 JSON frames; no WAV header." :
      "Text is sent as a JSON text frame.",
    event_format: [
      ...(single?.text ? [{type: "text", text: single.text}] :
        !single && profile.inputs.includes("text") ? [{type: "text", text: "[entered text]"}] : []),
      ...(single?.audio || !single && profile.inputs.includes("audio") ? [{type: "audio", data: "[PCM bytes omitted]"}] : []),
      {type: "end_input"},
    ],
    worker_runtime: runtimeUnknown,
    playback: profile.output === "audio" ? "Plays audio_output PCM from the selected worker, not browser TTS." : browserTts };
  const socket = new WebSocket(route, protocol);
  const session = { socket, context, single, capability, trace, sentFrames: [], sources: new Set(), playUntil: 0, lines: [] };
  renderSpeechTrace(session);
  inspectRuntime("speech-runtime-json", deploymentId, capability);
  realtime = session;
  $("speech-result").replaceChildren(node("span", labelOf(find(deploymentId)), "subline"));
  $("realtime-events").textContent = "Connecting...";
  updateSpeechControls();
  updateRealtimeControls("Connecting to speech worker...");
  socket.onopen = () => {
    socket.send(JSON.stringify(dispatch));
    session.sentFrames.push({ ...dispatch, api_key: "[credential omitted]" });
    renderSpeechTrace(session);
  };
  socket.onmessage = ({ data }) => {
    if (realtime !== session) return;
    const event = JSON.parse(data);
    if (event.type === "ready") {
      session.ready = true;
      session.readyRoute = event;
      renderSpeechTrace(session);
      updateRealtimeControls(`Connected: ${labelOf(find(event.deployment_id))}`);
      if (single) void sendSingleInput(session, single).catch(() => {
        if (realtime === session) disconnectRealtime("Could not send the input. Check the WAV format and try again.");
      });
    } else if (event.type === "audio_output") {
      if (!session.hasAudio) $("speech-result").append(node("p", "Playing generated audio."));
      session.hasAudio = true;
      session.audioOutputs = (session.audioOutputs || 0) + 1;
      if (session.audioOutputs === 1) $("realtime-events").textContent += "\n" + displayRequest(event);
      playRealtime(session, event.data);
      return;
    } else if (event.type === "done") {
      session.done = true;
      renderSpeechTrace(session);
    } else if (event.type === "turn") {
      session.hasTurn = true;
      showSpeechSignal(session, `Turn: ${event.state}${event.confidence == null ? "" : ` (score ${event.confidence.toFixed(2)})`}`);
    } else if (event.type === "assistant_text" && typeof event.text === "string") {
      $("speech-result").append(node("p", `Model answer: ${event.text}`));
    } else if (event.type === "transcript") {
      showSpeechSignal(session, `${event.final ? "Final" : "Partial"}: ${event.text}`);
    } else if (event.type === "speech") {
      showSpeechSignal(session, `Speech ${event.state} at ${event.offset_seconds.toFixed(2)} s`);
    }
    session.lines = [...session.lines.slice(-24), displayRequest(event)];
    $("realtime-events").textContent = [...session.lines, ...(session.audioOutputs ? [`audio_output: ${session.audioOutputs} PCM chunk(s), bytes omitted`] : [])].join("\n");
  };
  socket.onclose = ({ reason, code }) => {
    if (realtime !== session) return;
    if (session.done && session.sources.size) {
      session.ready = false;
      updateRealtimeControls("Playing final audio...");
      return;
    }
    const completed = profile.output === "turn_signal" && !session.hasTurn ?
      "Session finished without a turn result. Try again with a clear spoken phrase." : "Session complete.";
    disconnectRealtime(session.done ? completed : reason || `Session closed (${code}).`);
  };
}

function showSpeechSignal(session, label) {
  if (!session.signal) {
    session.signal = node("p");
    $("speech-result").append(session.signal);
  }
  session.signal.textContent = label;
}

$("realtime-stop").addEventListener("click", () => disconnectRealtime());
$("realtime-mic").addEventListener("click", async () => {
  const session = realtime;
  if (!session?.ready || session.ended || session.openingMic) return;
  if (session.mic) { stopRealtimeMic(session); updateRealtimeControls(); return; }
  let stream;
  session.openingMic = true;
  updateRealtimeControls();
  try {
    session.context ||= new AudioContext({ sampleRate: 16000 });
    const context = session.context;
    if (context.sampleRate !== 16000) throw new Error("Browser cannot capture at 16 kHz.");
    await context.resume();
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
    if (realtime !== session || session.ended) return;
    await context.audioWorklet.addModule(new URL("speech-capture.js", location.href));
    if (realtime !== session || session.ended) return;
    const source = context.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(context, "speech-capture", { channelCount: 1, numberOfOutputs: 0 });
    worklet.port.onmessage = ({ data }) => {
      if (realtime !== session || !session.mic) return;
      const encoded = btoa(String.fromCharCode(...new Uint8Array(data)));
      sendRealtime({ type: "audio", data: encoded });
    };
    source.connect(worklet);
    session.mic = { stream, source, worklet };
  } catch {
    if (realtime === session) notice("Microphone could not start. Check browser permissions and use localhost or HTTPS.");
  } finally {
    if (!session.mic) stream?.getTracks().forEach((track) => track.stop());
    session.openingMic = false;
    if (realtime === session) updateRealtimeControls();
  }
});
$("realtime-send").addEventListener("click", () => {
  const input = $("realtime-text");
  const value = input.value.trim();
  if (value) { sendRealtime({ type: "text", text: value }); input.value = ""; }
});
$("realtime-end").addEventListener("click", () => {
  stopRealtimeMic(realtime);
  realtime.ended = true;
  sendRealtime({ type: "end_input" });
  updateRealtimeControls();
});
$("realtime-interrupt").addEventListener("click", () => {
  if (realtime?.capability === "spoken_reply") {
    // This session has only one reply. Drop it immediately so in-flight PCM cannot restart playback.
    disconnectRealtime("Spoken reply interrupted.");
    return;
  }
  stopRealtimePlayback(realtime);
  sendRealtime({ type: "interrupt" });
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
  disconnectRealtime();
  for (const scope of Object.keys(mediaViews)) {
    cancelVoice(scope);
    refreshVoiceControls(scope);
  }
});
$("access").addEventListener("click", () => $("credentials").showModal());
$("cancel-access").addEventListener("click", () => $("credentials").close());
$("access-form").addEventListener("submit", (event) => {
  event.preventDefault();
  state.key = $("api-key").value.trim();
  state.speechCatalog = null;
  $("api-key").value = "";
  $("credentials").close();
  void refresh();
});
$("refresh").addEventListener("click", () => void refresh());
$("search").addEventListener("input", renderFleet);
$("state-filter").addEventListener("change", renderFleet);
$("action-filter").addEventListener("change", renderFleet);
$("playground-lfm-model").addEventListener("change", updatePlaygroundVoice);
$("chat-model").addEventListener("change", () => { clearChat(); updateChatControls(); });
$("clear-chat").addEventListener("click", () => { clearChat(); updateChatControls(); });
$("sample").addEventListener("click", () => { $("chat-prompt").value = "What is 7 times 6? Reply briefly."; $("chat-prompt").focus(); });
for (const id of ["lab-primary", "lab-secondary", "lab-mode"]) $(id).addEventListener("change", updateLabControls);
for (const id of ["speech-model", "speech-operation"]) $(id).addEventListener("change", () => {
  updateSpeechControls();
  updateRealtimeControls();
});
for (const id of ["speech-text", "lfm-user-message", "lfm-system-prompt"]) $(id).addEventListener("input", () => updateSpeechControls());
$("speech-single-stop").addEventListener("click", () => disconnectRealtime("Single-input run canceled."));
for (const panel of ["speech", "realtime"]) {
  $(`${panel}-workspace-toggle`).addEventListener("click", () => selectSpeechPanel(panel));
}
for (const id of ["event-model", "event-kind"]) $(id).addEventListener("change", renderEvents);
$("export").addEventListener("click", exportEvents);
showView();
renderChat();
refreshSelectors();
renderFleet();
renderEvents();
void refresh();
setInterval(() => { if (!document.hidden && !state.sending && !state.running && !$("credentials").open) void refresh(true); }, 15000);
