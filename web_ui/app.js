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
  if (!tbody.rows.length) emptyRow(tbody, 5, "No matching models or deployments.");
}

function updateChatControls() {
  const deployment = find($("chat-model").value);
  const available = ready().includes(deployment);
  options($("chat-capability"), (modelOf(deployment)?.capabilities || []).map((capability) => [capability, capability]), "No capability");
  $("chat-model").disabled = state.sending || !ready().length;
  $("chat-capability").disabled = state.sending || !available;
  $("send").disabled = !available || state.sending;
  $("clear-chat").disabled = state.sending;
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
    for (const value of [new Date(stamp).toLocaleString(), event.model_name, event.capability || "—", [event.reason, ...flags].filter(Boolean).join(" · ") || "—", ms(event.latency_ms)]) {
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

function renderChat() {
  const container = $("conversation");
  container.replaceChildren();
  if (!state.messages.length) container.append(node("p", "Start a conversation with a ready deployment.", "empty"));
  for (const message of state.messages) {
    const card = node("div", undefined, `message ${message.role}`);
    card.append(node("span", message.role === "user" ? "YOU" : "MODEL", "subline"), node("div", message.content));
    container.append(card);
  }
  container.scrollTop = container.scrollHeight;
}

function clearChat() {
  state.messages = [];
  $("request-json").textContent = "Send a message to inspect the request.";
  $("response-json").textContent = "Waiting for a response.";
  renderChat();
}

$("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const content = $("chat-prompt").value.trim();
  if (!content || state.sending || !find($("chat-model").value)) return;
  const user = { role: "user", content };
  const body = { primary_id: $("chat-model").value, request: {
    capability: $("chat-capability").value, messages: [...state.messages, user],
    temperature: Number($("temperature").value), max_tokens: Number($("max-tokens").value || 256),
  } };
  state.sending = true;
  updateChatControls();
  notice();
  $("send").textContent = "Generating...";
  $("request-json").textContent = JSON.stringify(body, null, 2);
  try {
    const result = await api("/v1/console/runs", body);
    $("response-json").textContent = JSON.stringify(result, null, 2);
    if (result.attempts[0].error) throw new Error(result.attempts[0].error);
    state.messages.push(user, { role: "assistant", content: result.attempts[0].message });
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
  if (!content || state.running || !$("lab-capability").value) return;
  const mode = $("lab-mode").value;
  const body = { primary_id: $("lab-primary").value, secondary_id: mode === "single" ? null : $("lab-secondary").value,
    mode, request: { capability: $("lab-capability").value, messages: [{ role: "user", content }], max_tokens: 256, temperature: 0 } };
  state.running = true;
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
  const columns = ["timestamp", "request_id", "model_name", "deployment_id", "capability", "reason", "latency_ms", "error", "escalated_from", "cold_start"];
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
$("clear-chat").addEventListener("click", clearChat);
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
