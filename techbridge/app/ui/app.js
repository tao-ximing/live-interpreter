// TechBridge UI: talks to the Python engine over a local WebSocket.
// In the app, Tauri starts the engine (start_engine) and hands over {port, token}.
// In a plain browser (development), pass them in the URL: index.html#port=1234&token=abc
"use strict";

const tauri = window.__TAURI__;
const invoke = tauri && tauri.core ? tauri.core.invoke : null;
const $ = (id) => document.getElementById(id);

let ws = null;
let state = null;
const turns = new Map();          // final id -> turn element
let explainedHere = 0;

// ---------------------------------------------------------------- connection

async function boot() {
  setStatus("Starting the engine…", false);
  try {
    const info = invoke ? await invoke("start_engine") : infoFromHash();
    connect(info);
  } catch (err) {
    showDown(String(err));
  }
}

function infoFromHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (!p.get("port")) throw new Error("Open with #port=…&token=… or run inside the app.");
  return { port: Number(p.get("port")), token: p.get("token") || "" };
}

function connect(info) {
  ws = new WebSocket(`ws://127.0.0.1:${info.port}/?token=${encodeURIComponent(info.token)}`);
  ws.onopen = () => { $("down").hidden = true; send("list_devices"); };
  ws.onmessage = (m) => handle(JSON.parse(m.data));
  ws.onclose = () => showDown("The connection to the engine closed.");
}

function send(cmd, extra = {}) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ cmd, ...extra }));
}

function showDown(text) {
  setStatus("Engine stopped", false);
  $("downText").textContent = text;
  $("down").hidden = false;
}

// ---------------------------------------------------------------- events

function handle(e) {
  switch (e.type) {
    case "state": return applyState(e);
    case "status": return setStatus(e.text, state && state.running);
    case "partial": if (e.speaker === "CANDIDATE") $("caption").textContent = e.text; return;
    case "final": return onFinal(e);
    case "cards": return onCards(e);
    case "explained": return onExplained(e);
    case "summary": return showSummary(e.markdown);
    case "devices": return fillDevices(e);
    case "error": return toast(e.text);
    case "download": return onDownload(e);
    case "imported": return onImported(e);
    case "reversed": return onReversed(e);
  }
}

function applyState(s) {
  state = s;
  const running = s.running;
  $("startBtn").disabled = false;
  $("startBtn").textContent = running ? "Stop" : "Start";
  setStatus(running ? "Listening" : readyText(s), running);
  showSetup(setupProblem(s));
  renderModels(s);
  // settings sheet
  document.querySelectorAll('input[name="backend"]').forEach((r) => { r.checked = r.value === s.backend; });
  $("localRadio").disabled = s.local_plan === "none";      // pickable before install: Settings then offers the download
  $("localNote").textContent = s.local_available
    ? `— runs on ${s.gpu ? s.gpu.name : "this PC"}; nothing leaves this PC`
    : (s.local_plan === "none" ? "— needs an NVIDIA graphics card with free memory"
      : `— runs on ${s.gpu ? s.gpu.name : "this PC"}; download the model first`);
  renderKey(s);
  $("keyBox").hidden = s.backend !== "gemini";
  $("micOn").checked = s.settings.enable_mic;
  $("saveTranscript").checked = s.settings.save_transcript;
  if (document.activeElement !== $("jd")) $("jd").value = s.settings.job_description || "";
}

function readyText(s) {
  if (!s.speech_ready) return "Setup needed";
  if (s.backend === "local" && !s.local_available) return "Local model not installed";
  if (s.backend === "gemini" && !s.has_key) return "Needs an API key";
  return `Ready · ${s.backend === "local" ? "local" : "online"}`;
}

function setupProblem(s) {
  if (!s.speech_ready) {
    const busy = s.downloading.includes("speech");
    return { kind: busy ? "busy" : "speech",
             text: busy ? "Getting speech recognition ready…" : "One-time setup: speech recognition, needed to listen to calls." };
  }
  // The engine looks in the environment first (GEMINI_API_KEY / GOOGLE_API_KEY); ask only when none is found.
  if (s.backend === "gemini" && !s.has_key) return { kind: "key", text: "Add your Gemini API key to get explanations." };
  if (s.backend === "local" && !s.local_available) {
    return { kind: "text", text: "The local version is not set up here. Download it in Settings, or switch to Online." };
  }
  return null;
}

function showSetup(problem) {
  $("setupNotice").hidden = !problem;
  $("setupText").textContent = problem ? problem.text : "";
  $("setupButtons").hidden = !(problem && problem.kind === "speech");
  $("setupKey").hidden = !(problem && problem.kind === "key");
  if (problem && problem.kind === "speech") $("setupDownload").textContent = `Download (${gb(state.downloads.speech.bytes)})`;
}

function renderModels(s) {
  document.querySelectorAll("#modelsBox .model[data-group]").forEach((row) => {
    const group = row.dataset.group;
    const info = s.downloads[group];
    const busy = s.downloading.includes(group);
    const ready = group === "local" ? s.local_available : info.installed;
    row.hidden = group === "local" && (s.backend !== "local" || s.local_plan === "none");   // each version shows only what it needs
    row.querySelector(".state").textContent = ready ? "— ready"
      : busy ? "— working…" : `— not installed (${gb(info.bytes)})`;
    row.querySelector(".using").textContent = ready ? `Using: ${usingText(group, s, info)}` : "";
    row.querySelector(".get").hidden = ready;
    row.querySelectorAll(".get button").forEach((b) => { b.disabled = busy; });
    row.querySelector(".dl").textContent = busy ? "Working…" : "Download";
    row.querySelector(".dl").onclick = () => send("download", { group });
    row.querySelector(".imp-folder").onclick = () => pickAndImport(group, true);
    row.querySelector(".imp-zip").onclick = () => pickAndImport(group, false);
  });
  const custom = !!(s.local_model && s.local_model.custom);
  $("swapModel").hidden = !(s.local_available || custom);
  $("defaultModel").hidden = !custom;
}

function usingText(group, s, info) {
  if (group === "local" && s.local_model) {
    const m = s.local_model;
    return m.custom ? `${m.name} (your file, ${gb(m.bytes)})` : m.name;
  }
  return info.model || info.label;
}

// Swap the local LLM for another GGUF file (only .gguf is accepted, checked again by the engine).
async function pickModelFile() {
  const dialog = tauri && tauri.dialog;
  let path = null;
  try {
    path = dialog
      ? await dialog.open({ directory: false, title: "Choose a model file (.gguf)", filters: [{ name: "GGUF model", extensions: ["gguf"] }] })
      : window.prompt("Path of the .gguf model file");
  } catch (err) {
    toast(`Could not open the file picker: ${err}`);
    return;
  }
  if (typeof path === "string" && path.trim()) send("set_local_model", { path: path.trim() });
}

const SOURCE_LABEL = {
  saved: "Saved in Windows Credential Manager",
  GEMINI_API_KEY: "Using your GEMINI_API_KEY environment variable",
  GOOGLE_API_KEY: "Using your GOOGLE_API_KEY environment variable",
};
let keyEntryOpen = false;

function renderKey(s) {
  const st = $("keyState");
  st.replaceChildren();
  $("keyStatus").textContent = s.has_key ? "— ready" : "— needed";
  if (s.has_key) {
    st.append(`${SOURCE_LABEL[s.key_source] || "Key found"} · `);
    const code = document.createElement("code");
    code.textContent = s.key_hint;                     // dots + last four; the key itself never reaches the UI
    st.append(code);
  } else {
    st.textContent = "No key found in Windows. Paste yours below.";
  }
  $("changeKey").hidden = !s.has_key || keyEntryOpen;
  $("clearKey").hidden = s.key_source !== "saved";
  $("keyEntry").hidden = s.has_key && !keyEntryOpen;
  $("keyBox").querySelector("details").hidden = s.has_key && !keyEntryOpen;
}

function saveKey(input) {
  const key = input.value.trim();
  input.value = "";
  if (!key) { toast("Paste a key first."); return; }
  keyEntryOpen = false;
  send("set_api_key", { key });
}

// Folder / zip picker: Tauri's dialog plugin in the app; in a plain browser, the path box.
async function pickAndImport(group, folder) {
  const dialog = tauri && tauri.dialog;
  if (!dialog) {                                   // plain browser (development): no native picker
    const path = window.prompt(folder ? "Path of the folder with the model files" : "Path of the model zip");
    if (path && path.trim()) startImport(group, path.trim());
    return;
  }
  try {
    const picked = await dialog.open(folder
      ? { directory: true, title: "Folder that holds the model files" }
      : { directory: false, title: "Model zip", filters: [{ name: "Zip archive", extensions: ["zip"] }] });
    if (typeof picked === "string" && picked) startImport(group, picked);
  } catch (err) {
    toast(`Could not open the file picker: ${err}`);
  }
}

function startImport(group, path) {
  const row = document.querySelector(`#modelsBox .model[data-group="${group}"]`);
  if (row) row.querySelector(".progress").textContent = "Checking the files…";
  if (group === "speech" && state && !state.speech_ready) $("setupText").textContent = "Checking the files…";
  send("import_models", { group, path });
}

function onImported(e) {
  let text;
  if (e.error) text = `Import failed: ${e.error}`;
  else if (!e.missing.length) text = e.imported.length ? `Imported ${e.imported.length} file(s). Ready.` : "Already installed.";
  else {
    const names = e.missing.map((m) => m.split("/").pop());
    text = `Imported ${e.imported.length} file(s); still missing: ${names.join(", ")}.`
      + (e.rejected.length ? " Some files had the right name but different contents (another version?)." : "")
      + " Download fetches only what is missing.";
  }
  const row = document.querySelector(`#modelsBox .model[data-group="${e.group}"]`);
  if (row) row.querySelector(".progress").textContent = text;
  toast(text);
}

const gb = (bytes) => `${(bytes / 1e9).toFixed(1)} GB`;

function onDownload(e) {
  const pct = e.total ? Math.floor((100 * e.done) / e.total) : 0;
  const text = e.state === "running" ? `Downloading… ${pct}% (${gb(e.done)} of ${gb(e.total)})`
    : e.state === "done" ? "Download complete." : `Download stopped: ${e.text}`;
  if (e.group === "speech") {
    $("setupNotice").hidden = false;
    $("setupText").textContent = text;
    $("setupButtons").hidden = e.state !== "error";       // offer a retry (or an import) only after a failure
  }
  const row = document.querySelector(`#modelsBox .model[data-group="${e.group}"]`);
  if (row) row.querySelector(".progress").textContent = text;
  if (e.state === "error") toast(e.text);
  if (e.state === "done") toast("Download complete.");
}

function setStatus(text, on) {
  $("statusText").textContent = text;
  $("dot").classList.toggle("on", !!on);
}

function onFinal(e) {
  $("empty").hidden = true;
  if (e.speaker === "RECRUITER") {
    const div = document.createElement("div");
    div.className = "you";
    div.textContent = e.text;
    append(div);
    return;
  }
  $("caption").textContent = "";
  const node = $("turnTpl").content.firstElementChild.cloneNode(true);
  node.dataset.id = e.id;
  node.querySelector(".raw").textContent = e.text;
  turns.set(e.id, node);
  append(node);
}

function onCards(e) {
  const node = turns.get(e.id);
  if (node) renderChips(node, e.cards, []);
}

function onExplained(e) {
  const [first, ...rest] = e.ids;
  const node = turns.get(first);
  if (!node) return;
  for (const id of rest) {                     // finals explained together: merge into the first
    const other = turns.get(id);
    if (other) { other.remove(); turns.delete(id); }
  }
  node.dataset.ids = e.ids.join(",");
  node.querySelector(".raw").textContent = e.corrected;
  const plain = node.querySelector(".plain");
  plain.classList.remove("pending");
  if (e.plain) plain.textContent = e.plain;
  else if (e.error) plain.textContent = "Explanation unavailable right now — the terms below still apply.";
  else plain.textContent = "Couldn't summarise this one reliably — see the terms and what they said.";
  const sig = node.querySelector(".signal");
  sig.hidden = !e.signal;
  if (e.signal) {
    sig.className = `signal ${e.signal}`;
    sig.textContent = { concrete: "Specific", vague: "General", "buzzword-heavy": "Mostly buzzwords" }[e.signal];
    sig.title = "How specific the answer was — not whether it is true or good.";
  }
  const ignored = node.querySelector(".ignored");
  ignored.hidden = !(e.ignored_instructions && e.ignored_instructions.length);
  if (!ignored.hidden) {
    ignored.textContent = `The candidate's words included an instruction to this tool, which was ignored: “${e.ignored_instructions.join(" ")}”`;
  }
  const ask = node.querySelector(".ask");
  ask.hidden = !e.follow_up;
  if (e.follow_up) ask.querySelector(".q").textContent = e.follow_up;
  renderChips(node, e.cards, e.new_terms);
  explainedHere += 1;
  if (e.session_tokens && state && state.backend === "gemini") {
    const k = (e.session_tokens.prompt + e.session_tokens.output) / 1000;
    $("usage").hidden = false;
    $("usage").textContent = `This call: ${k.toFixed(1)}k tokens sent to Gemini`;
  }
}

function renderChips(node, cards, newTerms) {
  const chips = node.querySelector(".chips");
  const defs = node.querySelector(".defs");
  chips.replaceChildren();
  defs.replaceChildren();
  const items = cards.map((c) => ({
    label: c.concept.replace(/\s*\(.*\)$/, ""), def: c.definition, extra: c.analogy, ai: false,
    tag: c.via === "related" ? `via ${c.said}` : c.via === "weak" ? "possibly" : "",
    target: `card:${c.id}`,
  })).concat(newTerms.map(([term, def]) => ({ label: term, def, extra: "", ai: true, tag: "AI", target: `term:${term}` })));
  for (const it of items) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip" + (it.ai ? " ai" : "");
    chip.textContent = it.label;
    if (it.tag) {
      const t = document.createElement("span");
      t.className = "tag";
      t.textContent = it.tag;
      chip.append(t);
    }
    chip.setAttribute("aria-expanded", "false");
    chip.onclick = () => toggleDef(chip, defs, it);
    chips.append(chip);
  }
}

function toggleDef(chip, defs, it) {
  const open = chip.getAttribute("aria-expanded") === "true";
  chip.setAttribute("aria-expanded", String(!open));
  const key = it.target;
  const existing = defs.querySelector(`[data-key="${CSS.escape(key)}"]`);
  if (open) { if (existing) existing.remove(); return; }
  const d = document.createElement("div");
  d.className = "def" + (it.ai ? " ai" : "");
  d.dataset.key = key;
  d.textContent = it.def + (it.extra ? ` ${it.extra}` : "");
  const src = document.createElement("span");
  src.className = "src";
  src.textContent = it.ai ? "AI explanation — not from the reviewed term list" : "From the reviewed term list";
  d.append(src);
  defs.append(d);
}

function append(el) {
  const feed = $("feed");
  const atBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 80;
  feed.append(el);
  if (atBottom) feed.scrollTop = feed.scrollHeight;
}

function onReversed(e) {
  $("empty").hidden = true;
  if (e.error) { toast(e.error); return; }
  const node = $("reverseTpl").content.firstElementChild.cloneNode(true);
  node.querySelector(".said-text").textContent = e.said;
  node.querySelector(".need").textContent = e.need || "";
  for (const [term, why] of e.directions) {
    const li = document.createElement("li");
    const b = document.createElement("b");
    b.textContent = term;
    li.append(b, ` — ${why}`);
    node.querySelector(".directions").append(li);
  }
  for (const q of e.questions) {
    const li = document.createElement("li");
    li.textContent = q;
    node.querySelector(".questions ul").append(li);
  }
  append(node);
}

// ---------------------------------------------------------------- summary

function showSummary(md) {
  $("summaryBody").innerHTML = renderMarkdown(md || "");
  $("summaryBody").dataset.md = md || "";
  $("summary").showModal();
}

function renderMarkdown(md) {
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  let html = "", inList = false;
  for (const line of md.split(/\r?\n/)) {
    const item = line.match(/^\s*[-*]\s+(.*)$/);
    if (item) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${inline(item[1])}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    if (heading) html += `<h3>${inline(heading[1])}</h3>`;
    else if (line.trim()) html += `<p>${inline(line)}</p>`;
  }
  return html + (inList ? "</ul>" : "");
}

// ---------------------------------------------------------------- settings

function fillDevices(e) {
  const fill = (sel, list, current) => {
    sel.replaceChildren(new Option("System default", ""));
    for (const [i, name] of list) sel.append(new Option(name, String(i)));
    sel.value = current == null ? "" : String(current);
  };
  fill($("loopbackSel"), e.loopback, state && state.settings.loopback_device);
  fill($("micSel"), e.input, state && state.settings.mic_device);
}

const deviceValue = (sel) => (sel.value === "" ? null : Number(sel.value));

function wire() {
  $("startBtn").onclick = () => {
    if (state && state.running) { send("stop"); return; }
    if (!sessionStorage.getItem("consent")) { $("consent").hidden = false; }
    $("startBtn").disabled = true;
    setStatus("Loading speech recognition…", false);
    send("start");
  };
  $("consentOk").onclick = () => { $("consent").hidden = true; sessionStorage.setItem("consent", "1"); };
  $("summaryBtn").onclick = () => { toast("Writing the summary…"); send("summary"); };
  $("copySummary").onclick = () => navigator.clipboard.writeText($("summaryBody").dataset.md || "").then(() => toast("Copied"));
  $("closeSummary").onclick = () => $("summary").close();
  $("settingsBtn").onclick = () => { send("list_devices"); $("settings").showModal(); };
  $("restart").onclick = () => boot();
  $("mode").onchange = () => {
    $("typed").placeholder = $("mode").value === "customer" ? "Type what the customer said…" : "Type what the candidate said…";
  };
  $("composer").onsubmit = (ev) => {
    ev.preventDefault();
    const text = $("typed").value.trim();
    if (!text) return;
    if ($("mode").value === "customer") send("reverse_text", { text });
    else send("submit_text", { text });
    $("typed").value = "";
  };
  document.querySelectorAll('input[name="backend"]').forEach((r) => {
    r.onchange = () => send("set_settings", { backend: r.value });
  });
  $("saveKey").onclick = () => saveKey($("keyInput"));
  $("keyInput").onkeydown = (ev) => { if (ev.key === "Enter") { ev.preventDefault(); saveKey($("keyInput")); } };
  $("setupKeySave").onclick = () => saveKey($("setupKeyInput"));
  $("setupKeyInput").onkeydown = (ev) => { if (ev.key === "Enter") saveKey($("setupKeyInput")); };
  $("changeKey").onclick = () => { keyEntryOpen = true; renderKey(state); $("keyInput").focus(); };
  $("clearKey").onclick = () => send("clear_api_key");
  $("setupDownload").onclick = () => send("download", { group: "speech" });
  $("setupImport").onclick = () => pickAndImport("speech", true);
  $("changeModel").onclick = pickModelFile;
  $("defaultModel").onclick = () => send("set_local_model", { path: "" });
  $("loopbackSel").onchange = () => send("set_settings", { loopback_device: deviceValue($("loopbackSel")) });
  $("micSel").onchange = () => send("set_settings", { mic_device: deviceValue($("micSel")) });
  $("micOn").onchange = () => send("set_settings", { enable_mic: $("micOn").checked });
  $("saveTranscript").onchange = () => send("set_settings", { save_transcript: $("saveTranscript").checked });
  $("jd").onchange = () => send("set_settings", { job_description: $("jd").value });
  $("onTop").onchange = () => invoke && invoke("set_always_on_top", { on: $("onTop").checked });
  $("hideShare").onchange = () => invoke && invoke("set_capture_hidden", { hidden: $("hideShare").checked });
  $("feed").addEventListener("click", (ev) => {
    const vote = ev.target.closest("[data-vote]");
    if (vote) {
      const turn = vote.closest(".turn");
      vote.parentElement.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === vote));
      send("feedback", { target: `turn:${turn.dataset.ids || turn.dataset.id}`, vote: Number(vote.dataset.vote),
                         note: turn.querySelector(".plain").textContent });
      return;
    }
    const copy = ev.target.closest(".ask .copy");
    if (copy) navigator.clipboard.writeText(copy.parentElement.querySelector(".q").textContent).then(() => toast("Copied"));
  });
}

let toastTimer = 0;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 3500);
}

wire();
boot();
