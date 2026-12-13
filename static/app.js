"use strict";
/*
 * The page is drawn from `state`. Every text that comes from a user, a file or
 * the model is inserted with textContent, or sanitized by DOMPurify.
 */

const STORAGE_KEY = "research-assistant.turns";
const EXAMPLES = [
  "What are the key points?",
  "What conclusions does it reach?",
  "Which important terms are defined, and how?",
];

const state = {
  documents: [],     // [{filename, pages, chunks}]
  uploads: [],       // [{id, file, name, status: waiting|sending|reading|failed, percent, error}]
  turns: [],         // [{id, kind: ask|summary, question, scope, status, answer, sources, error}]
  maxUploadMb: 25,
  activeRequest: null,
  uploading: false,
};

const $ = (id) => document.getElementById(id);

/** Create an element: el("p", {className: "x", onclick: fn}, "text", child) */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

/* ── Server ─────────────────────────────────────────────────────────────── */

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Can't reach the server. Check your connection and try again.");
  }
  const data = await response.json().catch((error) => {
    if (error.name === "AbortError") throw error;
    return null;
  });
  if (!response.ok || !data || data.error) {
    throw new Error(data?.error || `The server didn't respond properly (${response.status}). Try again in a moment.`);
  }
  return data;
}

function postJson(path, body, signal) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

/** Load status and documents, retrying while a sleeping server wakes up. */
async function connect(attempt = 0) {
  const banner = $("banner");
  try {
    const [status, list] = await Promise.all([request("/api/status"), request("/api/documents")]);
    state.maxUploadMb = status.max_upload_mb;
    $("maxSize").textContent = status.max_upload_mb;
    banner.hidden = status.api_key_set;
    banner.textContent = "The server has no Gemini API key. Set GOOGLE_API_KEY and restart it.";
    setDocuments(list.documents);
  } catch {
    banner.hidden = false;
    banner.textContent = "Connecting to the server. This can take a minute if it was asleep.";
    setTimeout(connect, Math.min(3000 + attempt * 1000, 10000), attempt + 1);
  }
}

/* ── Small UI helpers ───────────────────────────────────────────────────── */

function notify(message) {
  const notice = el("div", { className: "notice" }, message);
  $("notices").append(notice);
  setTimeout(() => notice.remove(), 5000);
}

function confirmAction(message, actionLabel) {
  const dialog = $("confirmDialog");
  $("confirmText").textContent = message;
  $("confirmYes").textContent = actionLabel;
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true });
  });
}

function setSidebar(open) {
  $("app").classList.toggle("sidebar-open", open);
  if (open) $("closeSidebar").focus();
}

const DOCUMENT_ICON = '<svg viewBox="0 0 24 28" aria-hidden="true"><path class="sheet" d="M2 1.5h13l7 7v18H2z"/><path class="fold" d="M15 1.5v7h7"/><path class="rule" d="M6.5 14h11M6.5 18h11M6.5 22h6"/></svg>';

function documentIcon() {
  const icon = el("span", { className: "document-icon" });
  icon.innerHTML = DOCUMENT_ICON;
  return icon;
}

/* ── Documents ──────────────────────────────────────────────────────────── */

function setDocuments(documents) {
  state.documents = documents;

  const select = $("scope");
  const selected = select.value;
  select.replaceChildren(
    new Option("All documents", ""),
    ...documents.map((doc) => new Option(doc.filename, doc.filename)),
  );
  select.value = documents.some((doc) => doc.filename === selected) ? selected : "";

  $("docCount").textContent = documents.length;
  renderDocuments();
  renderWelcome();
  updateControls();
}

function iconButton(label, onclick) {
  const button = el("button", { type: "button", className: "icon-button", onclick, title: label });
  button.setAttribute("aria-label", label);
  button.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
  return button;
}

function uploadNote(upload) {
  switch (upload.status) {
    case "sending": return `Uploading, ${upload.percent}%`;
    case "reading": return "Reading the document";
    case "failed": return upload.error;
    default: return "Waiting";
  }
}

function renderDocuments() {
  const uploads = state.uploads.map((upload) => {
    const text = el("div", { className: "document-text" },
      el("div", { className: "document-name" }, upload.name),
      el("div", { className: "document-note" }, uploadNote(upload)));
    if (upload.status === "sending") text.append(el("progress", { max: 100, value: upload.percent }));
    if (upload.status === "reading") text.append(el("progress"));
    const row = el("li", { className: `document ${upload.status}` }, documentIcon(), text);
    if (upload.status === "failed") {
      row.append(iconButton(`Dismiss ${upload.name}`, () => {
        state.uploads = state.uploads.filter((item) => item !== upload);
        renderDocuments();
      }));
    }
    return row;
  });

  const documents = state.documents.map((doc) => el("li", { className: "document" },
    documentIcon(),
    el("div", { className: "document-text" },
      el("div", { className: "document-name" }, doc.filename),
      el("div", { className: "document-note" }, `${doc.pages} ${doc.pages === 1 ? "page" : "pages"}`)),
    iconButton(`Remove ${doc.filename}`, () => removeDocument(doc.filename))));

  const rows = [...uploads, ...documents];
  $("documents").replaceChildren(...(rows.length ? rows : [el("li", { className: "empty" }, "None yet.")]));
}

async function removeDocument(filename) {
  if (!await confirmAction(`Remove “${filename}”? You can add it again later.`, "Remove")) return;
  try {
    const data = await request(`/api/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
    setDocuments(data.documents);
  } catch (error) {
    notify(error.message);
  }
}

/* ── Uploads: one file per request, one at a time ───────────────────────── */

function addFiles(fileList) {
  for (const file of fileList) {
    const upload = { id: newId(), file, name: file.name, status: "waiting", percent: 0, error: "" };
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      Object.assign(upload, { status: "failed", error: "Not a PDF file." });
    } else if (file.size > state.maxUploadMb * 1024 * 1024) {
      Object.assign(upload, { status: "failed", error: `Larger than ${state.maxUploadMb} MB.` });
    } else if (file.size === 0) {
      Object.assign(upload, { status: "failed", error: "The file is empty." });
    }
    state.uploads = state.uploads.filter((item) => !(item.status === "failed" && item.name === upload.name));
    state.uploads.push(upload);
  }
  renderDocuments();
  if (window.matchMedia("(max-width: 800px)").matches && state.uploads.length) setSidebar(true);
  runUploads();
}

async function runUploads() {
  if (state.uploading) return;
  state.uploading = true;
  let upload;
  while ((upload = state.uploads.find((item) => item.status === "waiting"))) {
    try {
      const data = await sendFile(upload);
      const result = data.results[0];
      if (!result.success) throw new Error(result.error);
      state.uploads = state.uploads.filter((item) => item !== upload);
      setDocuments(data.documents);
    } catch (error) {
      Object.assign(upload, { status: "failed", error: error.message });
      renderDocuments();
    }
  }
  state.uploading = false;
}

function sendFile(upload) {
  // XMLHttpRequest because fetch can't report upload progress.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const body = new FormData();
    body.append("files", upload.file);
    const show = (status, percent) => {
      if (upload.status === status && upload.percent === percent) return;
      Object.assign(upload, { status, percent });
      renderDocuments();
    };
    xhr.open("POST", "/api/upload");
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) show("sending", Math.round((event.loaded / event.total) * 100));
    };
    xhr.upload.onload = () => show("reading", 100);
    xhr.onerror = () => reject(new Error("Upload interrupted. Check your connection and add the file again."));
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* handled below */ }
      if (xhr.status === 200 && data?.results?.length) resolve(data);
      else reject(new Error(data?.error || `The server couldn't process this file (${xhr.status}).`));
    };
    show("sending", 0);
    xhr.send(body);
  });
}

/* ── Conversation ───────────────────────────────────────────────────────── */

function saveTurns() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.turns.slice(-50)));
  } catch { /* storage full or blocked: the chat still works, it just isn't kept */ }
}

function loadTurns() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (!Array.isArray(saved)) return;
    state.turns = saved.filter((turn) => turn && turn.id && typeof turn.question === "string");
    for (const turn of state.turns) {
      if (turn.status === "pending") turn.status = "stopped";
    }
  } catch { /* nothing usable saved */ }
}

function startTurn(kind, question) {
  if (state.activeRequest) return;
  if (!state.documents.length) {
    notify("Add a PDF first.");
    return;
  }
  const turn = { id: newId(), kind, question, scope: $("scope").value, status: "pending", answer: "", sources: [], error: "" };
  state.turns.push(turn);
  $("turns").append(renderTurn(turn));
  renderWelcome();
  runTurn(turn);
}

async function runTurn(turn) {
  const controller = new AbortController();
  state.activeRequest = controller;
  Object.assign(turn, { status: "pending", error: "" });
  saveTurns();
  refreshTurn(turn);
  updateControls();
  $(`turn-${turn.id}`).scrollIntoView({ block: "start" });

  try {
    if (turn.kind === "summary") {
      const data = await postJson("/api/summarize", { source: turn.scope || null }, controller.signal);
      Object.assign(turn, { status: "done", answer: data.summary, sources: [] });
    } else {
      const data = await postJson("/api/ask", {
        question: turn.question,
        source: turn.scope || null,
        history: historyBefore(turn),
      }, controller.signal);
      Object.assign(turn, { status: "done", answer: data.answer, sources: data.sources || [] });
    }
  } catch (error) {
    if (error.name === "AbortError") turn.status = "stopped";
    else Object.assign(turn, { status: "failed", error: error.message });
  }

  state.activeRequest = null;
  updateControls();
  if (!state.turns.includes(turn)) return; // the chat was cleared meanwhile
  saveTurns();
  const box = $(`turn-${turn.id}`).getBoundingClientRect();
  const view = $("thread").getBoundingClientRect();
  const stillWatching = box.top < view.bottom && box.bottom > view.top;
  refreshTurn(turn);
  if (stillWatching) $(`turn-${turn.id}`).scrollIntoView({ block: "start" });
}

function historyBefore(turn) {
  return state.turns
    .slice(0, state.turns.indexOf(turn))
    .filter((item) => item.status === "done")
    .slice(-4)
    .flatMap((item) => [
      { role: "user", content: item.question },
      { role: "assistant", content: item.answer },
    ]);
}

function refreshTurn(turn) {
  $(`turn-${turn.id}`)?.replaceWith(renderTurn(turn));
}

function renderTurn(turn) {
  const body = el("div", { className: "turn-body" });
  const actions = el("div", { className: "turn-actions" });
  const action = (label, onclick) => {
    const button = el("button", { type: "button", className: "text-button", onclick }, label);
    actions.append(button);
    return button;
  };

  if (turn.status === "pending") {
    body.append(el("div", { className: "waiting" }, turn.kind === "summary" ? "Reading and summarizing" : "Searching your documents"));
  } else if (turn.status === "done") {
    body.append(renderAnswer(turn));
    if (turn.sources.length) {
      const count = turn.sources.length;
      action(`Show ${count} source ${count === 1 ? "passage" : "passages"}`, () => showPassages(turn));
    }
    action("Copy", () => copyText(turn.answer));
  } else {
    body.append(turn.status === "failed"
      ? el("div", { className: "failure" }, turn.error)
      : el("p", { className: "turn-scope" }, "Stopped before an answer arrived."));
    action("Try again", () => {
      if (state.activeRequest) return notify("Wait for the current answer to finish.");
      if (!state.documents.length) return notify("Add a PDF first.");
      runTurn(turn);
    });
  }
  if (actions.childElementCount) body.append(actions);

  return el("article", { className: "turn", id: `turn-${turn.id}` },
    el("div", { className: "turn-question" }, turn.question),
    turn.scope ? el("div", { className: "turn-scope" }, `In ${turn.scope}`) : null,
    body);
}

/* ── Answers and citations ──────────────────────────────────────────────── */

function renderAnswer(turn) {
  const container = el("div", { className: "answer" });
  container.innerHTML = DOMPurify.sanitize(marked.parse(turn.answer, { gfm: true }), {
    FORBID_TAGS: ["img", "style", "form", "input", "button", "iframe", "video", "audio"],
    FORBID_ATTR: ["style", "class", "id"],
  });
  for (const link of container.querySelectorAll("a")) {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  if (turn.sources.length) linkCitations(container, turn);
  return container;
}

/** Turn "[Source 1]" and "[Source 1, Source 3]" into buttons, outside code. */
function linkCitations(container, turn) {
  const pattern = /\[\s*Sources?\s+\d+(?:\s*(?:,|;|&|and)\s*(?:Sources?\s+)?\d+)*\s*\]/gi;
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement.closest("code, a")) nodes.push(walker.currentNode);
  }
  for (const node of nodes) {
    const text = node.data;
    const parts = [];
    let end = 0;
    for (const match of text.matchAll(pattern)) {
      const numbers = match[0].match(/\d+/g).map(Number);
      if (!numbers.every((number) => turn.sources.some((source) => source.index === number))) continue;
      parts.push(text.slice(end, match.index));
      for (const number of numbers) {
        const button = el("button", { type: "button", className: "cite", onclick: () => showPassages(turn, number) }, String(number));
        button.setAttribute("aria-label", `Show source ${number}`);
        parts.push(button);
      }
      end = match.index + match[0].length;
    }
    if (end) node.replaceWith(...parts, text.slice(end));
  }
}

/** PDFs break lines mid-sentence; rejoin a line when the next one starts in lower case. */
const joinLines = (text) => text.replace(/\s*\n\s*(?=\p{Ll})/gu, " ");

function showPassages(turn, current = null) {
  $("passageList").replaceChildren(...turn.sources.map((source) =>
    el("li", { className: source.index === current ? "passage current" : "passage" },
      el("div", { className: "passage-head" },
        el("span", { className: "number" }, String(source.index)),
        el("span", {}, `${source.source}, page ${source.page}`)),
      el("div", { className: "passage-text" }, joinLines(source.snippet)))));
  $("passages").hidden = false;
  const target = $("passageList").querySelector(".current");
  if (target) target.scrollIntoView({ block: "start" });
  else $("passageList").scrollTop = 0;
}

/* ── Welcome, composer, chat actions ────────────────────────────────────── */

/** A page with one highlighted passage, linked to the answer that cites it. */
const WELCOME_PICTURE = `<svg viewBox="0 0 320 170" aria-hidden="true">
  <g class="back"><path d="M44 22h84l22 22v118H44z" transform="rotate(-5 97 92)"/></g>
  <g class="sheet"><path d="M50 14h84l24 24v124H50z"/><path class="fold" d="M134 14v24h24"/></g>
  <path class="rule" d="M66 36h44M66 52h74M66 64h66M66 112h76M66 124h58M66 136h70M66 148h36"/>
  <path class="mark" d="M62 75h84v22H62z"/>
  <path class="marked-rule" d="M66 81.500h74M66 91h52"/>
  <path class="link" d="M148 86c28 0 22-24 46-24"/>
  <rect class="reply" x="194" y="34" width="112" height="76" rx="10"/>
  <path class="rule" d="M208 52h78M208 64h50M208 80h84M208 92h40"/>
  <rect class="mark" x="263" y="57" width="18" height="14" rx="3"/>
</svg>`;

function renderWelcome() {
  const welcome = $("welcome");
  welcome.hidden = state.turns.length > 0;
  if (welcome.hidden) return;
  welcome.classList.toggle("first-visit", !state.documents.length);
  if (!state.documents.length) {
    const picture = el("div", { className: "welcome-picture" });
    picture.innerHTML = WELCOME_PICTURE;
    welcome.replaceChildren(
      picture,
      el("h2", {}, "Ask questions about your PDFs"),
      el("p", {}, "Add a document, then ask in your own words. Each answer links to the passages it came from, so you can check it."),
      el("button", { type: "button", className: "button primary", onclick: () => $("fileInput").click() }, "Choose a PDF"));
    return;
  }
  welcome.replaceChildren(
    el("h2", {}, "What would you like to know?"),
    el("p", {}, "Type a question below, or start with one of these."),
    el("ul", {}, ...EXAMPLES.map((text) =>
      el("li", {}, el("button", { type: "button", className: "example", onclick: () => startTurn("ask", text) }, text)))));
}

function updateControls() {
  const busy = Boolean(state.activeRequest);
  const ready = state.documents.length > 0;
  const send = $("sendButton");
  send.textContent = busy ? "Stop" : "Ask";
  send.disabled = !busy && (!ready || !$("question").value.trim());
  $("summarizeButton").disabled = busy || !ready;
}

function fitQuestion() {
  const input = $("question");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
}

function submitQuestion() {
  const input = $("question");
  const question = input.value.trim();
  if (!question || state.activeRequest) return;
  if (!state.documents.length) {
    notify("Add a PDF first.");
    return;
  }
  input.value = "";
  fitQuestion();
  startTurn("ask", question);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    notify("Copied");
  } catch {
    notify("Your browser blocked copying. Select the text and copy it instead.");
  }
}

function exportChat() {
  const done = state.turns.filter((turn) => turn.status === "done");
  if (!done.length) {
    notify("There are no answers to export yet.");
    return;
  }
  const text = done.map((turn) => {
    const sources = turn.sources.map((source) => `${source.index}. ${source.source}, page ${source.page}`).join("\n");
    return `## ${turn.question}\n\n${turn.answer}${sources ? `\n\nSources:\n\n${sources}` : ""}`;
  }).join("\n\n---\n\n");
  const url = URL.createObjectURL(new Blob([`# Research chat\n\n${text}\n`], { type: "text/markdown" }));
  el("a", { href: url, download: "research-chat.md" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function clearChat() {
  if (!state.turns.length) {
    notify("The chat is already empty.");
    return;
  }
  if (!await confirmAction("Clear the whole chat? Your documents stay.", "Clear chat")) return;
  state.activeRequest?.abort();
  state.turns = [];
  saveTurns();
  $("turns").replaceChildren();
  $("passages").hidden = true;
  renderWelcome();
  setSidebar(false);
}

/* ── Wiring ─────────────────────────────────────────────────────────────── */

$("addButton").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", (event) => {
  const files = [...event.target.files];
  event.target.value = ""; // lets the same file be chosen again
  addFiles(files);
});
$("openSidebar").addEventListener("click", () => setSidebar(true));
$("closeSidebar").addEventListener("click", () => setSidebar(false));
$("scrim").addEventListener("click", () => setSidebar(false));
$("closePassages").addEventListener("click", () => { $("passages").hidden = true; });
$("exportButton").addEventListener("click", exportChat);
$("clearButton").addEventListener("click", clearChat);
$("summarizeButton").addEventListener("click", () => {
  startTurn("summary", $("scope").value ? "Summarize this document" : "Summarize all documents");
});

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.activeRequest) state.activeRequest.abort();
  else submitQuestion();
});
$("question").addEventListener("input", () => { fitQuestion(); updateControls(); });
$("question").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  submitQuestion(); // Enter never stops a running answer; only the button does
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || $("confirmDialog").open) return;
  if (!$("passages").hidden) $("passages").hidden = true;
  else setSidebar(false);
});

const hasFiles = (event) => event.dataTransfer?.types.includes("Files");
document.addEventListener("dragover", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  $("dropzone").hidden = false;
});
document.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) $("dropzone").hidden = true;
});
document.addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  $("dropzone").hidden = true;
  addFiles([...event.dataTransfer.files]);
});

loadTurns();
$("turns").replaceChildren(...state.turns.map(renderTurn));
renderDocuments();
renderWelcome();
updateControls();
connect();
if (state.turns.length) $("thread").scrollTop = $("thread").scrollHeight;
