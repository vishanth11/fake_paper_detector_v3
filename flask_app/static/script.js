// ════════════════════════════════════════════════════════════════
// PaperGuard — frontend logic
// ════════════════════════════════════════════════════════════════

const MIN_CHARS = 50;

let activeTab = "paste";
let extractedText = "";   // text pulled from an uploaded file (editable preview)
let selectedFile = null;

// ── Element refs ───────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

const abstractEl   = $("abstract");
const wcEl         = $("wc");
const ccEl         = $("cc");

const dropzone     = $("dropzone");
const fileInput    = $("file-input");
const fileCard     = $("file-card");
const fileName     = $("file-name");
const fileSub      = $("file-sub");
const fileRemove   = $("file-remove");
const uploadProg   = $("upload-progress");
const uploadProgTx = $("upload-progress-text");
const previewBox   = $("preview-box");
const previewText  = $("preview-text");
const previewWc    = $("preview-wc");

const errorBox     = $("error-box");
const errorText    = $("error-text");
const sbtn         = $("sbtn");

const resultSection = $("result-section");

// ── Tabs ────────────────────────────────────────────────────────
function switchTab(tab) {
  activeTab = tab;
  $("tab-paste").classList.toggle("active", tab === "paste");
  $("tab-upload").classList.toggle("active", tab === "upload");
  $("tab-paste").setAttribute("aria-selected", tab === "paste");
  $("tab-upload").setAttribute("aria-selected", tab === "upload");
  $("panel-paste").classList.toggle("active", tab === "paste");
  $("panel-upload").classList.toggle("active", tab === "upload");
  hideError();
}
window.switchTab = switchTab;

// ── Word / char counter (paste panel) ─────────────────────────
abstractEl.addEventListener("input", () => {
  const text = abstractEl.value.trim();
  wcEl.textContent = text ? text.split(/\s+/).length : 0;
  ccEl.textContent = abstractEl.value.length;
});

// ── Dropzone interactions ──────────────────────────────────────
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); e.stopPropagation();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); e.stopPropagation();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files && files.length) handleFile(files[0]);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length) handleFile(fileInput.files[0]);
});

fileRemove.addEventListener("click", (e) => {
  e.stopPropagation();
  resetUpload();
});

previewText.addEventListener("input", () => {
  extractedText = previewText.innerText;
  const wc = extractedText.trim() ? extractedText.trim().split(/\s+/).length : 0;
  previewWc.textContent = `${wc} word${wc === 1 ? "" : "s"}`;
});

function resetUpload() {
  selectedFile = null;
  extractedText = "";
  fileInput.value = "";
  fileCard.classList.remove("show");
  previewBox.classList.remove("show");
  uploadProg.classList.remove("show");
  hideError();
}

function fmtBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

const ICONS = {
  pdf:  `<svg width="20" height="20" viewBox="0 0 20 20" fill="none"><path d="M5 2h7l4 4v12H5z" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M12 2v4h4" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>`,
  docx: `<svg width="20" height="20" viewBox="0 0 20 20" fill="none"><path d="M5 2h7l4 4v12H5z" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M12 2v4h4" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>`,
  txt:  `<svg width="20" height="20" viewBox="0 0 20 20" fill="none"><path d="M5 2h7l4 4v12H5z" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M12 2v4h4" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>`,
};

const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ALLOWED_EXT = ["pdf", "docx", "txt"];

function handleFile(file) {
  hideError();
  const ext = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";

  if (!ALLOWED_EXT.includes(ext)) {
    showError(`'.${ext || "unknown"}' files aren't supported. Please upload a PDF, DOCX, or TXT file.`);
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    showError("File is too large. Maximum allowed size is 10 MB.");
    return;
  }
  if (file.size === 0) {
    showError("The selected file is empty.");
    return;
  }

  selectedFile = file;
  fileName.textContent = file.name;
  fileSub.textContent = `${ext.toUpperCase()} · ${fmtBytes(file.size)}`;
  $("file-icon").innerHTML = ICONS[ext] || ICONS.txt;
  fileCard.classList.add("show");
  previewBox.classList.remove("show");

  uploadFile(file);
}

async function uploadFile(file) {
  uploadProg.classList.add("show");
  uploadProgTx.textContent = "Extracting text…";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/extract", { method: "POST", body: formData });
    const data = await res.json();

    uploadProg.classList.remove("show");

    if (!res.ok || data.error) {
      showError(data.error || "Couldn't extract text from this file.");
      previewBox.classList.remove("show");
      return;
    }

    extractedText = data.text;
    previewText.innerText = data.text;
    previewWc.textContent = `${data.word_count} word${data.word_count === 1 ? "" : "s"}`;
    previewBox.classList.add("show");
  } catch (err) {
    uploadProg.classList.remove("show");
    showError("Couldn't reach the server while extracting this file. Please try again.");
  }
}

// ── Error helpers ──────────────────────────────────────────────
function showError(msg) {
  errorText.textContent = msg;
  errorBox.classList.add("show");
}
function hideError() {
  errorBox.classList.remove("show");
}

// ── Analyse ─────────────────────────────────────────────────────
function getCurrentText() {
  if (activeTab === "paste") return abstractEl.value.trim();
  return (extractedText || "").trim();
}

async function analyse() {
  hideError();
  const text = getCurrentText();

  if (activeTab === "upload" && !selectedFile) {
    showError("Please upload a file first.");
    return;
  }
  if (text.length < MIN_CHARS) {
    showError(`Please provide at least ${MIN_CHARS} characters of text to analyse (currently ${text.length}).`);
    return;
  }

  sbtn.disabled = true;
  const originalLabel = sbtn.innerHTML;
  sbtn.innerHTML = `<span class="spinner" style="border-top-color:#052A26;border-color:rgba(5,42,38,0.3);border-top-color:#052A26"></span> Analysing…`;

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();

    if (!res.ok || data.error) {
      showError(data.error || "Something went wrong while analysing this text.");
      return;
    }

    renderResult(data);
  } catch (err) {
    showError("Couldn't reach the server. Please check your connection and try again.");
  } finally {
    sbtn.disabled = false;
    sbtn.innerHTML = originalLabel;
  }
}
window.analyse = analyse;

function renderResult(d) {
  const head = $("result-head");
  head.classList.remove("is-ai", "is-human");
  head.classList.add(d.is_ai ? "is-ai" : "is-human");

  const title = $("verdict-title");
  title.classList.remove("ai", "human");
  title.classList.add(d.is_ai ? "ai" : "human");
  title.innerHTML = d.is_ai
    ? `<svg width="22" height="22" viewBox="0 0 20 20" fill="none"><circle cx="10" cy="10" r="8.5" stroke="currentColor" stroke-width="1.5"/><path d="M10 6v5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="10" cy="13.6" r="1" fill="currentColor"/></svg> AI-Generated`
    : `<svg width="22" height="22" viewBox="0 0 20 20" fill="none"><circle cx="10" cy="10" r="8.5" stroke="currentColor" stroke-width="1.5"/><path d="M6.5 10.2 9 12.7l5-5.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg> Human-Written`;

  $("confidence-num").textContent = `${d.confidence}%`;
  $("confidence-tier").textContent = d.tier;

  $("prob-human-label").textContent = `${d.prob_human}%`;
  $("prob-ai-label").textContent = `${d.prob_ai}%`;
  $("prob-bar-human").style.width = `${d.prob_human}%`;
  $("prob-bar-ai").style.width = `${d.prob_ai}%`;

  $("stat-words").textContent = d.word_count;
  $("stat-chars").textContent = d.char_count;
  $("stat-ai-signals").textContent = d.ai_signals;
  $("stat-human-signals").textContent = d.human_signals;
  $("row-ai-signals").textContent = d.ai_signals;
  $("row-human-signals").textContent = d.human_signals;

  resultSection.classList.add("show");
  resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ── Clear ───────────────────────────────────────────────────────
function clearAll() {
  abstractEl.value = "";
  wcEl.textContent = "0";
  ccEl.textContent = "0";
  resetUpload();
  hideError();
  resultSection.classList.remove("show");
}
window.clearAll = clearAll;
