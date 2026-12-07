"use strict";

const alpacaPanels = document.querySelector(".alpaca-panels");
const alpacaPicker = document.querySelector(".alpaca-picker");
const alpacaButtons = [...alpacaPicker.querySelectorAll("button")];
function updateAlpacaPicker() {
  const selected = [...alpacaPanels.children].findIndex(panel =>
    Math.abs(panel.offsetLeft - alpacaPanels.scrollLeft) <= alpacaPanels.clientWidth / 2);
  if (selected < 0) return;
  alpacaButtons.forEach((button, index) => button.setAttribute("aria-pressed", String(index === selected)));
}
alpacaPanels.addEventListener("scroll", updateAlpacaPicker, {passive: true});
new ResizeObserver(updateAlpacaPicker).observe(alpacaPanels);
alpacaButtons.forEach((button, index) => {
  const panel = alpacaPanels.children[index];
  button.addEventListener("click", () => {
    const behavior = matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth";
    alpacaPanels.scrollTo({left: panel.offsetLeft, behavior});
  });
});
alpacaPicker.hidden = false;

for (const placeholder of document.querySelectorAll("[data-resource]")) {
  const url = resourceLinks[placeholder.dataset.resource];
  if (!url || !/^https?:\/\//i.test(url)) continue;
  const link = document.createElement("a");
  link.className = placeholder.className;
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.append(...placeholder.childNodes);
  placeholder.replaceWith(link);
}

const menuButton = document.querySelector(".nav-toggle");
const nav = document.querySelector(".topnav");
function closeMenu() {
  menuButton.setAttribute("aria-expanded", "false");
  menuButton.setAttribute("aria-label", "Open navigation");
  nav.classList.remove("open");
}
menuButton.addEventListener("click", () => {
  const open = nav.classList.toggle("open");
  menuButton.setAttribute("aria-expanded", String(open));
  menuButton.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
});
document.addEventListener("click", event => {
  if (!event.target.closest(".site-header") || event.target.closest(".site-header a")) closeMenu();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && nav.classList.contains("open")) {
    closeMenu();
    menuButton.focus();
  }
});
const sectionLinks = [...nav.querySelectorAll("[data-section]"), document.querySelector(".cite-top")];
const sections = sectionLinks.map(link => document.querySelector(link.hash));
function markSection() {
  const line = window.innerHeight * 0.24;
  let current = 0;
  sections.forEach((section, index) => {
    if (section.getBoundingClientRect().top < line) current = index;
  });
  if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 3) current = sections.length - 1;
  sectionLinks.forEach((link, index) => {
    link.classList.toggle("active", index === current);
    if (index === current) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}
let scheduled = false;
window.addEventListener("scroll", () => {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { markSection(); scheduled = false; });
}, {passive: true});
markSection();

// Keep author links in one place so edits to the byline also reach the dialog.
const byline = document.querySelector(".hero .authors");
document.querySelector(".dialog-auth").append(...[...byline.children].map(line => line.cloneNode(true)));

function openDialog(dialog) {
  dialog.showModal();
  document.body.classList.add("modal-open");
}
for (const trigger of document.querySelectorAll("[data-dialog]")) {
  trigger.addEventListener("click", () => openDialog(document.getElementById(trigger.dataset.dialog)));
}
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => document.body.classList.remove("modal-open"));
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
}
function showImage(url, title, description) {
  const img = document.getElementById("large-image");
  img.src = url;
  img.alt = description;
  document.getElementById("image-title").textContent = title;
  document.getElementById("original-image").href = url;
  openDialog(document.getElementById("image-dialog"));
}
for (const link of document.querySelectorAll("[data-figure]")) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    showImage(link.href, link.dataset.figure, link.querySelector("img").alt);
  });
}

let task = benchmarkTasks[0];
const taskTabs = [...document.querySelectorAll("[data-task]")];
const player = document.getElementById("sample-video");
const futureVideoNote = document.getElementById("future-video-note");
const answerBox = document.getElementById("answer-box");

function showVideo(example) {
  player.setAttribute("aria-label", task.title + " example");
  if (player.getAttribute("src") === example.video) return;

  const wasPlaying = !player.paused;
  player.pause();
  player.poster = example.poster;
  player.src = example.video;
  if (wasPlaying) {
    // Switching examples preserves playback when allowed by the browser.
    player.play().catch(() => {});
  }
}
function updateSample() {
  const example = task.example;
  const isPrediction = task.id === "future";
  futureVideoNote.hidden = !isPrediction;
  answerBox.open = !isPrediction;
  document.getElementById("task-title").textContent = task.title;
  document.getElementById("sample-kind").textContent = task.kind;
  document.getElementById("task-count").textContent = task.count.toLocaleString("en-US") + " instructions · " + task.testCount + " test items";
  document.getElementById("question-text").textContent = example.question;
  const options = document.getElementById("question-options");
  options.replaceChildren(...example.options.map(value => {
    const li = document.createElement("li");
    li.textContent = value;
    return li;
  }));
  options.hidden = !example.options.length;
  document.getElementById("answer-text").textContent = example.answer;
  showVideo(example);
}
function selectTask(tab) {
  task = benchmarkTasks.find(item => item.id === tab.dataset.task);
  taskTabs.forEach(t => {
    t.setAttribute("aria-selected", String(t === tab));
    t.tabIndex = t === tab ? 0 : -1;
  });
  document.getElementById("task-panel").setAttribute("aria-labelledby", tab.id);
  updateSample();
}
taskTabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTask(tab));
  tab.addEventListener("keydown", event => {
    const count = taskTabs.length;
    const keys = {ArrowRight: (index + 1) % count, ArrowLeft: (index + count - 1) % count, Home: 0, End: count - 1};
    if (!(event.key in keys)) return;
    event.preventDefault();
    const next = taskTabs[keys[event.key]];
    next.focus();
    selectTask(next);
  });
});
updateSample();

const methods = [
  {name:"SatMind-8B", setting:"Fine-tuned", d:[59.03,51.46,53.06], q:[81.42,50.87,91.02,74.56]},
  {name:"EarthDial-4B", setting:"Fine-tuned", d:[57.43,33.31,48.11], q:[81.37,33.68,88.95,68.15]},
  {name:"RSUniVLM-1B", setting:"Fine-tuned", d:[47.06,38.73,41.01], q:[75.97,30.43,85.41,64.09]},
  {name:"Gemini-3.1-Pro", setting:"Zero-shot", d:[21.94,15.95,30.69], q:[59.23,34.82,72.61,55.68]},
  {name:"Artemis-8B", setting:"Fine-tuned", d:[31.34,26.76,31.67], q:[29.38,26.02,38.64,31.40]},
  {name:"VideoLLaMA2-7B", setting:"Fine-tuned", d:[38.36,23.99,31.93], q:[36.77,32.68,38.39,35.96]},
  {name:"InternVL3.5-8B", setting:"Zero-shot", d:[34.96,16.35,30.20], q:[50.06,26.71,51.82,42.93]},
  {name:"GPT-4o", setting:"Zero-shot", d:[35.41,16.52,26.02], q:[60.28,22.53,45.80,42.89]},
  {name:"Qwen3-VL-8B", setting:"Zero-shot", d:[37.11,15.69,23.64], q:[58.65,24.97,46.48,43.39]},
  {name:"VideoLLaMA2-7B", setting:"Zero-shot", d:[27.05,17.10,21.57], q:[28.40,24.90,27.20,26.84]},
  {name:"VideoRefer-7B", setting:"Zero-shot", d:[19.36,18.49,21.43], q:[29.73,22.88,26.53,26.38]},
  {name:"MemTrackSeq + rules", setting:"Trajectory-only control", q:[67.60,42.16,35.45,48.31]},
  {name:"Qwen2.5-VL-7B (tracks)", setting:"Trajectory-only control", q:[72.33,45.78,62.44,60.20]}
];
let metric = "d";
let expanded = false;
const showAll = document.getElementById("show-all");
function updateScores() {
  const table = document.getElementById("scores");
  const isOpen = metric === "d";
  const labels = isOpen ? ["METEOR","ROUGE-L","Overall TE (%)"] : ["Start–end (%)","Direction (%)","Attribute (%)","Overall accuracy (%)"];
  table.replaceChildren();
  table.setAttribute("aria-label", isOpen ? "SatMind-Bench open-ended generation results" : "SatMind-Bench multiple-choice accuracy");
  const header = table.createTHead().insertRow();
  ["Model","Setting",...labels].forEach(name => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = name;
    header.append(th);
  });
  const body = table.createTBody();
  const available = methods.filter(method => method[metric]);
  const rows = expanded ? available : available.slice(0,4);
  for (const method of rows) {
    const row = body.insertRow();
    if (method === methods[0]) row.className = "ours";
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = method.name;
    row.append(th);
    row.insertCell().textContent = method.setting;
    for (const value of method[metric]) row.insertCell().textContent = value.toFixed(2);
  }
  document.getElementById("metric-note").textContent = isOpen ?
    "Overall TE gives equal weight to seven scores. Description and prediction are each scored on target correspondence, spatial trajectory description, and hallucination detection. Prediction is also scored on future-motion consistency. METEOR and ROUGE-L measure overlap with the reference text." :
    "Overall accuracy weights the three tasks by their test counts: 861 start–end questions, 861 direction questions, and 880 trajectory-attribute questions.";
  showAll.textContent = expanded ? "Show fewer comparisons" : `Show all ${available.length} settings`;
  showAll.setAttribute("aria-expanded", String(expanded));
  document.querySelectorAll("[data-result]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.result === metric)));
}
document.querySelectorAll("[data-result]").forEach(button => button.addEventListener("click", () => {
  metric = button.dataset.result;
  updateScores();
}));
showAll.addEventListener("click", () => { expanded = !expanded; updateScores(); });
updateScores();

const copyButton = document.getElementById("copy-citation");
let resetCopy;
copyButton.addEventListener("click", async () => {
  const text = document.getElementById("bib").textContent;
  let success = false;
  try {
    await navigator.clipboard.writeText(text);
    success = true;
  } catch {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById("bib"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    try { success = document.execCommand("copy"); } catch { /* The citation stays selected for manual copying. */ }
    if (success) selection.removeAllRanges();
  }
  copyButton.querySelector("span").textContent = success ? "Copied" : "Text selected";
  document.getElementById("copy-status").textContent = success ? "BibTeX copied." : "BibTeX selected. Use your device’s copy command.";
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => { copyButton.querySelector("span").textContent = "Copy BibTeX"; }, 2400);
});
