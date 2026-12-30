// Model-free checks of the dashboard page's own logic: its script runs in a stub page with a fake API, no browser and
// no model. Usage: node Tests/dashboard-checks.mjs page.html (the page as `GET /dashboard` serves it).
import { readFileSync } from "node:fs";
import vm from "node:vm";

const script = /<script>\n([\s\S]*?)<\/script>/.exec(readFileSync(process.argv[2], "utf8"))[1];
const noop = () => {};
// Anything the art and layout code asks of a canvas or a style answers harmlessly.
const deep = new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 1 : k === "then" ? undefined : deep, apply: () => deep, set: () => true });
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, { id, hidden: false, disabled: false, value: "", textContent: "", innerHTML: "", max: "", dataset: {},
    style: { setProperty: noop }, classList: { toggle: noop, add: noop, remove: noop, contains: () => false },
    listeners: {}, addEventListener(type, fn) { this.listeners[type] = fn; }, click() { return this.listeners.click && this.listeners.click({ target: this }); }, open: false, children: [], lastChild: {}, appendChild: noop, append: noop, prepend: noop, remove: noop, contains: () => false, closest: () => null, scrollIntoView: noop, showModal() { this.open = true; }, close() { this.open = false; }, querySelector: () => null, querySelectorAll: () => [], focus: noop,
    attrs: {}, setAttribute(k, v) { this.attrs[k] = String(v); }, toggleAttribute(k, on) { if (on) this.attrs[k] = ""; else delete this.attrs[k]; },
    getAttribute(k) { return this.attrs[k] ?? null; }, hasAttribute(k) { return k in this.attrs; }, removeAttribute(k) { delete this.attrs[k]; }, getContext: () => deep, getBoundingClientRect: () => ({ width: 375, height: 200, left: 0, top: 0 }), clientWidth: 375, clientHeight: 200 });
  return elements.get(id);
}
// The API: each path's answer, and every request the page sent.
const routes = {}, sent = [];
const answer = (body, status = 200) => ({ ok: status < 300, status, json: async () => body });
let unreachable = false;
async function fetch(path, options = {}) {
  if (unreachable) throw new TypeError("Failed to fetch");
  sent.push({ path, method: options.method || "GET", body: options.body, headers: options.headers || {}, signal: options.signal });
  const key = Object.keys(routes).find((k) => path === k || path.startsWith(k + "?"));
  if (key && typeof routes[key] === "function") return routes[key](path, options);
  return key ? answer(...[].concat(routes[key])) : answer({ error: { message: "not here" } }, 404);
}
let confirmAnswer = false, confirmed = [], delays = [];
const context = vm.createContext({
  document: { getElementById: element, documentElement: {}, querySelectorAll: () => [], addEventListener: noop, hidden: false, body: {}, activeElement: null, createElement: () => element("made-" + elements.size) },
  MutationObserver: class { observe() {} },
  window: { addEventListener: noop, devicePixelRatio: 2, innerWidth: 375, scrollTo: noop }, location: { hash: "", pathname: "/dashboard", hostname: "127.0.0.1", origin: "http://127.0.0.1", reloads: 0, reload() { this.reloads += 1; } },
  history: { replaceState: noop }, sessionStorage: { getItem: () => null, setItem: noop }, localStorage: { items: {}, getItem(k) { return this.items[k] ?? null; }, setItem(k, v) { this.items[k] = String(v); } }, matchMedia: () => ({ matches: false, addEventListener: noop }),
  getComputedStyle: () => ({ getPropertyValue: () => "0, 0, 0" }), requestAnimationFrame: noop, cancelAnimationFrame: noop, setTimeout: (f, delay) => { delays.push(delay); return 0; }, clearTimeout: noop,
  setInterval: () => 0, clearInterval: noop, performance: { now: () => 0 }, URLSearchParams, CSS: { escape: (s) => s }, fetch,
  AbortSignal: { timeout: (milliseconds) => ({ milliseconds }) },
});
// The page's own question dialog (`ask`) answers as `confirmAnswer` says and records what it asked; the page calls no
// native confirm (there is none here to call).
element("ask").showModal = function () { this.open = true; confirmed.push(this.dataset.asked); element(confirmAnswer ? "ask-yes" : "ask-no").click(); };
const run = (code) => vm.runInContext(code, context);
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r)); };
let failures = 0;
const check = (ok, what) => { console.log((ok ? "ok    " : "FAIL  ") + what); if (!ok) failures += 1; };

// GLM runs (its engine has no plan previews); Qwen was added earlier. `v1/jobs` still reports that finished add.
routes["v1/status"] = { status: "ready", version: "2.3.1-dev", model: { name: "GLM-5.3-Flash", fingerprint: "glm" }, requests: { recent: [] },
  settings: { context: { value: "32k", source: "config" }, quality: { value: "exact", source: "config" } }, quality_levels: ["exact", "dynamic", "fast"], mac: { gpu: "Apple M2 Pro", memory_bytes: 34359738368 } };
routes["v1/models"] = { data: [{ id: "glm-5.3-flash", origami: { model: "glm-5.3-flash", setting: "glm-5.3-flash", default: true } },
  { id: "qwen3.8-flash-next-4bit", origami: { model: "qwen3.8-flash-next-4bit", setting: "qwen3.8-flash-next-4bit" } }] };
routes["v1/models/found"] = { models: [], unreadable: [] };
const addJob = (state, started) => ({ job: { kind: "add", title: "Adding qwen3.8-flash-next-4bit", state, stage: state === "running" ? "Starting" : "done",
  lines: [], seconds: 0, started, ...(state === "done" ? { percent: 1, added: "qwen3.8-flash-next-4bit" } : {}) } });
routes["v1/jobs"] = addJob("done", 1000);
run(script);
await settle(); await run("refresh()"); await settle();
check(run("modelChoice") === "glm-5.3-flash", "a job that ended before the page loaded does not choose its model");
check(/it is under Models\.$/.test(element("job-stage").textContent), "it still shows its result line, without claiming a choice");
run('$("quality").value = "1"; dialMoved()');
check(run("JSON.stringify(changes())") === '{"quality":"dynamic"}', "Apply after a quality move sends only the quality");
// The quality dial offers only the running model's levels; a level it does not offer shows as the one it runs.
check(run("LEVELS.map((l) => l[0]).join()") === "exact,dynamic,fast" && element("quality").max === "2"
  && element("st-floor").innerHTML === '<option value="dynamic">Dynamic</option><option value="fast">Fast</option>',
  "GLM's quality dial and comparison floor offer exact, dynamic and fast");
check(run('levelAt("fastest") + "" + levelAt("dynamic") + levelAt("exact") + levelAt("custom") + levelAt("close")') === "21000",
  "fastest, which GLM does not offer, shows as fast, as GLM runs it");

// An add this page sees run and finish chooses the model, and Apply names the switch.
routes["v1/jobs"] = addJob("running", 2000); await run("refresh()"); await settle();
routes["v1/jobs"] = addJob("done", 2000); await run("refresh()"); await settle();
check(run("modelChoice") === "qwen3.8-flash-next-4bit", "an add seen running chooses its model when it ends");
check(run("effects()[0][0]") === "Model: GLM 5.3 Flash → Qwen3.8 Flash Next", "the change summary names the model switch");
await run("refresh()"); await settle();
run('modelChoice = "glm-5.3-flash"'); await run("refresh()"); await settle();
check(run("modelChoice") === "glm-5.3-flash", "a later poll of the same finished job does not choose it again");

// A model a job chose goes with a dial change only once the user confirms both.
run('modelChoice = "qwen3.8-flash-next-4bit"; $("quality").value = "1"; dialMoved()');
const posted = () => sent.filter((r) => r.path === "v1/config").length;
confirmAnswer = false; await run("apply()"); await settle();
check(confirmed.length === 1 && /Model: GLM 5\.3 Flash → Qwen3\.8 Flash Next/.test(confirmed[0]) && posted() === 0, "a declined confirm saves nothing");
confirmAnswer = true; routes["v1/config"] = { saved: true }; routes["v1/reload"] = {}; await run("apply()"); await settle();
const body = JSON.parse((sent.find((r) => r.path === "v1/config") || {}).body || "{}");
check(body.model === "qwen3.8-flash-next-4bit" && body.quality === "dynamic", "a confirmed Apply saves both");
// A model the user picks from the menu is their own choice: no extra question.
confirmed = []; run('modelByJob = false; $("quality").value = "1"'); await run("apply()"); await settle();
const last = JSON.parse(sent.filter((r) => r.path === "v1/config").pop().body);
check(confirmed.length === 0 && last.model === "qwen3.8-flash-next-4bit" && last.quality === "dynamic", "a model picked from the menu needs no extra confirm");

// The folders section: the saved prompts' folder and the model search, no folder for the experts.
routes["v1/fs"] = { roots: [{ name: "Home", path: "/Users/me", drive: "internal drive", free_bytes: 5e11 }],
  settings: { stores: [{ path: "/Volumes/A/Origami", drive: "A", free_bytes: 1e12 }, { path: "/Users/me/o/store", drive: "internal drive", free_bytes: 5e11 }], hot_copy_dir: null, data_dir: "/Users/me/o", models_dirs: [],
              context_dir: { path: "/Users/me/pc", drive: "internal drive", free_bytes: 5e11 } } };
await run("loadFolders()"); await settle();
check(!/Expert folders|Hot copy/.test(element("folders").innerHTML), "there are no expert folders, and the hot copy is not a folder here");
run('kind = "qwen"; ready = true; showFolders()');
// How many conversations are kept (`prompt_cache_entries`): shown with the saved prompts' folder, saved as a choice is made.
run("folderSettings.prompt_cache_entries = 5; showFolders()");
check(/data-act="entries"[\s\S]*<option selected>5<\/option>/.test(element("folders").innerHTML), "the folders card shows how many conversations are kept");
await element("folders").listeners.change({ target: { dataset: { act: "entries" }, value: "8" } }); await settle();
check(JSON.parse(sent.filter((r) => r.path === "v1/config").pop().body).prompt_cache_entries === "8" && /^Keeps 8 conversations\. Origami uses it once it reloads/.test(element("folders-note").textContent),
  "choosing another count saves prompt_cache_entries and says it applies at the reload");

// Saved prompts: every entry is listed and opens in the dialog; delete asks in the page first; an edited system prompt is
// saved as a new one that replaces it.
const fire = (id) => element(id).listeners.click({ target: element(id) });
const used = "2026-10-31T00:00:00Z", system = { id: "8-def", kind: "system", name: "coder", tokens: 600, bytes: 5e7, pinned: true, last_used: used, restores: 4 };
routes["v1/status"].prompt_cache = { entries: [{ id: "4-abc", kind: "prompt", tokens: 900, bytes: 1e8, pinned: false, last_used: used }, system] };
await run("refresh()"); await settle();
check(/data-open="8-def"[\s\S]*data-open="4-abc"/.test(element("prompts").innerHTML), "every saved prompt is listed, system prompts first");
check(/data-open="8-def"/.test(element("prompts").innerHTML) && element("prompts").innerHTML.split("brought back 4 times").length === 2, "a saved prompt says how often it was restored, one never restored says nothing");
routes["v1/prompts/8-def"] = { ...system, text: "<|im_start|>system\nYou code.", system_text: "You code." };
await run('pvOpen("8-def")'); await settle();
check(element("pv").open && element("pv-text").textContent.endsWith("You code.") && /600 tokens.*restored 4×/.test(element("pv-meta").textContent)
  && !element("pv-edit-start").hidden && element("pv-name").value === "coder", "an entry opens with its text, tokens and name");
fire("pv-delete");
check(!element("pv-confirm").hidden && !sent.some((r) => r.method === "DELETE"), "delete asks in the page before anything is removed");
await fire("pv-delete-yes"); await settle();
check(sent.some((r) => r.method === "DELETE" && r.path === "v1/prompts/8-def") && !element("pv").open, "a confirmed delete removes it and closes the dialog");
await run('pvOpen("8-def")'); await settle();
fire("pv-edit-start");
check(!element("pv-edit").hidden && element("pv-edit").value === "You code." && !/ends early/.test(element("pv-note").textContent),
  "editing starts from the system prompt's own text");
element("pv-edit").value = "You code well.";
routes["v1/prompts"] = { id: "9-123", message: "saved the system prompt as coder" };
routes["v1/prompts/9-123"] = { ...system, id: "9-123", text: "You code well.", system_text: "You code well." };
await fire("pv-edit-start"); await settle();
const saved = JSON.parse(sent.filter((r) => r.path === "v1/prompts" && r.method === "POST").pop().body);
check(saved.text === "You code well." && saved.name === "coder" && saved.replace === "8-def" && run("pvOpened") === "9-123",
  "an edited system prompt is saved as a new one replacing the old, and opens");
routes["v1/prompts/7-aaa"] = { ...system, id: "7-aaa", text: "<|im_start|>system\nYou co", system_text: "You co", system_whole: false };
await run('pvOpen("7-aaa")'); await settle(); fire("pv-edit-start");
check(/longer system prompt/.test(element("pv-meta").textContent) && /ends early/.test(element("pv-note").textContent),
  "a save holding only the prompt's start says so before it is edited");

// The model menu shows each model's state from the front: a drive asleep, unplugged or not allowed is named, nothing is
// called missing that the front did not find missing, and an entry still being checked stays listed.
routes["v1/models"] = { data: [{ id: "glm-5.3-flash", origami: { model: "glm-5.3-flash", setting: "glm-5.3-flash", default: true, availability: "available", drive: "internal drive" } },
  { id: "deepseek", origami: { model: "deepseek", setting: "deepseek", availability: "not_connected", drive: "ExternalSSD" } },
  { id: "far", origami: { model: "far", setting: "far", availability: "slow", drive: "ExternalSSD" } },
  { id: "far-fast", origami: { model: "far", setting: "far" } }] };
routes["v1/models/found"] = { models: [{ path: "/Volumes/B/Models/x.gguf", name: "x", bytes: 4e9, verdict: "runs", drive: "B", state: "no_permission" }], unreadable: [], searching: false };
await run("loadModels()"); await settle(); await run("loadFound(false)"); await settle();
const menu = element("model").innerHTML;
check(/deepseek · ExternalSSD not connected/.test(menu) && /far · ExternalSSD slow to answer/.test(menu) && !/not found/.test(menu)
  && /x · needs permission to read B · 4 GB/.test(menu) && (menu.match(/<option/g) || []).length === 5, "the model menu labels each model's state and keeps every entry");
routes["v1/models"].data[1].origami.availability = "no_permission"; await run("loadModels()"); await settle();
check(run("noticeKind") === "found" && element("notice-title").textContent === "Origami can't read ExternalSSD yet"
  && /deepseek · needs permission to read ExternalSSD/.test(element("model").innerHTML), "an added model on a drive macOS refuses asks for the permission");
element("model").innerHTML += "<!-- open -->"; await run("loadModels()"); await settle();
check(/<!-- open -->/.test(element("model").innerHTML), "a poll that brings nothing new leaves the menu being chosen from alone");

// Connect an app: Pi's block names the listed model, maps every Pi thinking level and takes the context the listing gives.
routes["v1/models"] = { data: [{ id: "origami", context_length: 32768, capabilities: ["completion", "tools", "thinking"], reasoning_efforts: ["none", "low", "high", "max"], origami: { model: "glm-5.3-flash" } }] };
await run("loadConnect()"); await settle();
const pi = JSON.parse(element("c-pi").textContent).providers.origami, piModel = pi.models[0];
check(pi.baseUrl === "http://127.0.0.1/v1" && element("c-model").textContent === "origami" && piModel.reasoning && piModel.contextWindow === 32768
  && Object.keys(piModel.thinkingLevelMap).join() === "off,low,high,max" && piModel.thinkingLevelMap.off === "none"
  && piModel.input.join() === "text" && pi.compat.thinkingFormat === "openai", "Connect an app gives Pi the listed model's distinct thinking levels");
// The Thinking dial offers the same levels, each once, and is not disabled.
check(element("reasoning").max === "3" && /Not at all/.test(element("t-reasoning").innerHTML) && /Max/.test(element("t-reasoning").innerHTML)
  && !/Medium/.test(element("t-reasoning").innerHTML) && !element("reasoning").disabled, "the Thinking dial lists the model's distinct levels");

// The page follows Origami's state: a reload turns the control that started it and holds the dials and the model menu
// until the new model answers (a ready answer from the old one before it went down does not count); a failed start
// frees them again; a running job turns its own button and holds the other; no answer at all disables the page.
const busy = (id) => element(id).attrs["aria-busy"] === "true";
const glm = routes["v1/status"], loading = { status: "loading", version: "2.3.1-dev", model: "glm-5.3-flash" };
routes["v1/models"] = { data: [{ id: "glm-5.3-flash", origami: { model: "glm-5.3-flash", setting: "glm-5.3-flash", default: true } }] };
routes["v1/jobs"] = { job: null }; routes["v1/config"] = { saved: true }; routes["v1/reload"] = {};
// The Applies above end their reload first.
routes["v1/status"] = loading; await run("refresh()"); await settle();
routes["v1/status"] = glm; await run("refresh()"); await settle();
run('$("quality").value = "1"; dialMoved()');
check(!element("apply").disabled && !busy("apply") && !element("dials").disabled, "a moved dial can be applied");
await run("apply()"); await settle();
check(element("apply").disabled && busy("apply") && element("dials").disabled && element("model").disabled && element("chip-text").textContent === "Loading",
  "Apply turns until the reload is through, the dials and the model menu wait");
await run("refresh()"); await settle();
check(busy("apply") && run("reloading"), "the old model still answering ready does not end the reload");
// While the reload waits for the running reply, the model that still serves answers and says so: a banner, not a
// loading screen; saves paused for lack of disk say why with their numbers.
const paused = "conversation saves are paused: 4.0 GB free, and a save keeps 10.0 GB free plus its image (6.8 GB); free disk space or lower the context";
routes["v1/status"] = { ...glm, pending: "reload after the current reply to apply the saved settings", prompt_cache: { entries: [], saves_paused: paused },
  requests: { recent: [], current: { phase: "decode", completion_tokens: 40, output_pieces: 40 } } };
await run("refresh()"); await settle();
check(!element("banner").hidden && element("banner-text").textContent.startsWith("The model will reload after the current reply to apply the saved settings. It keeps serving")
  && element("banner-text").textContent.endsWith("Conversation saves are paused: 4.0 GB free, and a save keeps 10.0 GB free plus its image (6.8 GB); free disk space or lower the context.")
  && element("chip-text").textContent === "Writing" && busy("apply") && run("reloading"), "a pending reload shows as a banner over the serving model, which the page follows");
routes["v1/status"] = loading; await run("refresh()"); await settle();
routes["v1/status"] = glm; await run("refresh()"); await settle();
check(!run("reloading") && !busy("apply") && !element("dials").disabled && !element("model").disabled && element("chip-text").textContent === "Ready, GLM"
  && element("banner").hidden, "the new model running ends the reload, frees the controls and drops the banner");
routes["v1/status"] = { status: "failed", failure: "No model at /x", version: "2.3.1-dev", model: "glm-5.3-flash" };
await run("refresh()"); await settle();
check(/data-mload="glm-5\.3-flash"[^>]*>Load GLM 5\.3 Flash/.test(element("first").innerHTML) && element("picker").hidden && element("use-model").hidden,
  "with no model loaded, each added model has its Load button");
check(run("tuneBlock(false, false, false)") === "No model is running", "with no model found, tuning says no model is running");
run('modelChoice = "qwen"; showStart()');
await run("apply()"); await settle();
check(element("use-model").disabled && busy("use-model") && element("model").disabled, "Start with this model turns and cannot be pressed again");
await run("refresh()"); await settle();
check(busy("use-model"), "the failed answer from before the reload does not end it");
routes["v1/status"] = loading; await run("refresh()"); await settle();
routes["v1/status"] = { status: "failed", failure: "glm-5.3-flash did not start: out of memory", version: "2.3.1-dev", model: "glm-5.3-flash" };
await run("refresh()"); await settle();
check(!run("reloading") && !busy("use-model") && !element("model").disabled && element("chip-text").textContent === "Did not start" && "data-failed" in element("use-model").attrs,
  "a failed start frees the controls and marks the one that started it");
check(element("power").textContent === "Try again" && element("power").dataset.starts === "true",
  "after a failed start the header button offers Try again, not Stop");
check(run("tuneBlock(false, false, false)") === "The model failed to start: Try again first", "after a failed start, tuning points to the header's Try again");
routes["v1/status"] = glm; routes["v1/jobs"] = { job: { kind: "add", title: "Adding glm-q2", state: "running", stage: "Converting", seconds: 30, started: 4000, percent: 0.2, lines: [] } };
await run("refresh()"); await settle();
check(busy("add-go") && element("add-go").disabled && element("job").attrs["aria-busy"] === "true", "a running conversion turns Add");
check(element("chip-text").textContent === "Job running" && !element("job").hidden && element("job-title").textContent === "Adding glm-q2" && element("job-figure").textContent === "20%", "the header and the job band name it in the same poll");
routes["v1/jobs"] = { job: { ...routes["v1/jobs"].job, state: "failed", error: "No room." } };
await run("refresh()"); await settle();
check(!busy("add-go") && element("job").attrs["aria-busy"] === "false", "the job's end frees them");
check(element("chip-text").textContent === "Ready, GLM", "and the header drops it in the same poll, not one later");
// A Qwen child that fails while it loads answers failed with its model: that ends the reload too, Try again works, and
// another model can be started, as when the front answers failed.
routes["v1/jobs"] = { job: null }; await run("refresh()"); await settle();
run('$("quality").value = "1"; dialMoved()'); await run("apply()"); await settle();
routes["v1/status"] = loading; await run("refresh()"); await settle();
routes["v1/status"] = { status: "failed", error: "out of memory", version: "2.3.1-dev", model: { name: "Qwen", fingerprint: "q" }, requests: { recent: [] } };
await run("refresh()"); await settle();
check(!run("reloading") && !element("model").disabled && !element("notice-retry").disabled && element("chip-text").textContent === "Did not start"
  && "data-failed" in element("apply").attrs && run("noModel") && /out of memory/.test(element("notice-text").textContent),
  "a model that fails while loading ends the reload, frees Try again and offers another model");
routes["v1/status"] = glm;
unreachable = true; await run("refresh()"); await settle();
check(element("page").disabled && element("chip-text").textContent === "Not reachable", "with no answer from Origami the page is disabled");
unreachable = false; await run("refresh()"); await settle();
check(!element("page").disabled, "and enabled again once it answers");

// Models: each drive a sheet named in words, each model a row with what it takes, names escaped; Delete asks first; a move
// sends the item and the folder chosen, after saying the running model stops while it moves, and turns its own button.
const openLibrary = (row) => { run('workspace = "library"; clearing = false; openRow = ' + JSON.stringify(row) + '; showLibrary()'); const html = { sheets: element("sheets").innerHTML, rows: element("model-list").innerHTML, total: element("storage-total").textContent }; run('workspace = "run"'); return html; };
routes["v1/storage"] = { running: "glm-5.3-flash", drives: [{ name: "B", path: "/Volumes/B", total_bytes: 1e12, free_bytes: 4e11, roles: { model: 1e11, staging: 1e9 },
  items: [{ path: "/Volumes/B/m<x>", name: "m<x>", role: "model", model: "m<x>", bytes: 1e11, in_use: true, unused: false, actions: ["move"] },
    { path: "/Volumes/B/.origami-moving-q", name: ".origami-moving-q", role: "staging", bytes: 1e9, in_use: false, unused: true, actions: ["remove"], note: "an interrupted move" },
    { path: "/Volumes/B/s/q-4bit", name: "q-4bit", role: "pack", model: "qwen", bytes: 0, in_use: false, unused: false, actions: ["move"] },
    { path: "/Volumes/B/s/0123456789abcdef", name: "0123456789abcdef", role: "support", model: "glm-5.3-flash", bytes: 0, in_use: true, unused: false, actions: [] }] }] };
await run("loadStorage()"); await settle();
let library = openLibrary("files");
check(/aria-label="B: Other Origami files 101 GB, Models not added 4\.0 GB, Not Origami 495 GB, free 400 GB"/.test(library.sheets) && library.total === "Origami uses 101 GB, and 400 GB is free", "the sheet says each piece and what is free: " + library.total);
check(/Model, m&lt;x&gt;/.test(library.rows) && !/m<x>/.test(library.rows) && /data-sact="move" data-path="\/Volumes\/B\/m&lt;x&gt;"/.test(library.rows) && /Left over from a copy[\s\S]*data-sact="remove"/.test(library.rows)
  && /All experts, 4-bit, qwen/.test(library.rows), "files of no added model are listed with what each is and what can be done, names escaped");
check(/data-row="m:glm-5\.3-flash"/.test(library.rows) && !/Tokenizer/.test(library.rows) && /Tokenizer and template/.test(openLibrary("m:glm-5.3-flash").rows), "a model's own files are under its row");
library = (run("clearing = true; openRow = null; showLibrary()"), element("model-list").innerHTML);
check(/Left over from a copy[\s\S]*Not used\. Nothing is lost: it is an unfinished copy\.[\s\S]*Clear…/.test(library) && !/data-path="\/Volumes\/B\/m/.test(library) && /can go without losing a model$/.test(element("storage-total").textContent),
  "What can I clear? lists only what goes without losing a model, and what that costs");
run("clearing = false; showLibrary()");
const jobPosts = () => sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").length;
const before = jobPosts();
routes["v1/storage/plan"] = { kind: "remove", path: "/Volumes/B/.origami-moving-q", name: "unfinished copy", bytes: 1e9, parts: [], revision: null };
const removal = run('storageAction("remove", "/Volumes/B/.origami-moving-q", $("storage-refresh"))'); await settle();
check(element("storage-confirm").open && /permanently/.test(element("storage-confirm-body").innerHTML), "deletion has a concrete preview");
run('finishStorageConfirm(false)'); await removal;
check(jobPosts() === before, "cancelling the preview deletes nothing");
routes["v1/storage/plan"] = { kind: "remove", path: "/Volumes/B/.origami-moving-q", name: "Qwen", role: "download", bytes: 1.2e11, parts: [], revision: null };
const downloadRemoval = run('storageAction("remove", "/Volumes/B/.origami-moving-q", $("storage-refresh"))'); await settle();
check(/Delete 120\.0 GB permanently\. This is a whole downloaded model: to use it again, all 120\.0 GB must be downloaded again\./.test(element("storage-confirm-body").innerHTML),
  "deleting an unlisted download names its size and that it would have to be downloaded again");
run('finishStorageConfirm(false)'); await downloadRemoval;
// A model whose experts are read from a file outside its folder: Delete names each file that goes, and the one another
// model reads too, which stays.
const modelDelete = run('confirmStorage(' + JSON.stringify({ kind: "delete", path: "/Volumes/B/m", name: "m", role: "model", bytes: 1e9, allocated_bytes: 6e9,
  parts: ["/Volumes/B/m"], deletes: ["/Volumes/B/m", "/Volumes/C/mine.gguf"], keeps: [{ path: "/Volumes/C/theirs.gguf", why: "reader reads it too" }] }) + ')');
check(/Delete 6\.0 GB permanently\.<\/p><p>Deletes \/<wbr>Volumes\/<wbr>B\/<wbr>m, \/<wbr>Volumes\/<wbr>C\/<wbr>mine\.gguf<\/p><p>Keeps \/<wbr>Volumes\/<wbr>C\/<wbr>theirs\.gguf: reader reads it too<\/p>/
  .test(element("storage-confirm-body").innerHTML), "deleting a model whose experts are elsewhere names the files that go and the one that stays: " + element("storage-confirm-body").innerHTML);
run('finishStorageConfirm(false)'); await modelDelete;
// Saved prompts get rows per model: what the running build reads, and apart what nothing can read any more, with its size
// and age, in `origami cache`'s words; the storage total says so above 1 GB. Remove unusable… lists what goes; a folder
// with pinned or named conversations needs its own tick.
const storageBefore = routes["v1/storage"], day = Date.now() / 1000 - 14 * 86400;
routes["v1/storage"] = { ...storageBefore, drives: [{ ...storageBefore.drives[0], items: [...storageBefore.drives[0].items,
    { path: "/c/0123456789ab-32768", name: "0123456789ab-32768", role: "prompts", bytes: 1e9, in_use: false, unused: true, actions: ["remove"], note: "saved prompts no build can read" }] }],
  saved_prompts: [{ path: "/c/aaaaaaaaaaaa-32768/1111111111111111", label: "aaaaaaaaaaaa-32768/1111111111111111", model: "qwen", bytes: 2e9, conversations: 3, kept: ["chat-1"], unreadable: false, state: "in_use", used: day + 86400 * 13 },
    { path: "/c/aaaaaaaaaaaa-32768/2222222222222222", label: "aaaaaaaaaaaa-32768/2222222222222222", model: "qwen", bytes: 6e9, conversations: 2, kept: ["plan"], unreadable: false, state: "unusable", reason: "made by another Origami build (version 3.1.3)", used: day },
    { path: "/c/0123456789ab-32768/3333333333333333", label: "0123456789ab-32768/3333333333333333", model: "qwen", bytes: 1e9, conversations: 0, kept: [], unreadable: false, state: "unusable", reason: "a model file no model uses", used: day - 86400 }] };
await run("loadStorage()"); await settle();
const prompts = element("prompts").innerHTML;
check(/7\.0 GB of older ones no longer fit any model here\./.test(prompts) && /data-sact="prune"/.test(prompts) && /data-saved="qwen"[^>]*><span>qwen, 2\.0 GB/.test(element("prompt-models").innerHTML),
  "saved prompts: a model at a time, and apart what nothing can read any more, with its size");
run('savedOf = "qwen"; prompts(status)');
check(/3 prompts, 1 of them named or kept\. Only the loaded model&#39;s prompts can be opened one by one|3 prompts, 1 of them named or kept\. Only the loaded model's/.test(element("prompts").innerHTML) && !/data-mload/.test(element("prompts").innerHTML), "another model's are a total, with Load only for a model that is added");
run("savedOf = null");
// Rows of no registered model name the one they were made for (its last name, or its fingerprint), and an unused one what
// deleting it loses; saved prompts of a replaced model are listed under its last name.
const named = { ...routes["v1/storage"], drives: [{ ...routes["v1/storage"].drives[0], items: [
    { path: "/s/older-dddddddddddd/hot", name: "hot", role: "hot copy", owner: "older (replaced by newer 2026-11-26)", bytes: 6.8e10, unused: true, actions: ["remove"], state: "unused" },
    { path: "/s/gone-ffffffffffff/hot", name: "hot", role: "hot copy", owner: "from a model no longer registered · ffffffffffff", bytes: 1e9, unused: true, actions: ["remove"], state: "unused" }] }],
  saved_prompts: [{ path: "/c/dddddddddddd-32768/1111111111111111", label: "dddddddddddd-32768/1111111111111111", model: "dddddddddddd", owner: "older (replaced by newer 2026-11-26)",
    bytes: 6.5e9, conversations: 6, kept: [], unreadable: false, state: "usable" }] };
const unnamed = routes["v1/storage"]; routes["v1/storage"] = named; await run("loadStorage()"); await settle();
const owned = openLibrary("files").rows;
check(/Hot copy, older \(replaced by newer 2026-11-26\)<\/span><b>68 GB[\s\S]*?Nothing is lost: a model that needs one makes it again/.test(owned) && /Hot copy, from a model no longer registered · ffffffffffff/.test(owned)
  && /data-saved="dddddddddddd"[^>]*><span>older \(replaced by newer 2026-11-26\), 6\.5 GB/.test(element("prompt-models").innerHTML) && !/dddddddddddd,/.test(element("prompt-models").innerHTML),
  "files of a replaced model name it, an older one its fingerprint, and an unused one what deleting it loses");
routes["v1/storage"] = { ...unnamed, saved_prompts: unnamed.saved_prompts.slice(0, 1) };
await run("loadStorage()"); await settle();
check(!/data-sact="prune"/.test(element("prompts").innerHTML), "with none unusable, nothing to remove is offered");
routes["v1/storage/plan"] = { kind: "prune", name: "unusable saved prompts", bytes: 7e9, revision: null, folders: [
  { path: "/c/aaaaaaaaaaaa-32768/2222222222222222", label: "aaaaaaaaaaaa-32768/2222222222222222", bytes: 6e9, kept: ["plan"], unreadable: false, reason: "made by another Origami build" },
  { path: "/c/0123456789ab-32768/3333333333333333", label: "0123456789ab-32768/3333333333333333", bytes: 1e9, kept: [], unreadable: false, reason: "a model file no model uses" }] };
const pruneJobs = () => sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").map((r) => JSON.parse(r.body)).filter((b) => b.kind === "prune");
for (const tick of [false, true]) {
  element("storage-confirm-body").querySelectorAll = () => tick ? [{ dataset: { yes: "/c/aaaaaaaaaaaa-32768/2222222222222222" } }] : [];
  const pruning = run('storageAction("prune", "", $("storage-refresh"))'); await settle();
  const body = element("storage-confirm-body").innerHTML;
  check(element("storage-confirm").open && /Delete 7\.0 GB permanently/.test(body) && /0123456789ab-32768\/3333333333333333 · 1\.0 GB · a model file no model uses/.test(body)
    && /<input type="checkbox" data-yes="\/c\/aaaaaaaaaaaa-32768\/2222222222222222"> Also remove aaaaaaaaaaaa-32768\/2222222222222222 · 6\.0 GB: it holds plan/.test(body),
    "Remove unusable… lists each folder with its size, and a folder with named conversations has its own tick");
  run('finishStorageConfirm(true)'); await pruning; await settle();
  check(JSON.stringify(pruneJobs().pop().yes) === JSON.stringify(tick ? ["/c/aaaaaaaaaaaa-32768/2222222222222222"] : []), "the job carries the ticked folder only " + (tick ? "when ticked" : "(none ticked)"));
}
element("storage-confirm-body").querySelectorAll = () => [];
const jobsBefore = routes["v1/jobs"];
routes["v1/jobs"] = { job: { kind: "prune", title: "Removing unusable saved prompts", state: "done", stage: "done", seconds: 1, started: 7000, lines: [],
  message: "Removed 1 of 2 folders of unusable saved prompts (1.0 GB). Kept aaaaaaaaaaaa-32768/2222222222222222  6.0 GB: it holds plan; ticking it removes it too." } };
await run("refresh()"); await settle();
check(/^Removed 1 of 2 folders of unusable saved prompts \(1\.0 GB\)\. Kept .*it holds plan; ticking it removes it too\.$/.test(element("job-stage").textContent), "the outcome says what was removed and what was kept, and why: " + element("job-stage").textContent);
routes["v1/jobs"] = jobsBefore; routes["v1/storage"] = storageBefore; await run("refresh()"); await run("loadStorage()"); await settle();
run('browse = async () => ({ path: "/Volumes/C/Models", drive: "C", free_bytes: 2e12 })');
routes["v1/storage/plan"] = { kind: "move", path: "/Volumes/B/m<x>", to: "/Volumes/C/Models", name: "m<x>", in_use: true, copy_bytes: 1e11, required_bytes: 1.1e11, free_bytes: 2e12 };
routes["v1/jobs"] = { job: { kind: "move", title: "Moving m<x>", state: "running", stage: "Copying and checking", seconds: 3, started: 5000, percent: 0.1, lines: [] } };
const moving = run('storageAction("move", "/Volumes/B/m<x>", $("storage-refresh"))'); await settle();
check(/pauses during/.test(element("storage-confirm-body").innerHTML), "move preview explains the loaded model pause");
run('finishStorageConfirm(true)'); await moving; await settle();
const moved = JSON.parse(sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").pop().body);
check(moved.kind === "move" && moved.path === "/Volumes/B/m<x>" && moved.to === "/Volumes/C/Models", "Move sends only the previewed item and destination");
// While that move runs, the folder and drive choices and each saved prompt's Open wait too; a folder being saved keeps turning.
const fake = (busy) => ({ disabled: false, dataset: {}, attrs: {}, setAttribute(k, v) { this.attrs[k] = String(v); }, toggleAttribute: noop, hasAttribute: () => false, getAttribute: (k) => k === "aria-busy" && busy ? "true" : null });
const folderButtons = [fake(false), fake(true)], openButton = fake(false);
element("folders").querySelectorAll = () => folderButtons; element("prompts").querySelectorAll = () => [openButton];
await run("refresh()"); await settle();
check(folderButtons[0].disabled && !folderButtons[1].disabled && openButton.disabled, "folder and saved-prompt buttons wait while a job runs");

// The hot copy, in its model's detail: each place the experts are read from, in words; the read split; the actions only
// where they apply; the choice of drive, folder and size, which sends only what changed to v1/hot-copy.
routes["v1/jobs"] = { job: null }; await run("refresh()"); await settle();
const gguf = { role: "all", drive: "ExternalSSD", path: "/Volumes/ExternalSSD/m/UD-IQ1_S", bytes: 233e9, state: "reading", read_share: 0, detail: "As released (IQ2_XXS + IQ1_S). No smaller width exists." };
const choices = [{ drive: "internal drive", path: "/Users/me/o", free_bytes: 129.7e9, status: "goes here", sizes: ["auto", 2e10, 4e10, 8e10, "off"] },
  { drive: "ExternalSSD", path: "/Volumes/ExternalSSD", free_bytes: 359e9, status: "holds all experts" }, { drive: "Fast", path: "/Volumes/Fast", free_bytes: 5e11, status: "has room", sizes: ["auto", 2e10, "off"] }];
const hotRow = (extra) => ({ role: "hot", drive: "internal drive", path: "/Users/me/o/family/k/hot", bytes: 0, budget_bytes: 4e10, records: 0, topup_bytes: 0, progress: null,
  has_counts: false, can_build: false, read_share: 0, custom_folder: null, choices, detail: null, ...extra });
const deepseek = (hot, split = { reads: 0, memory: 0, hot_copy: 0, model_drive: 0 }) => ({ status: "ready", version: "2.3.3-dev", model: { name: "DeepSeek-V4.1-Flash", fingerprint: "ds" },
  requests: { recent: [] }, settings: { context: { value: "128k" }, quality: { value: "exact" }, hot_copy: { value: "(automatic)" } },
  experts_from: { released: "IQ2_XXS + IQ1_S", split, sources: [{ ...gguf, read_share: split.model_drive }, hot] } });
const card = (s) => { run("closeCopy(); noModel = false; status = " + JSON.stringify(s) + "; expertsCard(status); gate()"); return { table: element("x-sources").innerHTML, said: element("x-said").textContent, acts: element("x-acts").innerHTML, unused: element("x-unused").innerHTML }; };
const openHot = async (id = "DeepSeek-V4.1-Flash") => { await run(`openCopy(${JSON.stringify(id)})`); await settle(); };
let c = card(deepseek(hotRow({ state: "learning", detail: "Uses up to 40 GB of 129.7 GB free. Replies are unchanged." })));
check(/<b>The model<\/b>, on ExternalSSD\. Reading\.<small>As released \(IQ2_XXS \+ IQ1_S\)\. No smaller width exists\./.test(c.table)
  && /<b>Hot copy<\/b>, on This Mac\. Written after the first reply\.<small>Uses up to 40 GB of 129\.7 GB free\. Replies are unchanged\./.test(c.table)
  && c.said === "No replies yet." && /data-xact="build" data-why="Available after the first reply" data-blocked/.test(c.acts),
  "DeepSeek learning: both drives with their roles, Build now waits for a first reply");
c = card(deepseek(hotRow({ state: "building", has_counts: true, budget_bytes: 4e10, detail: "Pauses while a reply runs.", progress: { done_bytes: 12e9, total_bytes: 4e10, seconds_left: 40 } })));
check(/Being written, 12 of 40 GB, about 40 s left\./.test(c.table) && /aria-valuenow="30"/.test(c.table) && /Pauses while a reply runs\./.test(c.table) && !/data-xact="build"/.test(c.acts),
  "DeepSeek building: progress, time left and the pause rule");
c = card(deepseek(hotRow({ state: "paused", has_counts: true, detail: "Pauses while a reply runs.", progress: { done_bytes: 12e9, total_bytes: 4e10, seconds_left: null } })));
check(/Waits while the model reads, 12 of 40 GB\./.test(c.table), "a paused build says the model is reading (a reply or the warm-up)");
c = card(deepseek(hotRow({ state: "ready", bytes: 4e10, records: 5212, has_counts: true, can_build: true, read_share: 0.11, backlog_records: 120 }), { reads: 12410, memory: 0.714, hot_copy: 0.114, model_drive: 0.172 }));
check(/Ready, 5,212 experts\./.test(c.table) && /Of 100 reads since it was loaded/.test(c.table) && /aria-label="Of 100 reads: Memory 71, Hot copy 11, Drive 18"/.test(c.table)
  && /120 experts wait for their turn to be copied in\./.test(c.table) && !/data-xact="build"/.test(c.acts) && c.said === "",
  "DeepSeek ready: experts held, those waiting, and the split of 100 reads, which adds up");
c = card(deepseek(hotRow({ state: "ready", bytes: 4e10, records: 5212, has_counts: true, can_build: true, topup_bytes: 2.1e9, detail: "2.1 GB more to add after this reply" })));
check(/2\.1 GB more to add after this reply/.test(c.table) && /data-xact="build">Build now/.test(c.acts), "a top-up waiting offers Build now");
c = card(deepseek(hotRow({ state: "not_possible", detail: "The model and the copy would share This Mac's drive: no gain.", choices: choices.map((x) => x.drive === "internal drive" ? { ...x, status: "holds all experts", sizes: undefined } : x) })));
check(/Not possible here\./.test(c.table) && /data-xact="put:\/Volumes\/Fast">Put it on Fast/.test(c.acts) && !/Put it on ExternalSSD/.test(c.acts), "not possible on the model's drive offers each other drive with room");
c = card(deepseek(hotRow({ state: "not_needed", path: "/Users/me/o/family/k/hot", detail: "This Mac keeps every expert in memory once it is read, so a copy would only help the first minutes after a start." })));
check(/Not needed\./.test(c.table) && /keeps every expert in memory/.test(c.table) && !/family\/k\/hot/.test(c.table), "a Mac that keeps every expert in memory: the copy is not needed, and no folder is shown for it");
c = card(deepseek(hotRow({ state: "off", detail: "Turned off in the settings." })));
check(/Off\.<small>Turned off in the settings\./.test(c.table) && /data-xact="on">Turn on/.test(c.acts), "off offers Turn on");
c = card(deepseek(hotRow({ state: "not_allowed", detail: "macOS has not let Origami use Fast yet; reading from the model's drive only.", drive: "Fast" })));
check(/Not allowed\..*href="#notice"/.test(c.table), "not allowed links the permission notice");
// Turn on, Build now and the choice post to v1/hot-copy; the choice sends only what changed.
routes["v1/hot-copy"] = { hot_copy: {} };
const hotPosts = () => sent.filter((r) => r.path === "v1/hot-copy").map((r) => JSON.parse(r.body));
const click = (act) => element("x-acts").listeners.click({ target: { closest: () => ({ dataset: { xact: act }, setAttribute: noop }) } });
card(deepseek(hotRow({ state: "off", detail: "Turned off in the settings." }))); await click("on"); await settle();
check(JSON.stringify(hotPosts().pop()) === '{"size":"auto"}' && /Saved\. The hot copy is on; it is written after the first reply\./.test(element("experts-note").textContent), "Turn on saves the automatic size");
card(deepseek(hotRow({ state: "learning", has_counts: true, can_build: true }))); await click("build"); await settle();
check(JSON.stringify(hotPosts().pop()) === '{"build":true}' && element("experts-note").textContent === "Writing the hot copy now.", "Build now asks for a build");
const roomChoices = [{ ...choices[0], folder: "/Users/me/o/store/family-k/hot" }, choices[1], choices[2]];
card(deepseek(hotRow({ state: "ready", bytes: 4e10, records: 5212, has_counts: true, can_build: true, choices: roomChoices }))); await openHot();
const drivesHtml = () => element("x-drives").innerHTML;
check(!element("x-change").hidden && (drivesHtml().match(/<label/g) || []).length === 3 && /value="\/Users\/me\/o" checked><span>This Mac<small>Where it is now, 129\.7 GB free/.test(drivesHtml())
  && /class="no"><input[^>]*value="\/Volumes\/ExternalSSD" disabled[^>]*><span>ExternalSSD<small>Holds the model itself, so a copy there would not help/.test(drivesHtml()) && /Fast<small>500\.0 GB free/.test(drivesHtml())
  && element("x-folder-text").innerHTML === "Folder: /<wbr>Users/<wbr>me/<wbr>o/<wbr>store/<wbr>family-k/<wbr>hot", "the choice has one row per drive in words, the one in use chosen with the copy's own folder");
check(element("x-size").textContent === "automatic, now 40 GB" && element("x-auto").attrs["aria-pressed"] === "true" && element("x-plan").textContent === "Nothing changes until you confirm.",
  "unchanged, the size is automatic and there is nothing to confirm");
let postsBefore = hotPosts().length; await element("x-use").listeners.click(); await settle();
check(hotPosts().length === postsBefore, "choosing what is already so sends nothing");
card(deepseek(hotRow({ state: "ready", bytes: 4e10, records: 5212, has_counts: true, can_build: true, choices: roomChoices }))); await openHot();
await element("x-drives").listeners.change({ target: { value: "/Volumes/Fast" } });
check(/value="\/Volumes\/Fast" checked/.test(drivesHtml()) && element("x-use").textContent === "Move it" && !element("x-use").disabled
  && element("x-plan").textContent === "Origami writes the copy again on Fast, after replies, then removes the one on This Mac.", "another drive says what moving it does before anything is sent");
element("x-cap").listeners.input({ target: { value: "20" } }); await element("x-use").listeners.click(); await settle();
check(JSON.stringify(hotPosts().pop()) === '{"drive":"/Volumes/Fast","size":"20GB"}' && /^Saved\./.test(element("experts-note").textContent) && /Fast/.test(element("experts-note").textContent) && run("xOpen") === false,
  "Move it sends the drive and the size, and says where it goes: " + element("experts-note").textContent);
// A folder of one's own.
card(deepseek(hotRow({ state: "ready", bytes: 4e10, records: 5212, has_counts: true, can_build: true, choices: roomChoices }))); await openHot();
run('globalThis.keptBrowse = browse; browse = async () => ({ path: "/Volumes/Fast/Copies", drive: "Fast", free_bytes: 5e11 })');
await element("x-folder").listeners.click(); await settle();
check(element("x-folder-text").innerHTML === "Folder: /<wbr>Volumes/<wbr>Fast/<wbr>Copies" && /value="\/Volumes\/Fast" checked/.test(drivesHtml()), "a folder of one's own shows, on its drive");
await element("x-use").listeners.click(); await settle();
check(JSON.stringify(hotPosts().pop()) === '{"folder":"/Volumes/Fast/Copies"}', "and is sent as the folder: " + JSON.stringify(hotPosts().at(-1)));
run("browse = keptBrowse");
// The size over the experts' use: ten bars of 5 GB in the copy's order, This Mac with room for 30 GB, the copy now 20 GB.
// The slider says how many experts a copy holds and how 100 reads would split; nothing is sent before Change size.
{
  const uses = [1000, 800, 600, 400, 200, 100, 50, 20, 10, 0], bars = uses.map((u, i) => [10, 5e9, u, Math.round(u / 10) + 5, Math.max(0, Math.round(u / 10) - 5), u / 4]);
  const pop = (extra) => ({ bars, counted_uses: 3180, counted_misses: 795, experts: 100, bytes: 5e10, tokens: 5000, held_experts: 40, held_bytes: 2e10, ...extra });
  const mac = { ...choices[0], free_bytes: 3e10, room_bytes: 3e10 }, at = (extra, more) => hotRow({ state: "ready", bytes: 2e10, records: 40, has_counts: true, can_build: true, budget_bytes: 2e10,
    choices: [mac, choices[1]], popularity: pop(extra), ...more });
  const posts = hotPosts().length, note = () => element("x-size-note").innerHTML, edge = () => element("x-size-edge").textContent;
  const slide = (value) => element("x-cap").listeners.input({ target: { value: String(value) } });
  card(deepseek(at({}, { size_note: "Automatic size: limited by free space on This Mac." }))); await openHot();
  check(!element("land").hidden && element("x-cap").max === "50" && element("x-cap").value === "20" && note() === "<b>40 experts</b> of the 100 used so far."
    && /Origami settles the size as it learns what you use\. Automatic size: limited by free space on This Mac\.$/.test(edge()), "automatic: the experts it holds, and why the size is what it is");
  check(/Of 100 reads, about/.test(element("x-hundred").innerHTML) && /aria-label="Of 100 reads: Memory 75, Hot copy 22, Drive 3"/.test(element("x-hundred").innerHTML) && /An estimate from what DeepSeek used so far/.test(element("x-hundred").innerHTML),
    "how often it would read from memory, the copy and the drive: " + element("x-hundred").innerHTML.slice(0, 160));
  slide(12);
  check(note() === "<b>24 experts</b> of the 100 used so far." && element("x-size").textContent === "12 GB" && element("x-auto").attrs["aria-pressed"] === "false"
    && /Memory 75, Hot copy 16, Drive 9/.test(element("x-hundred").innerHTML) && edge() === "The last one in is needed once in 83 tokens; the next one left out, once in 130 tokens."
    && element("x-plan").textContent === "It shrinks by itself, after replies." && element("x-use").textContent === "Change size" && hotPosts().length === posts,
    "dragging the slider changes the experts, the reads and the edge, with no request: " + [note(), edge(), element("x-plan").textContent].join(" | "));
  slide(45);
  check(element("x-cap").value === "30" && element("x-size").textContent === "30 GB" && /This Mac has no room for more: Origami leaves some free\.$/.test(edge()), "the slider stops at the drive's room and says why");
  await element("x-use").listeners.click(); await settle();
  check(JSON.stringify(hotPosts().pop()) === '{"size":"30GB"}', "Change size sends the size alone");
  card(deepseek(at())); await openHot(); slide(12); element("x-auto").listeners.click();
  check(element("x-auto").attrs["aria-pressed"] === "true" && run("xDirty()") === false, "Automatic goes back to the automatic size");
  slide(0);
  check(/^No hot copy: everything memory does not hold is read from the model's own drive\.$/.test(note()) && /Origami stops reading the copy\. Its files stay until you clear them\./.test(element("x-plan").textContent), "at the left end there is no copy, and its files stay");
  await element("x-use").listeners.click(); await settle();
  check(JSON.stringify(hotPosts().pop()) === '{"size":"off"}', "which is saved as off");
  card(deepseek(at({ tokens: 300 }))); await openHot();
  check(/Still learning: 300 tokens counted\.$/.test(note()) && !/last one in/.test(edge()), "too few tokens counted: still learning");
  card(deepseek(at({ counted_uses: 0, bars: [] }))); await openHot();
  check(element("land").hidden && /^Nothing counted yet\./.test(note()) && element("x-cap").max === "30", "with no uses counted there is no slope; the slider still sets a size");
  const old = pop({}); old.bars = old.bars.map((b) => b.slice(0, 5)); delete old.counted_misses;
  card(deepseek(at({}, { popularity: old }))); await openHot();
  check(/It would hold 88% of what is used\./.test(element("x-hundred").innerHTML), "without counted misses it says the share of what is used");
  // A model that is not loaded: its own use is read, the same slider works, and the change waits for its next load.
  card(deepseek(at())); const kept = run("JSON.stringify(models)");
  run('models = [{ id: "qwen3.8-flash-next-4bit", origami: { model: "qwen3.8-flash-next-4bit", setting: "qwen" } }]');
  routes["v1/hot-copy/usage"] = { ...at(), model: "qwen3.8-flash-next-4bit", loaded: false, cap: 2e10 }; routes["v1/hot-copy"] = { saved: ["hot_copy"], restart: false, model: "qwen3.8-flash-next-4bit", applies: "next_load" };
  await openHot("qwen3.8-flash-next-4bit");
  check(sent.some((r) => r.path === "v1/hot-copy/usage?model=qwen3.8-flash-next-4bit") && note() === "<b>40 experts</b> of the 100 used so far." && element("x-now").hidden, "a model that is not loaded shows what it used, without the loaded model's readings");
  slide(12);
  check(/^When Qwen3\.8 Flash Next next loads, it shrinks by itself, after replies\.$/.test(element("x-plan").textContent), "its change waits for its next load: " + element("x-plan").textContent);
  await element("x-use").listeners.click(); await settle();
  check(JSON.stringify(hotPosts().pop()) === '{"size":"12GB","model":"qwen3.8-flash-next-4bit"}' && /^Saved\. It applies when Qwen3\.8 Flash Next next loads\.$/.test(element("experts-note").textContent),
    "the size is saved for that model: " + JSON.stringify(hotPosts().at(-1)) + " " + element("experts-note").textContent);
  routes["v1/hot-copy/usage"] = [{ error: { message: "This model has no hot copy." } }, 404]; await openHot("qwen3.8-flash-next-4bit");
  check(element("experts-note").textContent === "This model has no hot copy.", "a model whose use cannot be read says why");
  run("closeCopy(); models = " + kept);
}
// More drives: a copy place on Fast after This Mac's (its ranks start where This Mac's 20 GB end), T7 offered unused, the
// model's own drive offered with its reason. Ticking T7 adds a place with the automatic size; saving posts every place;
// unticking a place asks whether to delete its files (default keep).
{
  const uses = [1000, 800, 600, 400, 200, 100, 50, 20, 10, 0], bars = uses.map((u, i) => [10, 5e9, u, Math.round(u / 10) + 5, Math.max(0, Math.round(u / 10) - 5)]);
  const pop = (extra) => ({ bars, counted_uses: 3180, experts: 100, bytes: 5e10, tokens: 5000, held_experts: 40, held_bytes: 2e10, ...extra });
  const mac = { ...choices[0], free_bytes: 3e10, room_bytes: 3e10 };
  const first = hotRow({ state: "ready", bytes: 2e10, records: 40, has_counts: true, can_build: true, budget_bytes: 2e10, choices: [mac, choices[1]], popularity: pop(), place: 0, rank: 0 });
  const fast = hotRow({ drive: "Fast", path: "/Volumes/Fast/Origami/hot-copy/family-k/hot", place: 1, rank: 1, place_folder: "/Volumes/Fast/Origami/hot-copy", state: "ready", bytes: 1e10,
    records: 20, cap: 1e10, budget_bytes: 1e10, free_bytes: 6e10, reserve_bytes: 2e10, speed_bytes_per_second: 2.9e9, duplicates: 3,
    choices: [{ drive: "Fast", path: "/Volumes/Fast", free_bytes: 6e10, room_bytes: 5e10, status: "goes here" }], popularity: pop({ before_bytes: 2e10, held_bytes: 1e10, held_experts: 20 }) });
  const unused = [{ drive: "T7", path: "/Volumes/T7", folder: "/Volumes/T7/Origami/hot-copy", free_bytes: 2e11, speed_bytes_per_second: null, why_not: null },
    { drive: "ExternalSSD", path: "/Volumes/ExternalSSD", folder: "/Volumes/ExternalSSD/Origami/hot-copy", free_bytes: 359e9, speed_bytes_per_second: 2.1e9, why_not: "the model's own drive" }];
  const places = (rows) => { const s = deepseek(first); s.experts_from.sources = s.experts_from.sources.concat(rows); s.experts_from.unused_drives = unused; return s; };
  const box = () => element("x-places").innerHTML;
  routes["v1/hot-copy"] = { hot_copy: {} };
  card(places([fast])); await openHot();
  check(!element("x-places-row").hidden && /data-place="0" checked aria-label="Keep a copy on Fast"/.test(box()) && /data-place="1" aria-label="Keep a copy on T7"/.test(box())
    && /data-place="2" disabled aria-describedby="x-pl-2-why"/.test(box()) && /The model&#39;s own drive\./.test(box())
    && element("x-pl-0-facts").textContent === "reads 2.9 GB a second, 60.0 GB free, ready, 20 experts" && element("x-pl-1-facts").textContent === "speed not measured yet, 200.0 GB free, not used",
    "each further drive with its speed, free space and state; a drive that cannot hold one says why");
  check(element("x-pl-0-cap").value === "10" && element("x-pl-0-cap").max === "50" && /^10 GB on Fast adds 9% of what is used, after the faster drives\. 3 experts here are also on a faster drive\.$/.test(element("x-pl-0-note").textContent),
    "a place's size counts after the faster drive's, with its duplicates said: " + element("x-pl-0-note").textContent);
  check(element("x-places-save").disabled && element("x-places-why").textContent === "Tick a drive or move a size to save.", "nothing to save says so");
  element("x-places").listeners.change({ target: { dataset: { place: "1" }, checked: true } });
  check(/^Automatic: 20 GB on T7 adds 3% of what is used, after the faster drives\.$/.test(element("x-pl-1-note").textContent) && !element("x-places-save").disabled,
    "ticking an unused drive adds a place with the automatic size, after both faster drives: " + element("x-pl-1-note").textContent);
  element("x-places").listeners.input({ target: { dataset: { pcap: "0" }, value: "15" } });
  routes["v1/hot-copy"] = { hot_copy: {}, hot_copies: [], restart: true };
  const t7 = hotRow({ drive: "T7", path: "/Volumes/T7/Origami/hot-copy/family-k/hot", place: 2, rank: 2, place_folder: "/Volumes/T7/Origami/hot-copy", state: "learning", cap: "auto",
    free_bytes: 2e11, reserve_bytes: 2e10, choices: [{ drive: "T7", path: "/Volumes/T7", free_bytes: 2e11, room_bytes: 1.8e11, status: "goes here" }] });
  const after = places([{ ...fast, cap: 1.5e10 }, t7]), statusBefore = routes["v1/status"];
  after.experts_from.unused_drives = unused.slice(1); routes["v1/status"] = after;
  await element("x-places-save").listeners.click(); await settle();
  routes["v1/status"] = statusBefore;
  check(JSON.stringify(hotPosts().pop()) === '{"places":[{"folder":"/Volumes/Fast/Origami/hot-copy","size":"15GB"},{"drive":"/Volumes/T7","size":"auto"}]}'
    && element("experts-note").textContent === "Saved. Reload to apply: a new or removed drive is used once the model reloads.", "saving posts every place with its size and offers the reload");
  check(/data-place="0" checked aria-label="Keep a copy on Fast"/.test(box()) && /data-place="1" checked aria-label="Keep a copy on T7"/.test(box()) && element("x-pl-0-cap").value === "15"
    && element("x-places-save").disabled && element("x-places-why").textContent === "Tick a drive or move a size to save.",
    "after a save the drives are the refreshed status's: the saved size and the new drive stay, with nothing left to save");
  card(places([fast])); await openHot();
  const asked = confirmed.length;
  confirmAnswer = false;
  element("x-places").listeners.change({ target: { dataset: { place: "0" }, checked: false } });
  await element("x-places-save").listeners.click(); await settle();
  check(confirmed.length === asked + 1 && /^Also delete the hot copy's files on Fast\? Cancel keeps them\.$/.test(confirmed.at(-1)) && JSON.stringify(hotPosts().pop()) === '{"places":[],"delete_removed":false}',
    "removing a drive asks about its files, keeping them by default");
}
// A copy job's end: no "Apply and reload" (nothing to apply; the model reloads by itself), the front's outcome line, and
// the note announcing it goes.
const qwenRows = { status: "ready", model: { name: "qwen3.8-flash-next-4bit" }, settings: {}, requests: { recent: [] }, experts_from: { released: "4-bit",
  split: { reads: 100, memory: 0.6, hot_copy: 0.1, model_drive: 0.3 }, copy_to: [{ drive: "Fast", path: "/Volumes/Fast", free_bytes: 5e11, status: "has room", bytes: 1e11 }], sources: [
  { role: "all", drive: "internal drive", path: "/Users/me/q", bytes: 2e11, state: "not_read", read_share: 0, detail: "The 4-bit copy on G is read instead." },
  { role: "pack", bits: 4, drive: "G", path: "/Volumes/G/Origami/store/q-1", bytes: 1e11, state: "reading", read_share: 0.3 },
  hotRow({ path: "/Users/me/o/store/q-1", bytes: 18e9, state: "not_built", can_build: true, read_share: 0.1 })] } };
c = card(qwenRows);
check(/All experts, 4-bit<\/b>, on G\. Reading\./.test(c.table) && /The model<\/b>, on This Mac\. Not read\./.test(c.table) && /data-xact="build">Build now/.test(c.acts) && /data-xact="copy:\/Volumes\/Fast">Copy to Fast/.test(c.acts),
  "Qwen: each place it reads from, Build now, and a further copy on a drive with room");
routes["v1/hot-copy"] = [{ saved: ["stores"], job: "hot-copy" }, 202]; confirmAnswer = true; confirmed = []; await click("copy:/Volumes/Fast"); await settle();
check(JSON.stringify(hotPosts().pop()) === '{"copy":"/Volumes/Fast"}' && element("experts-note").textContent === "Saved. Copying the experts; if that changes the copies, the model reloads after the current reply."
  && /another copy of the 4-bit experts to Fast \(up to 100 GB, about 17 min\), so replies read from both drives, then reloads/.test(confirmed[0]), "Copy to says what it writes and how long, then sends the drive");
const hotJob = (state) => ({ job: { kind: "hot-copy", title: "Copying the experts", state, stage: "copy", seconds: 40, started: 7000, percent: state === "done" ? 1 : 0.5, lines: [],
  ...(state === "done" ? { ended: 7040, message: "18.0 GB copied; the model reloads after the current reply to use it." } : {}) } });
routes["v1/jobs"] = hotJob("running"); await run("refresh()"); await settle();
check(/Saved\. Copying the experts/.test(element("experts-note").textContent), "the note stays while the copy runs");
routes["v1/jobs"] = hotJob("done"); await run("refresh()"); await settle();
check(element("job-stage").textContent === "18.0 GB copied; the model reloads after the current reply to use it." && element("experts-note").textContent === "",
  "a finished copy job says what it copied and that the model reloads, not Apply, and the card's note goes");
routes["v1/jobs"] = { job: null }; await run("refresh()"); await settle();
// Without a pack: the button names the 4-bit copy, and a declined confirm sends nothing.
c = card({ ...qwenRows, experts_from: { ...qwenRows.experts_from, sources: qwenRows.experts_from.sources.filter((r) => r.role !== "pack") } });
confirmAnswer = false; confirmed = []; postsBefore = hotPosts().length; await click("copy:/Volumes/Fast"); await settle();
check(/>Copy all experts, 4-bit, to Fast</.test(c.acts) && /all experts, 4-bit, to Fast \(100 GB, about 17 min\), then reloads/.test(confirmed[0]) && hotPosts().length === postsBefore,
  "Copy all experts names the 4-bit copy; declined, nothing starts");
c = card({ status: "ready", model: { name: "q-gguf" }, settings: {}, experts_from: { released: "Q4_K", no_hot_copy: "This model reads all its experts from one file; it has no hot copy yet.",
  split: { reads: 0 }, sources: [{ role: "all", drive: "internal drive", path: "/Users/me/g", bytes: 2e10, state: "reading", read_share: null, detail: null }] } });
check(!/Hot copy/.test(c.table) && /no hot copy yet/.test(c.unused) && c.acts === "", "Qwen GGUF has no hot copy row and says why");
// Is it faster: the median of replies with and without the hot copy, only with three or more on each side.
const replies = (list) => list.map(([tps, hot], i) => ({ time: "2026-10-31T10:0" + i + ":00Z", decode_tps: tps, completion_tokens: 200, hot_copy: hot }));
const withReplies = (list) => ({ ...deepseek(hotRow({ state: "ready", bytes: 4e10, records: 5212 })), requests: { recent: replies(list) } });
card(withReplies([[3.0, false], [3.2, false], [3.1, false], [3.5, true], [3.9, true], [3.6, true], [3.7, true]]));
check(element("x-speed").textContent === "Writing with the hot copy: 3.7 tokens a second (median of 4 replies), 3.1 without it (3 replies).", "the writing speed with and without the hot copy, as medians");
card(withReplies([[3.0, false], [3.2, false], [3.5, true], [3.9, true], [3.6, true]]));
check(element("x-speed").textContent === "", "too few replies on one side: nothing is said");
// Leftover settings: named, with one Clear that removes them from the settings file.
routes["v1/config"] = { saved: ["expert_bits", "stores"], restart: true };
const unused = [{ key: "expert_bits", label: "expert_bits 3 (settings file)", why: "no longer an option" }, { key: "stores", label: "Expert folders /Volumes/G/o", why: "this model writes nothing there" }];
card({ ...deepseek(hotRow({ state: "learning" })), experts_from: { ...deepseek(hotRow({ state: "learning" })).experts_from, unused_settings: unused } });
check(/Not used by DeepSeek-V4\.1-Flash: expert_bits 3 \(settings file\) .*Expert folders \/Volumes\/G\/o.*data-xact="clear">Clear/.test(element("x-unused").innerHTML), "settings that do nothing for this model are named with a Clear");
await element("x-unused").listeners.click({ target: { closest: () => ({ dataset: { xact: "clear" }, toggleAttribute: noop }) } }); await settle();
const cleared = JSON.parse(sent.filter((r) => r.path === "v1/config").pop().body);
check(cleared.expert_bits === "" && cleared.stores === "" && element("x-unused").innerHTML === "" && /^Cleared/.test(element("experts-note").textContent), "Clear removes them, and the line goes");
// A family's saved memory limit shows as saved.
routes["v1/plan"] = { settings: { context: 131072, quality: "exact", memory_limit: 25.77e9 }, quality: { allowed: true, levels: [{ name: "exact" }, { name: "dynamic" }, { name: "fast" }] }, context: { limit: 131072 },
  experts: { cache_experts: 900, total: 10000 }, memory: { cap_bytes: 25.77e9, most_bytes: 27e9, ram_bytes: 34359738368, split: [] }, drives: [] };
await run("loadSetup(status)"); await settle();
check(element("o-memory").textContent === "up to 25.8 GB" && !("memory_limit" in run("changes()")), "saved memory reads in the decimal GB the setting takes and is not resent");
// A server that needs its key: the page asks for it (no command to run on an iPad), keeps it in this browser and sends it.
const ready = routes["v1/status"];
routes["v1/status"] = [{ error: { message: "This server needs its API key" } }, 401]; await run("refresh()"); await settle();
check(!element("keyask").hidden && element("page").hidden && element("chip-text").textContent === "Needs its key" && element("keyask-note").textContent === "", "a 401 asks for the key, in a field, with nothing behind it");
element("keyask-input").value = " 0123456789abcdef0123 "; routes["v1/status"] = ready;
await element("keyask-use").listeners.click(); await settle();
check(run('localStorage.getItem("origami-key")') === "0123456789abcdef0123" && sent.filter((r) => r.path === "v1/status").pop().headers.Authorization === "Bearer 0123456789abcdef0123"
  && element("keyask").hidden && !element("page").hidden, "a pasted key is kept in this browser and sent; the field goes and the page shows once it works");
routes["v1/status"] = [{ error: { message: "This server needs its API key" } }, 401]; await run("refresh()"); await settle();
check(/not accepted/.test(element("keyask-note").textContent) && element("keyask-input").attrs["aria-invalid"] === "true", "a key that stops working says so");
routes["v1/status"] = ready; await run("refresh()"); await settle();
// Access: other devices on the network after a restart, which a launchd service gets from here; then the address
// with the key, and its QR code.
const lanState = (o) => ({ listen: "local", listening: "local", port: 11439, urls: ["http://MINI.local:11439/dashboard", "http://192.168.1.24:11439/dashboard"],
  key_required: true, key_setting: "lan_key", restart: true, ...o });
routes["v1/lan"] = lanState(); await run("loadAccess()"); await settle();
check(element("acc-open-box").hidden && element("acc-key-row").hidden && element("acc-save").disabled, "this Mac only: no address, no key choice, nothing to save");
element("acc-lan").checked = true; element("acc-listen").listeners.change(); await settle();
check(!element("acc-key-row").hidden && element("acc-key").checked && run("JSON.stringify(accessChanges())") === '{"listen":"lan"}' && !element("acc-save").disabled, "choosing the network offers the key, on, and Save");
element("acc-key").checked = false;
check(run("JSON.stringify(accessChanges())") === '{"listen":"lan","lan_key":"off"}', "turning the key off is saved with it");
element("acc-key").checked = true;
routes["v1/config"] = { saved: ["listen"], restart: true }; routes["v1/lan"] = lanState({ listen: "lan" });
await element("acc-save").listeners.click(); await settle();
check(JSON.parse(sent.filter((r) => r.path === "v1/config").pop().body).listen === "lan" && !element("acc-restart").hidden && /once it restarts: Restart Origami now/.test(element("acc-note").textContent),
  "saved, it says it applies at a restart and offers one");
routes["v1/restart"] = [{ restarting: true }, 202]; routes["v1/lan"] = lanState({ listen: "lan", listening: "lan", key: "feedface0123456789", qr: "data:image/png;base64,AAAA" });
await element("acc-restart").listeners.click(); await settle();
check(sent.some((r) => r.path === "v1/restart" && r.method === "POST") && run("restarting") && /Restarting/.test(element("acc-note").textContent), "Restart asks Origami to restart and waits for it");
await run("refresh()"); await settle();
check(!run("restarting") && !element("acc-open-box").hidden && element("acc-url").textContent === "http://MINI.local:11439/dashboard#key=feedface0123456789"
  && element("acc-qr").src === "data:image/png;base64,AAAA" && !element("acc-qr").hidden && element("acc-keytext").textContent === "feedface0123456789"
  && /Origami is on this network now/.test(element("acc-note").textContent), "once back on the network: the address with the key, its QR code and the key");
await settle();
check(element("c-url").textContent === "http://MINI.local:11439/v1" && JSON.parse(element("c-pi").textContent).providers.origami.baseUrl === "http://MINI.local:11439/v1",
  "on the network, Connect gives apps the network address, not 127.0.0.1");
routes["v1/lan"] = lanState({ listen: "lan", listening: "lan" }); await run("loadAccess()"); await settle();
check(element("acc-qr").hidden && element("acc-key-show").hidden && /shows on the Mac itself/.test(element("acc-open-hint").textContent), "another device is not shown the key or the code");
// On that device (it got in with its key): the key it holds, to copy for its home-screen app; Tailscale's address named.
run('location.hostname = "192.168.1.24"'); routes["v1/lan"] = lanState({ listen: "lan", listening: "lan", urls: [...lanState().urls, "http://100.64.0.10:11439/dashboard"] });
await run("loadAccess()"); await settle();
check(!element("acc-key-show").hidden && element("acc-keytext").textContent === "0123456789abcdef0123" && element("acc-open-head").textContent === "This device"
  && /Add to Home Screen/.test(element("acc-open-hint").textContent) && element("acc-qr").hidden
  && /100\.64\.0\.10:11439\/dashboard \(Tailscale or another VPN\)$/.test(element("acc-more").textContent) && !/192\.168\.1\.124:11439\/dashboard \(/.test(element("acc-more").textContent),
  "another device sees its own key to copy, its own title and Tailscale's address named");
element("acc-lan").checked = false; element("acc-local").checked = true; element("acc-listen").listeners.change(); await settle();
check(/This device then loses its connection\./.test(element("acc-local-hint").textContent), "choosing this Mac only on another device says that device loses its connection");
element("acc-lan").checked = true; element("acc-local").checked = false; element("acc-listen").listeners.change(); await settle();
run('location.hostname = "127.0.0.1"');
// The day's replies: how many, whose, and the last one in words; one far slower than usual says why, an ordinary one only
// how it compares; a request macOS kept interrupting on the GPU says so.
{
  const reply = (at, extra) => ({ time: new Date(Date.now() - at * 60e3).toISOString(), model: "glm-5.3-flash", level: "close", effort: "medium", prompt: 8000, cached: 6000, written: 400, tps: 4.6, read_s: 20, write_s: 87, seconds: 107, finish: "stop", ...extra });
  const today = { day: "2026-10-31", today: true, usual: [{ model: "glm-5.3-flash", level: "close", tps: 4.5, replies: 30 }] }, shown = () => element("one").innerHTML.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
  routes["v1/replies"] = { ...today, replies: [reply(90), reply(50, { written: 12, tps: null }), reply(3)] };
  await run("loadReplies(null)"); await settle();
  check(!element("day").hidden && element("day-title").textContent === "3 replies today" && element("day-next").hidden && !element("day-back").hidden
    && /400 tokens at 4\.6 a second ?, usual for GLM\. The prompt was 8,000 tokens, 75% remembered\. ?GLM 5\.3 Flash, Close, medium thinking/.test(shown()) && /Reading 20 s, Writing 87 s/.test(element("one").innerHTML),
    "the day's replies and the last one in words: " + shown());
  run("pickReply(1)");
  check(/12 tokens ?\. Too short to time\./.test(shown()), "a reply too short to time says so");
  run("dayMove(-1)"); await settle();
  check(sent.some((r) => r.path === "v1/replies?day=2026-10-30"), "the day before is asked for");
  routes["v1/replies"] = { day: "2026-10-30", today: false, replies: [reply(1500, { finish: "gpu_interrupted" })], usual: [] };
  await run('loadReplies("2026-10-30")'); await settle();
  check(element("day-title").textContent === "1 reply on 30 October" && !element("day-next").hidden && /It was interrupted by macOS \(GPU busy\)\./.test(shown()), "another day has its date, and an interruption is named: " + shown());
  routes["v1/replies"] = { ...today, replies: [] }; await run("loadReplies(null)"); await settle();
  check(element("day").hidden && !element("recent").hidden && /No replies yet/.test(element("recent").innerHTML) && /data-copy-text="origami"/.test(element("recent").innerHTML), "before the first reply: the two things an app needs");
  delete routes["v1/replies"]; run("dayAsked = null");
}
// Sampling: the model's recommendation per mode, Custom dials for every mode, the override; Apply saves and reloads.
const mode = (t, p, pp) => ({ temperature: t, top_p: p, top_k: 20, min_p: 0, presence_penalty: pp });
const rec = { thinking: mode(0.6, 0.95, 0), non_thinking: mode(0.7, 0.8, 1.5), tools: mode(0.2, 0.9, 0), source: "generation_config.json" };
run(`showSampling(${JSON.stringify({ defaults: { sampling: rec, sampling_recommended: rec, sampling_override: false }, settings: { sampling: { value: "recommended", source: "default" } } })})`);
check(/<td>Creativity<\/td><td class="r">0\.6<\/td><td class="r">0\.7<\/td><td class="r">0\.2<\/td>/.test(element("sm-table").innerHTML)
  && /<td>Repetition brake<\/td><td class="r">Off<\/td><td class="r">1\.5<\/td><td class="r">Off<\/td>/.test(element("sm-table").innerHTML) && /^What its generation_config\.json names/.test(element("sm-source").textContent)
  && element("sm-recommended").checked && element("sm-dials").disabled && element("sm-reset").disabled && run("JSON.stringify(samplingChanges())") === "{}", "the recommendation shows per mode, its dials still, nothing to apply");
check(element("o-sm-temperature").textContent === "0.7" && element("o-sm-presence_penalty").textContent === "1.5" && element("o-sm-min_p").textContent === "None", "the dials show its values in plain words");
element("sm-custom").checked = true; element("sm-choice").listeners.change();
element("sm-temperature").value = "1.2"; element("sm-temperature").listeners.input();
check(!element("sm-dials").disabled && !element("apply").disabled && !element("savebar").hidden && !element("sm-reset").disabled
  && run("JSON.stringify(samplingChanges())") === '{"sampling":"custom","temperature":"1.2","top_p":"0.8","top_k":"20","min_p":"0","presence_penalty":"1.5"}', "Custom saves every value, for every mode");
check(!element("m-sm-temperature").hidden && /the model's 0\.7/.test(element("m-sm-temperature").textContent) && /the model's 1\.5/.test(element("m-sm-presence_penalty").textContent), "Custom marks the model's own value under each slider");
element("sm-override").checked = true; element("sm-override").listeners.change();
check(run("samplingChanges().sampling_override") === "true", "the switch is saved with them");
routes["v1/config"] = { saved: ["sampling"] }; routes["v1/reload"] = {};
await element("apply").listeners.click(); await settle();
const smBody = JSON.parse(sent.filter((r) => r.path === "v1/config").pop().body);
check(smBody.temperature === "1.2" && smBody.sampling_override === "true" && sent[sent.length - 1].path !== "v1/config" && sent.some((r) => r.path === "v1/reload")
  && run("reloadBy") === "apply", "Save and reload sends the word choice with the rest and reloads");
run("reloading = false; liveState = 'ready'");
// The saved custom set comes back: the dials show it, Reset goes back to the recommendation and clears the values.
const custom = { thinking: mode(1.2, 0.8, 1.5), non_thinking: mode(1.2, 0.8, 1.5), tools: mode(1.2, 0.8, 1.5), source: "custom" };
run(`showSampling(${JSON.stringify({ defaults: { sampling: custom, sampling_recommended: rec, sampling_override: true }, settings: { sampling: { value: "custom", source: "model" } } })})`);
check(element("sm-custom").checked && element("o-sm-temperature").textContent === "1.2" && element("sm-override").checked && run("JSON.stringify(samplingChanges())") === "{}", "the saved custom set shows, nothing to apply");
element("sm-reset").listeners.click();
check(element("sm-recommended").checked && element("o-sm-temperature").textContent === "0.7"
  && run("JSON.stringify(samplingChanges())") === '{"sampling":"recommended","temperature":"","top_p":"","top_k":"","min_p":"","presence_penalty":""}', "Reset goes back to the recommendation and clears the custom values");
// Given at launch (a flag or ORIGAMI_*): the group stays put and says why.
run(`showSampling(${JSON.stringify({ defaults: { sampling: rec, sampling_recommended: rec, sampling_override: false }, settings: { temperature: { value: "0.3", source: "flag" } } })})`);
check(element("sm-group").disabled && /command that started Origami/.test(element("sm-note").textContent), "a sampling flag holds the group");
// Stop and unload: the front says stopping, then stopped (503, with what came back); the setup greys out, the strip shows
// the freed memory, and Start (the header's or the notice's) loads the model again. A busy model asks first.
const stoppedBody = (status, freed) => [{ status, version: "2.3.3-dev", model: "glm-5.3-flash", ram_bytes: 34359738368, freed_bytes: freed, note: null, wait_seconds: 30,
  error: { code: "stopped", message: "Origami is stopped; press Load now on its dashboard (this server's address in a browser) or run origami start on its Mac", type: "server_unavailable" } }, 503];
routes["v1/jobs"] = { job: null };
routes["v1/status"] = { status: "ready", version: "2.3.3-dev", model: { name: "GLM-5.3-Flash", fingerprint: "glm2" }, requests: { recent: [], current: { phase: "decode", output_pieces: 40 } },
  settings: { context: { value: "32k", source: "config" }, quality: { value: "exact", source: "config" } }, quality_levels: ["exact", "dynamic", "fast"], mac: { gpu: "Apple M2 Pro", memory_bytes: 34359738368 } };
await run("refresh()"); await settle();
check(!element("power").hidden && !element("power").disabled && element("power").textContent === "Stop and unload", "during a reply Now offers Stop and unload");
confirmed = []; confirmAnswer = false; await element("power").listeners.click(); await settle();
check(confirmed.length === 1 && /gets up to 30 s to finish/.test(confirmed[0]) && !sent.some((r) => r.path === "v1/stop"), "a reply being written asks first; declined, nothing stops");
routes["v1/stop"] = [stoppedBody("stopping", null)[0], 202];
const readyBusy = routes["v1/status"]; routes["v1/status"] = stoppedBody("stopping", null);
run(`live(${JSON.stringify(readyBusy)})`);
confirmAnswer = true; await element("power").listeners.click(); await settle();
check(sent.some((r) => r.path === "v1/stop" && r.method === "POST") && element("chip-text").textContent === "Unloading" && element("power").attrs["aria-busy"] === "true"
  && element("power").disabled && element("dials").disabled && element("model").disabled, "stopping: the button turns, the chip says Unloading, the setup waits");
routes["v1/status"] = stoppedBody("stopped", 23500000000); await run("refresh()"); await settle();
check(element("chip-text").textContent === "Resting" && element("stage-h").textContent === "Resting" && /about 24 GB of memory is back with this Mac/.test(element("stage-pre").textContent) && element("power").textContent === "Load now"
  && element("power").attrs["aria-busy"] === "false" && !element("power").disabled && element("num").hidden && element("figs").hidden, "stopped: what came back, no old figures, and Load now: " + element("stage-pre").textContent);
check(element("notice").hidden && element("apply").disabled && element("measure").disabled, "stopped is indicated in the header without a redundant notice; inference actions wait");
routes["v1/start"] = [{ status: "loading", model: "glm-5.3-flash" }, 202];
await element("notice-retry").listeners.click(); await settle();
check(sent.some((r) => r.path === "v1/start" && r.method === "POST") && run("reloading && reloadBy") === "power" && element("power").attrs["aria-busy"] === "true", "the notice's Start starts it; the header's button turns");
routes["v1/status"] = [{ status: "loading", version: "2.3.3-dev", model: "glm-5.3-flash" }, 503]; await run("refresh()"); await settle();
check(element("chip-text").textContent === "Loading" && element("power").textContent === "Load now" && element("power").disabled, "loading again: Loading, its button turning");
// A one-model server (no jobs: not Origami's front) has no Stop.
routes["v1/jobs"] = [{ error: { message: "not here" } }, 404]; routes["v1/status"] = { status: "ready", version: "2.3.3-dev", model: { name: "GLM-5.3-Flash", fingerprint: "glm3" }, requests: { recent: [] } };
run("reloading = false"); await run("refresh()"); await settle();
check(element("power").hidden, "a one-model server's page shows no Stop");
// The tuning panel follows the running model's `tuning` (its key); Run tuning starts the memory search after asking.
const tuneLine = (tuning) => { run(`showSelfTune(${JSON.stringify({ tuning })})`); return element("st-line").textContent; };
tuneLine(undefined); check(element("st-go").hidden && element("st-options").hidden, "an older server (no tuning) shows no tuner");
check(tuneLine({ key: "tune-key" }) === "Times it here and suggests settings" && !element("st-go").hidden && /id="st-go">Run tuning</.test(readFileSync(process.argv[2], "utf8"))
  && !/st-check|st-undo/.test(readFileSync(process.argv[2], "utf8")), "a running model: Run tuning only, no Re-check or Undo");
routes["v1/jobs"] = { job: { kind: "tune", title: "Finding the fastest memory limit", state: "running", stage: "Loading at 21.0GB", lines: [], seconds: 5, started: 5000, percent: 0.1 } };
run("initial = current(); modelChoice = modelInitial; smSaved = null; reloading = false");
const tuneJobPosts = () => sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").length, postsBeforeTune = tuneJobPosts();
tuneLine({ key: "tune-key" }); confirmed = []; confirmAnswer = false; await fire("st-go"); await settle();
check(confirmed.length === 1 && tuneJobPosts() === postsBeforeTune, "the memory search asks first");
confirmAnswer = true; await fire("st-go"); await settle(); confirmAnswer = false;
check(JSON.parse(sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").pop().body).mode === "memory" && run("job.kind") === "tune"
  && element("st-go").attrs["aria-busy"] === "true" && element("st-go").disabled, "Run tuning starts the memory search; its button turns");
run(`showJob(${JSON.stringify({ kind: "tune", title: "Finding the fastest memory limit", state: "done", stage: "done", lines: ["Measured: 3 trials. Next: nothing."], seconds: 480, started: 5000 })})`);
check(element("job-stage").textContent === "Measured: 3 trials. Next: nothing." && !element("st-go").disabled, "done: the tuner's own last line, and the button is back");
// A successful process exit is not a successful tuning outcome. Terminal reasons must not trigger completion work.
run("let tuningCompletions = 0; const savedJobDone = jobDone; jobDone = () => { tuningCompletions += 1; }");
for (const [state, outcome, reason] of [["interrupted", "aborted", "The loaded model changed. Settings unchanged."],
  ["incomplete", "incomplete", "The time limit ended before every mode was measured."]]) {
  const started = 5100 + sent.length + reason.length;
  run(`showJob(${JSON.stringify({ kind: "tune", title: "Comparing quality modes", state: "running", stage: "Measuring", lines: [], seconds: 20, started, percent: 0.7 })})`);
  const sentBeforeOutcome = sent.length;
  run(`showJob(${JSON.stringify({ kind: "tune", title: "Comparing quality modes", state, outcome, stage: reason, message: reason, lines: [], seconds: 30, started, percent: 1 })})`);
  await settle();
  check(element("job-title").textContent.endsWith(": " + state) && element("job-stage").textContent === reason
    && element("job-track").hidden && element("job-track").getAttribute("aria-valuenow") === null
    && element("job-fill").style.width !== "100%" && element("job-button").textContent === "Dismiss"
    && run("tuningCompletions") === 0 && sent.length === sentBeforeOutcome,
    outcome + ": clear terminal reason, no success progress or completion/apply/reload work");
}
run(`showJob(${JSON.stringify({ kind: "tune", title: "Comparing quality modes", state: "running", stage: "Measuring", lines: [], seconds: 2, started: 5200, percent: 0.5 })})`);
run(`showJob(${JSON.stringify({ kind: "tune", title: "Comparing quality modes", state: "done", stage: "Comparison ready", lines: ["Comparison ready. Settings unchanged."], seconds: 4, started: 5200, percent: 1 })})`);
check(run("tuningCompletions") === 1 && !element("job-track").hidden && element("job-track").getAttribute("aria-valuenow") === "100",
  "a completed comparison still finishes normally after an incomplete job");
run("jobDone = savedJobDone; const savedTuneDashboard = dashboard, savedTuneRevision = revision; revision = 'tune-fixture'; job = null;");
const comparisonRow = { quality: "dynamic", decode_tps: 1.2, first_token_seconds: 3, samples: 2, spread: 0.45 };
const showComparison = (result) => {
  run(`dashboard = ${JSON.stringify({ tuning_proposal: { kind: "tradeoffs", key: "tune-key", revision: "tune-fixture", results: [result] } })}`);
  tuneLine({ key: "tune-key" });
  return element("st-result").innerHTML;
};
let comparisonHTML = showComparison(comparisonRow);
check(/<th>Samples<\/th>/.test(comparisonHTML) && /<td>2<\/td>/.test(comparisonHTML) && /45%/.test(comparisonHTML)
  && /answer quality is not scored/.test(comparisonHTML) && /Large variation/.test(comparisonHTML)
  && /data-tune-apply="dynamic">Apply/.test(comparisonHTML) && !/data-blocked|disabled/.test(comparisonHTML),
  "a noisy comparison shows sample count, variation and caution while allowing manual Apply");
for (const invalid of [{ ...comparisonRow, samples: 1 }, { ...comparisonRow, decode_tps: null }, { ...comparisonRow, spread: -1 }]) {
  comparisonHTML = showComparison(invalid);
  check(/data-blocked disabled/.test(comparisonHTML), "incomplete or invalid measurements cannot be applied");
}
// An older build's timing proposal (kind "performance") is not offered.
run(`dashboard = ${JSON.stringify({ tuning_proposal: { kind: "performance", key: "tune-key", revision: "tune-fixture", entry: { gain: 0.12, values: { gpu_keepalive: false } } } })}`);
tuneLine({ key: "tune-key" });
check(element("st-result").innerHTML === "", "an older build's timing proposal shows nothing to apply");
run("dashboard = { last_tuning: { key: 'tune-key', outcome: 'incomplete', reason: 'Two measurements per mode are needed.' } }");
check(tuneLine({ key: "tune-key" }) === "Incomplete · settings unchanged"
  && element("st-note").textContent === "Two measurements per mode are needed.", "the tuning panel keeps the incomplete outcome and reason");
run("dashboard = savedTuneDashboard; revision = savedTuneRevision;");
// The page itself: Storage and folders is one closed section; the drive buttons the card replaced are gone.
const html = readFileSync(process.argv[2], "utf8");
// A quality comparison's time limit starts at 8 min (the memory search sets its own); the memory search is the first choice.
check(/<select id="st-budget"><option value="" selected>8 min<\/option>/.test(html) && /<select id="st-mode"><option value="memory">/.test(html),
  "the tuning time limit starts at 8 min; the memory search comes first");
check(/id="view-library" hidden>/.test(html) && !/Use as store|Hot copy here|Rebuild elsewhere|<h2>Drives<\/h2>/.test(html), "Storage has its own view; obsolete drive action buttons are absent");

// Shared snapshot: draft preservation, revision conflicts and action eligibility.
run('initial = current(); modelChoice = modelInitial; smSaved = null; conflict = false; reloading = false; applying = null; job = null; front = true; liveState = "ready"');
const snapshot = { revision: "r1", generation: "g1", configured_model: "glm-5.3-flash", active_model: "glm-5.3-flash", host: "Test host", can_tune: true, can_measure: true, reload_required: false,
  saved_settings: { context: { value: "32k" }, quality: { value: "exact" }, reasoning_effort: { value: "none" } }, job: null };
run(`acceptSnapshot(${JSON.stringify(snapshot)}); syncSaved(); gate()`);
run('$("quality").value = "1"; dialMoved()');
run(`acceptSnapshot(${JSON.stringify(snapshot)}); syncSaved()`);
check(element("quality").value === "1" && !run("conflict"), "ordinary refresh preserves an unsaved draft");
run(`acceptSnapshot(${JSON.stringify({ ...snapshot, revision: "r2" })}); gate()`);
check(element("quality").value === "1" && !run("conflict") && /based on older settings/.test(element("save-state").textContent), "a newer revision keeps the draft, marked as based on older settings (the server checks its keys)");
run(`acceptSnapshot(${JSON.stringify({ ...snapshot, revision: "r2", generation: "g2" })}); gate()`);
check(run("conflict") && element("save").disabled && /Changed elsewhere/.test(element("save-state").textContent), "a restarted server, which no longer knows the draft's base, asks for a review first");
await element("discard").listeners.click(); await settle();
check(!run("conflict"), "discard resolves an external-edit conflict");
run('initial = current(); modelChoice = modelInitial; smSaved = null; reloading = false; liveState = "ready"; ready = true');
run(`acceptSnapshot(${JSON.stringify({ ...snapshot, revision: "r2", can_tune: false })}); gate()`);
check(element("st-go").disabled && element("measure").disabled, "busy server snapshot disables tuning and measurements");
run(`acceptSnapshot(${JSON.stringify({ ...snapshot, revision: "r2", reload_required: true })}); gate()`);
check(!element("reload-saved").hidden && /Reload needed/.test(element("save-state").textContent) && element("st-go").disabled, "saved settings clearly require reload before benchmarking");
await run('post("v1/config", { quality: "dynamic" })');
check(sent.filter(r => r.path === "v1/config").pop().headers["If-Match"] === "r2", "saves carry the revision that the user reviewed");
run('offline = true; gate()');
check(element("page").disabled && element("save").disabled && /out of date/.test(element("save-state").textContent), "disconnection makes stale values explicit and blocks mutations");
run('offline = false; fsState = { models: false, listing: { path: "/old", writable: true }, resolve: () => {} }');
check(!run('fsChoosable({ path: "/read-only", writable: false })'), "folder destinations must be writable");
routes["v1/fs"] = [{ error: { message: "Disk disconnected" } }, 404];
await run('fsOpen("/gone")');
check(element("fs-choose").disabled && run("fsState.listing") === null, "failed folder navigation cannot choose the previously displayed destination");
// A late response from a closed dialog must not replace a newly opened dialog.
let releaseFolder;
routes["v1/fs"] = () => new Promise(resolve => { releaseFolder = resolve; });
const oldNavigation = run('fsOpen("/older")'); await settle();
run('fsDone(null); fsState = { models: false, listing: { path: "/newer" }, resolve: () => {} }');
releaseFolder(answer({ path: "/older", folders: [], models: [], crumbs: [] })); await oldNavigation;
check(run("fsState.listing.path") === "/newer", "late folder responses cannot cross dialog sessions");
run('fsDone(null)');

// Unified wired RAM: host-provided bounds, truthful live/saved values, atomic edits, and the reboot repair.
// Memory amounts in the page's decimal GB, as settings read them; only this Mac's own size is binary.
const GB = 1e9;
let wiredFixture = { physical_memory_bytes: 32 * 1073741824, os_headroom_bytes: 4.5 * GB, safe_max_budget_bytes: 27.5 * GB,
  system_limit_mib: 24576, system_limit_bytes: 24 * GB, effective_limit_bytes: 24 * GB, system_default: false,
  metal_recommended_bytes: 24 * GB, configured_budget_bytes: 26 * GB, active_budget_bytes: 24 * GB,
  usable_budget_bytes: 22 * GB, physical_footprint_bytes: 20 * GB, budget_mode: "explicit", temporarily_reduced: true,
  requires_raise: true, supported: true, persistent: false };
let wiredSnapshot = { ...snapshot, revision: "wired1", generation: "wired-generation", reload_required: false, wired_memory: wiredFixture,
  saved_settings: { ...snapshot.saved_settings, memory_limit: { value: "26GB" } } };
const wiredStatus = () => ({ status: "ready", model: { name: "GLM", fingerprint: "wired" }, settings: wiredSnapshot.saved_settings,
  requests: { recent: [] }, dashboard: wiredSnapshot });
routes["v1/dashboard"] = () => answer(wiredStatus());
routes["v1/jobs"] = { job: null };
run('dashboard = null; initial = null; smSaved = null; conflict = false; applying = null; reloading = false; job = null; offline = false; noModel = false; generation = null; revision = null; liveState = "ready"');
run(`acceptSnapshot(${JSON.stringify(wiredSnapshot)}); familySetup({settings: ${JSON.stringify(wiredSnapshot.saved_settings)}, quality_levels: ["exact", "dynamic", "fast"]}); gate()`);
check(run("memoryStops.at(-1)") === 27.5 && !element("memory").disabled && element("wired-saved").textContent === "26.0 GB"
  && element("wired-active").textContent === "24.0 GB" && element("wired-system").textContent === "24.0 GB",
  "wired RAM uses the host's fractional maximum and separates saved, active and system budgets");
check(/administrator.*this Mac/.test(element("wired-help").textContent) && /until reboot/.test(element("wired-help").textContent)
  && !element("wired-restore").hidden, "wired RAM explains local authorization and reboot lifetime, with repair when needed");
check(element("wired-usable").textContent === "22.0 GB" && element("wired-footprint").textContent === "20.0 GB",
  "wired RAM distinguishes the current allowance and process footprint from the loaded limit");
check(/Restore the ceiling/.test(element("wired-state").textContent),
  "the actionable system-ceiling mismatch takes priority over temporary pressure relief");
run('dashboard.wired_memory = { ...dashboard.wired_memory, requires_raise: false }; showWiredMemory()');
check(/temporarily reduced/.test(element("wired-state").textContent) && /recovers/.test(element("wired-state").textContent),
  "explicit pressure relief explains automatic recovery without a reload action");
run('dashboard.wired_memory = { ...dashboard.wired_memory, temporarily_reduced: false }; showWiredMemory()');
check(element("wired-state").textContent === "", "the pressure notice clears after recovery");
run(`dashboard.wired_memory = ${JSON.stringify(wiredFixture)}; showWiredMemory()`);
run('$("memory").value = $("memory").max; autoMemory = false; $("quality").value = "1"; dialMoved()');
const parseMemoryGB = value => /GB$/.test(value) ? Math.trunc(parseFloat(value) * 1e9) : NaN;
check(parseMemoryGB(run("changes().memory_limit")) === 27.5 * GB && /administrator approval/.test(element("wired-state").textContent),
  "the maximum saves explicit GB to byte precision without exceeding the machine's bound");
for (const ram of [32, 64, 128, 192]) {
  for (const extraMiB of [0, 1, 17, 123]) {
    const maximum = (ram - Math.max(3, ram / 8)) * 1073741824 - extraMiB * 1048576;
    const encoded = run(`memorySetting(${maximum} / GB)`), decoded = parseMemoryGB(encoded);
    check(Number.isFinite(decoded) && decoded <= maximum && maximum - decoded <= 1,
      `${ram} GB host, ${extraMiB} MiB adjustment: GB serialization roundtrips within one byte below its exact ceiling`);
  }
}
const wiredConfigBefore = sent.filter(r => r.path === "v1/config").length;
const wiredReloadBefore = sent.filter(r => r.path === "v1/reload").length;
routes["v1/memory/wired"] = [{ error: { message: "Administrator approval cancelled; nothing saved." } }, 403];
await run("apply(false)"); await settle();
const wiredDenied = sent.filter(r => r.path === "v1/memory/wired").at(-1);
check(wiredDenied.headers["If-Match"] === "wired1" && wiredDenied.signal.milliseconds === 135000 && JSON.parse(wiredDenied.body).quality === "dynamic"
  && sent.filter(r => r.path === "v1/config").length === wiredConfigBefore && run("dirty()")
  && /nothing saved/.test(element("apply-note").textContent), "wired save includes every edited setting and preserves the draft after authorization fails");
routes["v1/memory/wired"] = (_path, options) => {
  const values = JSON.parse(options.body);
  const parsed = values.memory_limit === "auto" ? null : parseMemoryGB(values.memory_limit);
  if (parsed != null && (!Number.isFinite(parsed) || parsed > wiredFixture.safe_max_budget_bytes)) return answer({error:{message:"Invalid memory size"}}, 400);
  wiredFixture = { ...wiredFixture, configured_budget_bytes: parsed,
    system_limit_bytes: 27.5 * GB, effective_limit_bytes: 27.5 * GB, requires_raise: false };
  wiredSnapshot = { ...wiredSnapshot, revision: "wired2", wired_memory: wiredFixture, reload_required: true,
    saved_settings: { ...wiredSnapshot.saved_settings, ...Object.fromEntries(Object.entries(values).map(([key, value]) => [key, {value}])) } };
  return answer({ saved: true, revision: "wired2", reload_required: true, wired_memory: wiredFixture });
};
await run("apply(false)"); await settle();
check(sent.filter(r => r.path === "v1/reload").length === wiredReloadBefore && !run("dirty()")
  && element("wired-saved").textContent === "27.5 GB" && element("wired-active").textContent === "24.0 GB",
  "Save applies both ceilings without reloading or presenting the saved budget as active");
// A reboot reports the automatic ceiling explicitly; a repair can leave an already-compatible model running.
wiredFixture = { ...wiredFixture, system_limit_mib: 0, system_limit_bytes: 0, system_default: true,
  effective_limit_bytes: 24 * GB, requires_raise: true };
wiredSnapshot = { ...wiredSnapshot, wired_memory: wiredFixture, reload_required: false };
run(`acceptSnapshot(${JSON.stringify(wiredSnapshot)}); gate()`);
check(element("wired-system").textContent === "Automatic · 24.0 GB" && !element("wired-restore").disabled,
  "the automatic macOS ceiling is not mislabeled as zero or unavailable");
routes["v1/memory/wired"] = (_path, options) => {
  wiredFixture = { ...wiredFixture, system_default: false, system_limit_bytes: 27.5 * GB, effective_limit_bytes: 27.5 * GB, requires_raise: false };
  wiredSnapshot = { ...wiredSnapshot, revision: "wired3", wired_memory: wiredFixture, reload_required: false };
  return answer({ saved: true, revision: "wired3", wired_memory: wiredFixture, reload_required: false });
};
await fire("wired-restore"); await settle();
check(sent.filter(r => r.path === "v1/reload").length === wiredReloadBefore && /restored until reboot/.test(element("wired-note").textContent)
  && element("wired-restore").hidden
  && parseMemoryGB(JSON.parse(sent.filter(r => r.path === "v1/memory/wired").at(-1).body).memory_limit) === 27.5 * GB,
  "restoring the saved ceiling sends explicit GB and avoids a reload when the server says none is needed");
run('autoMemory = true; dialMoved()');
routes["v1/memory/wired"] = () => answer({ saved: true, revision: "wired4", reload_required: true });
await run("apply(true)"); await settle();
check(JSON.parse(sent.filter(r => r.path === "v1/memory/wired").at(-1).body).memory_limit === "auto"
  && sent.filter(r => r.path === "v1/reload").length === wiredReloadBefore + 1,
  "Save and reload sends Automatic through the unified endpoint before reloading");
run('memoryRange(224 * GB, 200 * GB)');
check(run("memoryStops.at(-1)") === 224, "wired bounds follow a different Mac rather than a hardcoded 32 GB machine");
check(/<canvas id="crane" role="img"/.test(html) && /@media \(max-width: 700px\)/.test(html) && /prefers-reduced-motion/.test(html), "the crane stands on Now, the page has a phone layout, and motion can be turned off");

// An upstream error normalized by the front must not fall through to Ready or stale generation progress.
run('reloading = false; applying = null; job = null; offline = false; render({ status: "unavailable", upstream_http_status: 503, failure: "Reconnecting…", requests: { current: { phase: "decode", completion_tokens: 10 } } })');
check(element("chip-text").textContent === "Not responding" && element("chip").dataset.state === "unavailable"
  && run("liveState") === "unavailable" && element("num").hidden && element("figs").hidden && element("stage-h").textContent === "Waiting for an answer" && element("basis").textContent === "The model is not answering.",
  "unavailable upstream status preserves the unavailable state instead of Ready or stale Working");
run('live({ status: "ready", requests: { recent: [] } })');
check(element("chip-text").textContent === "Ready" && run("liveState") === "ready", "a later healthy status recovers the unavailable live strip");

// The four views. Every element the script names by id exists in the page (this stub page would make any up).
const pageIds = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]));
const missingIds = [...new Set([...script.matchAll(/\$\("([a-z0-9_-]+)"\)/g)].map((m) => m[1]))].filter((id) => !pageIds.has(id));
check(missingIds.length === 0, "every element the script names exists in the page" + (missingIds.length ? ": missing " + missingIds.join(", ") : ""));
check(["run", "library", "saved", "settings"].every((v) => new RegExp('data-view="' + v + '"').test(html) && new RegExp('id="view-' + v + '"').test(html)) && (html.match(/<button type="button" data-view="/g) || []).length === 4, "Now, Models, Saved and Settings each have a tab and a view");

// Now: the figures of the reply at hand. The big one is the speed (a share while the prompt is read), then how much of the
// prompt was remembered, how fast the rest was read and how full the context is; the last reply's stay for an hour with
// their age, and nothing of another model or of a stopped one is ever shown.
run('reloading = false; applying = null; conflict = false; job = null; offline = false');
const timed = { time: new Date().toISOString(), seconds: 40, prompt_tokens: 1000, cached_tokens: 250, completion_tokens: 200, decode_tps: 10, ttft_s: 12, finish: "stop",
  stage_seconds: { prompt_encoding: 1, restore_and_setup: 1, prefill_and_capture: 10, generation: 20, finalization: 2 } };
const nowStatus = { status: "ready", model: { name: "q2", experts: "low-bit experts from x.gguf (Q2_0): replies differ from the exact model" }, context: 131072, mac: { memory_bytes: 32 * 2 ** 30 },
  settings: { quality: { value: "exact" } }, requests: { recent: [timed] },
  memory: { cap_bytes: 30e9, budget_bytes: 24e9, footprint_bytes: 16e9, budget_mode: "explicit", temporarily_reduced: true },
  memory_learned: { limit_advice: { suggested_bytes: 25.5e9, text: "Fastest that this Mac kept: 25.5GB — 10.1 tok/s; your current limit 30.0GB — cut 2 times; set it with `origami config set memory_limit 25.5GB`" } },
  experts_from: { split: { reads: 100, memory: 0.5, hot_copy: 0.3, model_drive: 0.2 }, sources: [
    { role: "all", state: "reading", drive: "SSD", detail: null }, { role: "hot", state: "ready", drive: "internal drive", bytes: 1e10, budget_bytes: 4e10 }] } };
{
  const now = (requests, extra) => { run("pace = []; live(" + JSON.stringify({ ...nowStatus, ...extra, requests }) + ")"); return { big: element("num").hidden ? "" : element("nv").innerHTML.replace(/<[^>]+>/g, ""), unit: element("nu").textContent, head: element("stage-h").textContent, figs: element("figs").hidden ? "" : element("figs").innerHTML.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ") }; };
  const reading = { phase: "prefill", prompt_tokens: 14000, completed_prompt_tokens: 7000, reused_tokens: 4200, elapsed_s: 28 }, writing = { phase: "decode", prompt_tokens: 14000, completed_prompt_tokens: 14000, reused_tokens: 9800, completion_tokens: 300, decode_tps: 4.4, elapsed_s: 160, ttft_s: 92 };
  let n = now({ recent: [], current: reading });
  check(n.big === "50%" && n.unit === "of the prompt read, about 70 s to go" && n.head === "Reading your prompt" && /Prompt reused 30%/.test(n.figs) && /Prompt reading speed 100 tokens a second/.test(n.figs) && element("chip-text").textContent === "Reading, 50%",
    "while a prompt is read: its share, how long to go, what was remembered and how fast it reads: " + JSON.stringify(n));
  n = now({ recent: [timed], current: writing });
  check(n.big === "4.4" && n.unit === "tokens a second in this reply so far" && n.head === "Writing a reply" && /This reply , 2 min 40 s so far/.test(n.figs) && /Prompt reused 70% 9,800 of 14,000/.test(n.figs) && /Prompt reading speed 46/.test(n.figs) && /Tokens in context 14,300 11% of/.test(n.figs),
    "while it writes: this reply's figures, not the last one's: " + JSON.stringify(n));
  run("live(" + JSON.stringify({ ...nowStatus, requests: { recent: [timed], current: { ...writing, completion_tokens: 350, elapsed_s: 170 } } }) + ")");
  check(element("nv").innerHTML.replace(/<[^>]+>/g, "") === "5.0" && element("nu").textContent === "tokens a second, right now" && element("chip-text").textContent === "Writing, 5.0 tokens a second", "the speed right now, from this page's own readings");
  check(now({ recent: [], current: writing }, { usual: { tps: 4.5, replies: 30 } }) && element("stage-post").textContent === ", at its usual speed on this Mac.", "beside the usual speed on this Mac");
  const ago = (minutes) => ({ recent: [{ ...timed, prompt_tokens: 5000, time: new Date(Date.now() - minutes * 60e3).toISOString() }] });
  n = now(ago(4));
  check(n.big === "10.0" && n.unit === "tokens a second in the last reply, 4 min ago" && n.head === "Ready" && /Last reply , finished 4 min ago/.test(n.figs) && element("num").className === "num past", "idle: the last reply's speed with its age");
  check(now(ago(59)).big === "10.0" && now(ago(61)).big === "" && now(ago(61)).figs === "" && now(ago(61)).head === "Ready", "after an hour only Ready");
  check(/Prompt reading speed 63 tokens a second/.test(now({ recent: [timed] }).figs) && /First word after 12 s Only 100 new tokens, too few to time/.test(now({ recent: [{ ...timed, cached_tokens: 900 }] }).figs),
    "a prompt with under 500 new tokens has no reading speed: its wait is the start of a reply");
  run("reloading = true"); check(now({ recent: [timed] }).big === "" && now({ recent: [timed] }).figs === "", "nothing of the old model while another one loads"); run("reloading = false");
  run('live({ status: "stopped" }); showHealth({ status: "stopped" }); showWhy({ status: "stopped" })');
  check(element("num").hidden && element("figs").hidden && element("health").innerHTML === "" && element("why").hidden, "stopped, Now keeps none of the last model's numbers");
  run('live({ status: "loading", model: "first", loading: { seconds: 42, line: "reading the dense weights" } })');
  check(/^42 s · reading the dense weights$/.test(element("live-text").textContent) && /^Folding /.test(element("stage-h").textContent), "loading shows its seconds and the model's last line");
  // Unfolded: where this reply reads the model from, and what sets the speed, as facts.
  run("live(" + JSON.stringify({ ...nowStatus, requests: { recent: [], current: { ...writing, phase_counters: { decode_expert_lookups: 10000, decode_expert_hits: 8000, decode_expert_copy_bytes: 3e9, decode_expert_model_bytes: 1e9 } } }, speed_notes: [{ id: "x", text: "The drive reads slowly", fix: "Run `origami refresh`" }] }) + "); bird.open = true; showWhy(live.s)");
  check(/Where this reply reads the model from/.test(element("why").innerHTML) && /Memory 80%, Hot copy 15%, Drive 5%/.test(element("why").innerHTML) && /The drive reads slowly\. Run <code>origami refresh<\/code>/.test(element("why").innerHTML),
    "unfolded, it says where the reply reads the model from and what sets the speed");
  run("bird.open = false; showWhy(live.s)");
}
// Memory in plain words (Settings): each state in Tests/Fixtures/status/memory-states.json (built from a 3.1.5 server's
// own fields and the shapes the code emits) shows its title, its sentences and its buttons exactly, unfolded only where
// something can be done; a `last_cut.at` of "-22m" is that long before now.
// "Find the best amount" is always there, so it is left out.
const memoryLine = (status) => {
  run("showHealth(" + JSON.stringify(status) + ")");
  const plain = (x) => x.replace(/<[^>]+>/g, "").replace(/&#39;/g, "'").replace(/&amp;/g, "&"), h = element("health").innerHTML, m = /^<p>([\s\S]*?)<\/p><details([^>]*)>[\s\S]*?<\/summary><p>([\s\S]*?)<\/p><\/details>/.exec(h) || [];
  return { mark: /open/.test(m[2] || "") ? "warn" : "ok", title: plain(m[1] || ""), text: plain(m[3] || ""), buttons: [...h.matchAll(/>([^<>]+)<\/button>/g)].map((x) => x[1].replace("…", "")).filter((x) => x !== "Find the best amount") };
};
{
  const states = JSON.parse(readFileSync(new URL("Fixtures/status/memory-states.json", import.meta.url), "utf8")), kept = run("JSON.stringify(dashboard)");
  for (const st of states) {
    const status = { ...JSON.parse(JSON.stringify(nowStatus)), memory: JSON.parse(JSON.stringify(st.status.memory)), memory_learned: st.status.memory_learned }, cut = status.memory.last_cut;
    if (cut && /^-\d+m$/.test(cut.at)) cut.at = new Date(Date.now() - parseInt(cut.at.slice(1), 10) * 60e3 - 20e3).toISOString();
    run("dashboard = { ...(dashboard || {}), saved_settings: " + JSON.stringify(st.saved_settings) + " }; job = " + JSON.stringify(st.job));
    const got = memoryLine(status), want = { ...st.words, buttons: st.words.buttons.filter((b) => !["Change the limit…", "Find the best amount"].includes(b)) }, same = JSON.stringify(got) === JSON.stringify(want);
    check(same, "memory, " + st.state + (same ? "" : ": " + JSON.stringify(got)));
  }
  run("dashboard = " + kept + "; job = null");
}
// The measured limit is saved as its advice names it, after a confirm, then the model reloads.
confirmed = []; confirmAnswer = false; await run('useLimit("25.5GB", $("health-note"))'); await settle();
const limitPosts = () => sent.filter((r) => r.path === "v1/memory/wired" && /25\.5GB/.test(r.body || "")).length;
check(confirmed.length === 1 && limitPosts() === 0, "using the measured limit asks first");
confirmAnswer = true; routes["v1/memory/wired"] = { revision: "r9" }; routes["v1/reload"] = {}; await run('useLimit("25.5GB", $("health-note"))'); await settle();
check(limitPosts() === 1 && sent.filter((r) => r.path === "v1/memory/wired").pop().headers["If-Match"] !== undefined, "then saves it against the revision this page read");
run('reloading = false; applying = null; conflict = false');
// "Use 25.5 GB" (a limit of 25.5GB): asked first; declined, nothing is sent; accepted, the limit is saved, then the model reloads; a save
// refused reloads nothing.
const pressUse = () => element("health").listeners.click({ target: { closest: () => ({ dataset: { hact: "use-limit", value: "25.5GB" }, disabled: false, setAttribute: noop, removeAttribute: noop, toggleAttribute: noop }) } });
const usePosts = () => sent.filter((r) => r.method === "POST" && ["v1/memory/wired", "v1/reload"].includes(r.path)).map((r) => r.path + " " + (r.body || ""));
let useBefore = usePosts().length; confirmed = []; confirmAnswer = false;
await pressUse(); await settle();
// The server's value goes out as it came ("25.5GB": decimal, as `origami config set memory_limit` reads it); the page
// shows the same number, as `origami status` and `origami config` print it.
check(confirmed.length === 1 && /limit to 25\.5 GB and/.test(confirmed[0]) && usePosts().length === useBefore, "Use … GB declined sends nothing");
routes["v1/memory/wired"] = [{ error: { message: "Wired memory cannot be raised now" } }, 400]; confirmAnswer = true;
await pressUse(); await settle();
check(usePosts().slice(useBefore).join("|") === 'v1/memory/wired {"memory_limit":"25.5GB"}' && /cannot be raised/.test(element("health-note").textContent),
  "Use … GB whose save is refused reloads nothing and says why");
useBefore = usePosts().length;
routes["v1/memory/wired"] = { revision: "r2" }; routes["v1/reload"] = [{ reloading: true }, 202];
await pressUse(); await settle(); confirmAnswer = false;
check(usePosts().slice(useBefore).join("|") === 'v1/memory/wired {"memory_limit":"25.5GB"}|v1/reload {}' && /Loading with a limit of 25\.5 GB…/.test(element("health-note").textContent),
  "Use … GB saves the limit, then reloads the model");
run('reloading = false; applying = null; conflict = false');

// Models: every model a row; a low-bit variant marked; a .gguf of experts added as a variant of an exact model.
run('models = ' + JSON.stringify([{ id: "q4", origami: { model: "q4", setting: "q4", running: true, family: "qwen3.8-flash-next", bytes: 1e11, availability: "available", drive: "SSD" } },
  { id: "q2", origami: { model: "q2", setting: "q2", variant_of: "q4", family: "qwen3.8-flash-next", bytes: 3e10, availability: "available", drive: "SSD" } }])
  + '; modelInitial = "q4"; noModel = false; liveState = "ready"; live.chip = STATE.ready; found = { models: [{ name: "glm", path: "/m/glm.gguf", bytes: 4e11, drive: "SSD", state: "available", verdict: "runs" }] }; modelList()');
let modelRows = openLibrary(null).rows;
check(/\(q4\)<small>Loaded<\/small>/.test(modelRows) && /\(q2\)<small>Ready to load, replies differ from exact<\/small>/.test(modelRows) && /1 model not added<small>Found on SSD/.test(modelRows), "Models lists each model, the loaded one first, and marks a low-bit variant");
check(/Its experts are smaller ones on Qwen3\.8 Flash Next \(q4\): its replies differ from the exact model's\./.test(openLibrary("m:q2").rows) && /data-mload="q2"/.test(openLibrary("m:q2").rows) && !/data-mload/.test(openLibrary("m:q4").rows)
  && /data-madd="\/m\/glm\.gguf"/.test(openLibrary("add").rows), "a row opens to what it is, with Load, and a model found with Add");
openLibrary(null);
element("add-base").value = "q4"; const checksBefore = sent.filter((r) => r.path.startsWith("v1/models/check")).length;
await run('checkSource("/m/experts.gguf")'); await settle();
check(!element("add-base-row").hidden && !element("add-go").hidden && /replies differ from exact; q4 itself stays exact/.test(element("add-info").textContent)
  && sent.filter((r) => r.path.startsWith("v1/models/check")).length === checksBefore, "a .gguf with a base chosen says what the variant is, and that its replies differ");
routes["v1/jobs"] = { job: null }; fire("add-go"); await settle();
const variantJob = JSON.parse(sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").pop().body);
check(variantJob.kind === "add" && variantJob.source === "/m/experts.gguf" && variantJob.base === "q4" && !("to" in variantJob), "and is added as that model's low-bit variant");
// An experts-only file the pairing check cannot fully verify: the page asks with the check's words, and only a yes adds it.
const addPosts = () => sent.filter((r) => r.path === "v1/jobs" && r.method === "POST").map((r) => JSON.parse(r.body));
routes["v1/jobs"] = (path, options) => options.method === "POST" && !JSON.parse(options.body).acknowledged
  ? answer({ confirm: "experts.gguf has no tokenizer: only its banks' shapes say it is q4 quantized another way." })
  : answer({ job: { kind: "add", title: "Adding experts", state: "running", stage: "Starting", lines: [], seconds: 0, started: 9000 } }, 202);
confirmed = []; confirmAnswer = false; let postsBefore2 = addPosts().length; fire("add-go"); await settle();
check(confirmed.length === 1 && /only its banks' shapes say/.test(confirmed[0]) && addPosts().length === postsBefore2 + 1 && element("add-info").textContent === "Not added.",
  "an unverifiable experts file asks first; declined, nothing is added");
confirmed = []; confirmAnswer = true; postsBefore2 = addPosts().length; fire("add-go"); await settle();
check(confirmed.length === 1 && addPosts().length === postsBefore2 + 2 && addPosts().pop().acknowledged === true && addPosts().pop().base === "q4",
  "a yes sends the add again, acknowledged");
routes["v1/jobs"] = [{ error: { message: "These experts do not belong with this GLM-5.3-Flash GGUF: layer 1 router differs" } }, 409];
confirmed = []; fire("add-go"); await settle();
check(confirmed.length === 0 && /router differs/.test(element("add-info").textContent), "a refused pairing shows its reason and asks nothing");
confirmAnswer = false; routes["v1/jobs"] = { job: null }; run("jobPost = null; jobLive = null"); await settle();
element("add-base").value = ""; await run('checkSource("owner/name")'); await settle();
check(element("add-base-row").hidden, "a download offers no base");
// A conversion that quantizes weights a second time: the check's line is shown, and only a yes adds it, with --lossy.
const plainCheck = routes["v1/models/check"];
routes["v1/models/check"] = { verdict: "converts", family: "Qwen", bytes: 5e10, needs_bytes: 0, fits: true, lossy: "Lossy: it re-quantizes 9 tensors. Measured cost: not measured." };
await run('checkSource("/m/q.gguf")'); await settle();
check(/converts once\. Lossy: it re-quantizes 9 tensors/.test(element("add-info").textContent), "a lossy conversion is named before the add");
confirmed = []; confirmAnswer = false; let lossyPosts = addPosts().length; fire("add-go"); await settle();
check(confirmed.length === 1 && /re-quantizes 9 tensors/.test(confirmed[0]) && addPosts().length === lossyPosts && element("add-info").textContent === "Not added.",
  "declined, nothing is posted");
confirmed = []; confirmAnswer = true; fire("add-go"); await settle();
check(addPosts().length === lossyPosts + 1 && addPosts().pop().lossy === true, "a yes posts the add with lossy");
confirmAnswer = false; routes["v1/models/check"] = plainCheck; routes["v1/jobs"] = { job: null }; run("jobPost = null; jobLive = null"); await settle();
// The source edited while its check is pending: that check's answer brings no Add back, so A is never posted under B.
let releaseCheck; const keptCheck = routes["v1/models/check"];
routes["v1/models/check"] = () => new Promise((done) => { releaseCheck = () => done(answer({ verdict: "runs", family: "Qwen", bytes: 1e11, needs_bytes: 0, fits: true })); });
element("add-source").value = "/m/a"; const pendingCheck = run('checkSource("/m/a")'); await settle();
element("add-source").value = "/m/b"; element("add-source").listeners.input({ target: element("add-source") });
releaseCheck(); await pendingCheck; await settle();
check(element("add-go").hidden && run("addSource") === "", "a check answered after its source was edited brings no Add for the old source");
routes["v1/models/check"] = keptCheck;

// The save bar shows only while there is something to save, reload or review.
run('smSaved = null; initial = current(); modelChoice = modelInitial; conflict = false; reloading = false; dashboard = { ...(dashboard || {}), reload_required: false }; gate()');
check(element("savebar").hidden && element("setup-dot").hidden, "with nothing to save the save bar is out of the way");
run('modelChoice = "q2"; gate()');
check(element("savebar").hidden && !element("use-model").hidden, "a model chosen and nothing else has one button, Load model");
run('modelChoice = modelInitial; globalThis.keptContext = $("context").value; $("context").value = keptContext === "0" ? "1" : "0"; dialMoved("context")');
check(!element("savebar").hidden && !element("setup-dot").hidden && /1 change not saved yet/.test(element("save-state").textContent), "an unsaved dial brings it back and marks Settings");
run('$("context").value = keptContext; gate()');

// The model's drive went away: the notice says so; its button reloads (for a different file found at the path).
run('notice({ status: "degraded", degraded: "The model\'s drive is not answering: reconnect it; reading resumes by itself, with no reload" })');
check(run("noticeKind") === "degraded" && !element("notice").hidden && element("notice-title").textContent === "The model's drive is not answering"
  && element("notice-retry").textContent === "Load again" && !element("notice-retry").hidden && run("live(live.s), stageWords().h") === "The model's drive is not answering", "a drive that is gone is the headline, with Load again");
// A first run: what Origami found or your own file, as the one next action.
run('models = []; found = { models: [{ name: "qwen", path: "/m/qwen", bytes: 1e11, drive: "SSD", verdict: "runs" }] }; notice({ status: "failed", failure: "No model found", download: "o/Qwen" })');
check(run("noticeKind") === "missing" && element("notice").hidden && !element("first").hidden && run("stage(), true") && element("picker").hidden
  && /data-madd="\/m\/qwen"[^>]*>Add qwen, 100 GB/.test(element("first").innerHTML) && /Choose a file or folder…/.test(element("first").innerHTML),
  "a first run offers what Origami found and your own file");
// The setup steps, as `origami setup` asks them (`GET v1/setup`): each step's choices with the default chosen, the
// custom build, starting at login left to Terminal; Set up sends the choices as one setup job.
check(/data-first="wizard"[^>]*>Set up this Mac…/.test(element("first").innerHTML), "a first run offers the setup steps");
{
  routes["v1/setup"] = { steps: [{ id: "mac", title: "This Mac", lines: ["Apple M-test, 32 GB of memory."], choices: [{ id: "ok", label: "Continue" }], default: "ok" },
    { id: "qwen", title: "Qwen3.8-Flash-Next", lines: [], choices: [{ id: "qwen-mlx-4bit", label: "MLX 4-bit (carloslfu)", detail: "104.0 GB download; solved 12 of 14 checkable tasks", recommended: true },
      { id: "custom", label: "Another build" }, { id: "skip", label: "Not now" }], default: "qwen-mlx-4bit", custom: true },
    { id: "glm", title: "GLM-5.3-Flash", lines: [], choices: [{ id: "skip", label: "Not now" }], default: "skip", now: "glm (custom, not vetted)", custom: true },
    { id: "service", title: "Start Origami at login", lines: [], choices: [{ id: "yes", label: "Yes" }], default: "yes", terminal_only: true }] };
  const jobs = routes["v1/jobs"];
  routes["v1/jobs"] = (path, options) => answer(options.method === "POST" ? { job: { kind: "setup", title: "Setting up this Mac", state: "running", stage: "Starting", lines: [], seconds: 0, started: 2000 } } : {}, options.method === "POST" ? 202 : 200);
  await run("openWizard()"); await settle();
  const w = element("wizard").innerHTML;
  check(!element("wizard").hidden && /value="qwen-mlx-4bit" checked/.test(w) && /recommended/.test(w) && /solved 12 of 14/.test(w) && /data-custom="qwen"/.test(w),
    "the setup steps show each choice, the default chosen and the custom build");
  check(/Now: glm \(custom, not vetted\)/.test(w), "a custom build shows as not vetted");
  check(/In Terminal, <code>origami setup<\/code> asks this/.test(w) && !/name="w-service"/.test(w), "starting at login is left to Terminal");
  sent.length = 0;
  await run('startJob({ kind: "setup", answers: wizardAnswers() }, $("wizard-go-test"), $("wizard-note"))'); await settle();
  const job = sent.find((r) => r.path === "v1/jobs" && r.method === "POST"), body = job ? JSON.parse(job.body) : {};
  check(body.kind === "setup" && JSON.stringify(body.answers) === '{"qwen":"qwen-mlx-4bit","glm":"skip"}', "Set up sends each step's choice as one setup job");
  routes["v1/jobs"] = jobs; element("wizard").hidden = true;
}

// What a live server showed. Before any model is added the list holds the built-in default as "missing" with no setting:
// the first run still offers Add, not a Load that cannot work.
routes["v1/models"] = { data: [{ id: "qwen3.8-flash-next", origami: { model: "qwen3.8-flash-next", setting: "", availability: "missing", default: true } }] };
await run("loadModels()"); await settle();
check(run("models.length") === 0, "the not-found default is not listed as an added model");
run('found = { models: [] }; reloading = false; notice({ status: "failed", failure: "No model found", download: "o/Qwen" })');
run('live({ status: "failed", failure: "No model found" })');
check(element("chip-text").textContent === "No model" && element("chip").dataset.state !== "warn", "a first run is no warning");
check(/No model yet\. Set up this Mac, or choose your own\./.test(element("first").innerHTML) && !/data-mload/.test(element("first").innerHTML), "a first run with nothing found offers the setup and your own file");
// A model added but not loaded: Load, and no empty Model menu beside it.
run('models = [{ id: "q4", origami: { model: "q4", setting: "q4" } }]; notice({ status: "failed", failure: "No model found" }); gate()');
check(/data-mload="q4"[^>]*>Load q4/.test(element("first").innerHTML) && element("use-model").hidden, "a model added but not loaded has one Load button");
// The model an add job added is chosen once a list holds it, also when the first read was dropped for its old revision.
routes["v1/models"] = { data: [{ id: "q4", origami: { model: "q4", setting: "q4", default: true } }, { id: "new", origami: { model: "new", setting: "new" } }] };
run('noticeKind = null; addedNow = "new"'); await run("loadModels()"); await settle();
check(run("modelChoice") === "new" && run("addedNow") === null && /Added new\./.test(element("model-note").textContent), "an added model is chosen when the list that holds it arrives");
run('modelChoice = modelInitial; modelByJob = false; $("model-note").textContent = ""');
// Measure waits for its whole reply: the 15 s of every other call would cancel it.
sent.length = 0; routes["v1/chat/completions"] = { choices: [] };
element("measure").listeners.click(); await settle();
const measureCall = sent.find((r) => r.path === "v1/chat/completions");
check(!!measureCall && measureCall.signal.milliseconds === 300000, "Measure gives its reply five minutes, not 15 s");
// The memory search runs the model at limits under test: no "reload required" bar, the limit named as under test, sizes
// in the decimal GB the setting takes.
const searching = JSON.parse(JSON.stringify(nowStatus));
searching.memory.budget_mode = "explicit";
run('dashboard = { ...(dashboard || {}), reload_required: true }; initial = current(); modelChoice = modelInitial');
run('showJob(' + JSON.stringify({ kind: "tune", title: "Finding the fastest memory limit", state: "running", stage: "Loading at 21.0GB", lines: [], seconds: 5, started: 77 }) + ')');
run("gate()");
check(element("savebar").hidden && /A memory search is running/.test(memoryLine(searching).text)
  && /Loading at 21\.0 GB/.test(element("job-stage").textContent), "a memory search shows its limit as under test, in the page's GB, and no reload bar");
run('showJob(null); gate()');
check(!element("savebar").hidden && !element("reload-saved").hidden && element("save").hidden && element("apply").hidden, "a saved draft shows Reload alone");
run('dashboard = { ...dashboard, reload_required: false }; gate()');
// Settings Origami has no plan for cannot be saved.
run('globalThis.keptMemory = $("memory").value; autoMemory = false; planRefused = true; $("context").value = $("context").value === "0" ? "1" : "0"; gate(); showEffects()');
check(element("apply").disabled && element("save").disabled && element("overall").textContent === "", "settings that cannot run are not saved, and promise no speed");
run('planRefused = false; $("context").value = $("context").value === "0" ? "1" : "0"; gate()');

// A model that is no longer where it was added from: the notice names it and leads to Models, where Locate… is.
run('models = [{ id: "q4", origami: { model: "q4", setting: "q4", availability: "missing" } }]; modelInitial = modelChoice = "q4"; notice({ status: "failed", failure: "q4 did not start: No config.json in /x; is this a model folder?" })');
check(element("notice-title").textContent === "q4 is not where it was" && /Locate…/.test(element("notice-text").textContent) && element("notice-setup").textContent === "Open Models" && !element("notice-setup").hidden,
  "a model that moved away says so and leads to Models");
run('models = [{ id: "q4", origami: { model: "q4", setting: "q4", availability: "available" } }]; notice({ status: "failed", failure: "q4 did not start: No config.json in /x; is this a model folder?" })');
check(element("notice-title").textContent === "q4 is found again" && /new location is recorded\. Try again/.test(element("notice-text").textContent) && !/config\.json/.test(element("notice-text").textContent), "after Locate… the notice drops the old place's failure and says Try again loads it");
run('notice({ status: "failed", failure: "q4 did not start: out of memory" })');
check(element("notice-title").textContent === "The model did not start", "a new failure after that is shown as it is");

// The page writes only what the user edited. As it happened: a page showed a model with a 24 GB limit (S1); the limit was
// removed elsewhere (S2: automatic); nothing the user then pressed may bring the 24 GB back, and what is saved is S2 plus
// the one edited key.
{
  const G = 1e9, memoryWorld = { revision: "s1", pid: 1, saved: 24 * G, running: 24 * G, status: "ready" };
  const shown = (bytes) => ({ value: bytes ? (bytes / G).toFixed(1) + " GB" : "(fitted to this Mac)", source: bytes ? "file" : "default" });
  const saved = (bytes) => ({ context: { value: "128k" }, quality: { value: "exact" }, reasoning_effort: { value: "none" }, memory_limit: shown(bytes), expert_bits: { value: "4" } });
  const differs = () => memoryWorld.status === "ready" && memoryWorld.saved !== memoryWorld.running;
  routes["v1/dashboard"] = () => answer({ status: memoryWorld.status, version: "3.1", model: memoryWorld.status === "ready" ? { name: "qwen", fingerprint: "q", quantization: "affine" } : "qwen", requests: { recent: [] },
    settings: saved(memoryWorld.running), mac: { gpu: "Apple M2 Pro", memory_bytes: 34359738368 },
    dashboard: { revision: memoryWorld.revision, generation: "f:" + memoryWorld.pid, configured_model: "glm-5.3-flash", active_model: "glm-5.3-flash", host: "h", can_tune: true, can_measure: true, job: null,
      reload_required: differs(), saved_settings: saved(memoryWorld.saved),
      pending_changes: differs() ? [{ key: "memory_limit", label: "Memory", saved: "automatic", running: "24.0 GB" }] : [], pending_revert: differs() ? { memory_limit: "24.0 GB" } : {},
      wired_memory: { physical_memory_bytes: 34359738368, os_headroom_bytes: 4.3 * G, safe_max_budget_bytes: 30 * G, effective_limit_bytes: 30 * G, system_default: true, metal_recommended_bytes: 24 * G,
        configured_budget_bytes: memoryWorld.saved, active_budget_bytes: memoryWorld.running || 25.5 * G, supported: true, requires_raise: false } } });
  routes["v1/plan"] = () => answer({ settings: { context: 131072, quality: "exact", expert_bits: 4, memory_limit: memoryWorld.running || "auto" }, quality: { allowed: true, levels: [{ name: "exact" }, { name: "dynamic" }, { name: "fast" }] },
    context: { limit: 262144, in_memory_up_to: 262144 }, experts: { pack_ready: true, bits: 4 }, memory: { cap_bytes: memoryWorld.running || 25.5 * G, most_bytes: 30 * G, ram_bytes: 34359738368, split: [] }, drives: [], notes: [] });
  routes["v1/jobs"] = { job: null };
  const writes = [];
  for (const path of ["v1/config", "v1/memory/wired", "v1/reload", "v1/start", "v1/stop"]) routes[path] = (_path, options) => { writes.push([path, options.body]); return answer({ saved: true, revision: memoryWorld.revision, reloading: true }, path === "v1/reload" ? 202 : 200); };
  const poll = async () => { for (let i = 0; i < 3; i++) { await run("refresh()"); await settle(); } };
  run('dashboard = null; initial = null; conflict = false; applying = null; reloading = false; job = null; jobPost = null; offline = false; generation = null; revision = null; setupFor = null; smSaved = null; measuring = false; front = true; unanswered = 0; status = null; setNoModel(false)');
  await poll();
  check(run('!autoMemory && memoryStops[+$("memory").value]') === 24 && !run("dirty()"), "a model with a 24 GB limit shows it");
  memoryWorld.revision = "s2"; memoryWorld.saved = null; await poll();
  check(run("autoMemory") && !run("dirty()"), "a limit removed elsewhere shows as Automatic");
  // Saved versus running: one line that says what differs, with both ways out.
  check(!element("savebar").hidden && element("pending-text").textContent === "Reload needed: saved settings differ from the running model. Memory: saved automatic, running 24.0 GB."
    && !element("reload-saved").hidden && !element("reload-saved").disabled && !element("pending-discard").hidden, "saved versus running is said in one line, with Reload to apply and Discard the saved change");
  // No silently disabled action: tuning says why it waits and offers the reload.
  check(element("st-go").disabled && element("st-why").textContent === "Reload to apply saved settings first." && !element("st-reload").hidden && !element("st-reload").disabled
    && element("st-go").title === "Reload to apply saved settings first", "tuning blocked by a pending reload says so next to it, with the Reload button");
  // Automatic is a state, not a toggle: pressing it while automatic cannot save the slider's resting place as a limit.
  fire("auto");
  check(run("autoMemory") && run("JSON.stringify(changes())") === "{}", "pressing Automatic while automatic changes nothing");
  // A dial left differing by anything but the user's own move is not an edit.
  run("autoMemory = false; gate()");
  check(run("JSON.stringify(changes())") === "{}" && !run("dirty()"), "a memory value the user did not move is never part of a save");
  run("autoMemory = true");
  await fire("pending-discard"); await settle();
  check(JSON.stringify(writes) === JSON.stringify([["v1/memory/wired", '{"memory_limit":"24.0 GB"}']]), "Discard the saved change saves the running value again");
  writes.length = 0;
  await fire("reload-saved"); await settle();
  check(JSON.stringify(writes) === '[["v1/reload","{}"]]', "Reload to apply sends no settings");
  memoryWorld.running = null; memoryWorld.pid = 2; await poll(); run("reloading = false; gate()"); await poll();
  check(element("savebar").hidden && !element("st-go").disabled && element("st-why").textContent === "", "after the reload nothing differs and tuning is free");
  writes.length = 0;
  run('$("reasoning").value = "1"; dialMoved("reasoning")');
  await fire("save"); await settle();
  check(JSON.stringify(writes) === '[["v1/config","{\\"reasoning_effort\\":\\"low\\"}"]]', "saving an unrelated setting sends that key alone: the old limit does not come back");
  await poll(); writes.length = 0;
  await run("power('power')"); await settle(); await run("retryNotice()"); await settle();
  check(writes.every(([path, body]) => ["v1/stop", "v1/start", "v1/reload"].includes(path) && body === "{}") && writes.length === 2, "Stop, Start and Try again send no settings");
  writes.length = 0; run('reloading = false; applying = null; liveState = "ready"; $("reasoning").value = "2"; dialMoved("reasoning")');
  confirmAnswer = true; await run('loadChosen("qwen3.8-flash-next-4bit")'); await settle();
  check(writes.length > 0 && writes[0][1] === '{"model":"qwen3.8-flash-next-4bit"}', "Load sends the model alone");
}

// A stale page cannot overwrite newer settings: a save carries the revision its draft was based on, and a refusal that
// names what changed elsewhere asks Keep mine or Take theirs.
{
  const world = { revision: "r1" }, saves = [];
  routes["v1/dashboard"] = () => answer({ status: "ready", version: "3.1", model: { name: "qwen", fingerprint: "q", quantization: "affine" }, requests: { recent: [] },
    settings: { context: { value: "128k" }, quality: { value: "exact" }, reasoning_effort: { value: "none" } }, mac: { gpu: "Apple M2 Pro", memory_bytes: 34359738368 },
    dashboard: { revision: world.revision, generation: "f:9", configured_model: "glm-5.3-flash", active_model: "glm-5.3-flash", host: "h", can_tune: !world.block, can_measure: true, job: null,
      reload_required: false, pending_changes: [], pending_revert: {}, tune_block: world.block ?? "", saved_settings: { context: { value: "128k" }, quality: { value: "exact" }, reasoning_effort: { value: "none" } } } });
  routes["v1/config"] = (_path, options) => {
    saves.push(options.headers["If-Match"]);
    return options.headers["If-Match"] === world.revision ? answer({ saved: true, revision: world.revision })
      : answer({ error: { message: "Changed elsewhere", code: "settings_conflict" }, changes: [{ key: "reasoning_effort", base: "none", current: "high" }] }, 409);
  };
  const poll = async () => { for (let i = 0; i < 3; i++) { await run("refresh()"); await settle(); } };
  run('dashboard = null; initial = null; conflict = false; review = null; applying = null; reloading = false; job = null; jobPost = null; offline = false; generation = null; revision = null; setupFor = null; smSaved = null; measuring = false; front = true; unanswered = 0; status = null; modelChoice = modelInitial = null; setNoModel(false)');
  await poll();
  run('$("reasoning").value = "1"; dialMoved("reasoning")');
  world.revision = "r2"; await poll();
  check(run("dirty()") && /based on older settings/.test(element("save-state").textContent) && !element("save").disabled, "a draft based on older settings is marked so and can still be saved");
  await fire("save"); await settle();
  check(saves[0] === "r1", "the save carries the revision the draft was based on, not the latest one polled");
  check(!element("review").hidden && /reasoning effort none → high/.test(element("review-text").textContent) && !element("review-keep").disabled && !element("review-take").disabled,
    "the refusal shows what changed elsewhere, with Keep mine and Take theirs");
  await fire("review-keep"); await settle();
  check(saves[1] === "r2" && element("review").hidden && !run("conflict"), "Keep mine saves the draft over the current settings");
  // The server's reason for tuning is shown as it is.
  world.block = "The model is not ready"; run("reloading = false; applying = null"); await poll();
  check(element("st-go").disabled && element("st-why").textContent === "The model is not ready.", "tuning shows the server's reason, the one its job start refuses with");
}

// No silently disabled action: in each state below, every control the page holds back says why (its tooltip, and the
// note next to it where it has one).
{
  const silent = () => [...elements.values()].filter((e) => e.disabled && e.attrs["aria-busy"] !== "true" && !e.title
    && (e.listeners.click || "aria-busy" in e.attrs || "data-held" in e.attrs)).map((e) => e.id);
  const states = {
    "ready": 'offline = false; job = null; jobPost = null; applying = null; reloading = false; conflict = false; review = null; liveState = "ready"',
    "a job is running": 'job = { state: "running", kind: "move", title: "Moving a model" }',
    "loading": 'job = null; liveState = "loading"',
    "stopped": 'liveState = "stopped"',
    "failed": 'liveState = "failed"',
    "a reload is needed": 'liveState = "ready"; dashboard.reload_required = true; dashboard.tune_block = "Reload to apply saved settings first"',
    "settings changed elsewhere": 'conflict = true; review = { changes: [{ key: "context", base: "32k", current: "64k" }], reload: true }',
    "disconnected": 'conflict = false; review = null; offline = true',
  };
  for (const [name, setup] of Object.entries(states)) {
    run(setup + "; gate()");
    const quiet = silent();
    check(quiet.length === 0, "no silently disabled control when " + name + (quiet.length ? ": " + quiet.join(", ") : ""));
  }
  run('offline = false; liveState = "ready"; dashboard.reload_required = false; dashboard.tune_block = ""; gate()');
}

// One name per state: the header says each state in the words the views use.
{
  const said = (setup) => { run(setup + '; live(live.s)'); return element("chip-text").textContent; };
  check(said('job = null; reloading = false; dashboard.reload_required = true; live.s = { status: "ready", requests: { recent: [] } }') === "Reload needed"
    && said('job = { state: "running", kind: "move", title: "Moving a model" }') === "Job running"
    && said('job = null; dashboard.reload_required = false; reloading = true; reloadBy = "apply"; live.s = { status: "ready", requests: { recent: [] } }') === "Loading"
    && said('reloading = false; live.s = { status: "stopping" }') === "Unloading" && said('live.s = { status: "stopped" }') === "Resting"
    && said('live.s = { status: "failed", failure: "out of memory" }') === "Did not start" && said('live.s = { status: "ready", requests: { recent: [] } }') === "Ready"
    && said('live.s = { status: "degraded", degraded: "gone" }') === "Drive gone",
    "the header names each state as the views do: Ready, Loading, Unloading, Resting, Did not start, Reload needed, Job running, Drive gone");
}

// Why a reply was slow: each verdict rule on its synthetic request (the fixture `SlowReason` in the engine is checked
// against too), and its words under a reply far slower than usual, never under an ordinary one.
{
  const cases = JSON.parse(readFileSync(new URL("Fixtures/status/slow-reasons.json", import.meta.url), "utf8"));
  for (const c of cases) {
    const got = run("slowReason(" + JSON.stringify(c.request) + ", " + JSON.stringify(c.status) + ")");
    check(got === c.verdict, "slow reason, " + c.rule + (got === c.verdict ? "" : ": " + got));
  }
  const time = new Date().toISOString(), slow = { ...cases[0].request, time: new Date(new Date(time) - 1000 * cases[0].request.seconds).toISOString() }, row = (tps) => ({ time, model: "m", level: "exact", prompt: 8100, cached: 2000, written: slow.completion_tokens, tps, read_s: 31, write_s: 10, seconds: 41, finish: "stop" });
  const one = (tps) => { run("status = " + JSON.stringify({ status: "ready", requests: { recent: [slow] } }) + "; day = " + JSON.stringify({ today: true, replies: [row(tps)], usual: [{ model: "m", level: "exact", tps: 10 }] }) + "; dayPick = 0; showOne()"); return element("one").innerHTML; };
  check(/far slower than usual/.test(one(4)) && /6,100 tokens of the prompt had to be read again because there was too little free disk space/.test(one(4)), "a reply far slower than usual says why: " + one(4).slice(0, 300));
  check(!/had to be read again/.test(one(9)) && /usual for m/.test(one(9)), "an ordinary one gives no reason");
}

// The model's own thinking level: an app may choose, or this one always counts; saved as `reasoning_override`.
{
  const at = (own) => run("setReasoning(" + JSON.stringify({ settings: { reasoning_effort: { value: "high" }, ...(own ? { reasoning_override: { value: own } } : {}) } }) + "); drawThinking(); current().override"), kept = run("JSON.stringify(initial)");
  check(at("false") === false && !element("d-override").hidden && element("h-override").textContent === "The app's level wins. High is for apps that do not choose.", "thinking says the app's level wins: " + element("h-override").textContent);
  run("rebase()"); element("override").value = "1"; run('touched.add("override"); drawThinking()');
  check(element("h-override").textContent === "Every reply uses High, whatever the app sends." && JSON.stringify(run("changes()")) === '{"reasoning_override":"true"}', "Always use mine is saved as reasoning_override: " + JSON.stringify(run("changes()")));
  check(at("true") === true && at() === false && element("d-override").hidden, "a server without it shows no such choice");
  run("touched.clear(); initial = " + kept);
}

// A drive that is due for a refresh says so where the model is read from, with the command; what was read so far is folded
// with the files. A reply macOS interrupted and Origami ran again says so.
{
  const kept = run("JSON.stringify([models, storageMap, status])"), line = (row) => run("sourceLine(" + JSON.stringify({ role: "model", drive: "Fast", state: "reading", ...row }) + ")");
  const due = { due: true, high: false, text: "5.1 TB read since 2026-11-15. A slowdown is likely soon: stop the server and run `origami refresh`." };
  check(/likely soon: stop the server and run <code>origami refresh<\/code>/.test(line({ since_rewrite: due })), "a drive due for a refresh says so with its command");
  check(/<small>It reads slowly\.<\/small>/.test(line({ since_rewrite: due, detail: "It reads slowly." })), "one that is slow already says that, once");
  check(!/<small>/.test(line({ since_rewrite: { ...due, due: false } })), "a healthy one says nothing");
  run('models = [{ id: "glm-5.3-flash", origami: { model: "glm-5.3-flash", setting: "glm-5.3-flash", running: true } }]; noModel = false; liveState = "ready"; status = ' + JSON.stringify({ status: "ready", settings: {}, experts_from: { sources: [{ role: "model", drive: "Fast", since_rewrite: { text: "4.2 TB read since 2026-11-15" } }] } })
    + '; storageMap = ' + JSON.stringify({ drives: [{ name: "Fast", path: "/Volumes/Fast", total_bytes: 1e12, free_bytes: 3e11, items: [{ path: "/f/glm", name: "glm", role: "model", model: "glm-5.3-flash", bytes: 1e11, actions: [] }] }] }));
  const row = openLibrary("m:glm-5.3-flash").rows;
  check(row.indexOf("4.2 TB read") > row.indexOf("Where the files are") && row.indexOf("Where the files are") > 0, "what was read since they were written stands with the files");
  const time = new Date().toISOString();
  run("status = " + JSON.stringify({ status: "ready", requests: { recent: [{ time: new Date(Date.now() - 12e3).toISOString(), seconds: 12, completion_tokens: 80, gpu_retries: 1 }] } }) + "; day = " + JSON.stringify({ today: true, usual: [], replies: [{ time, model: "m", level: "exact", prompt: 900, cached: 0, written: 80, tps: 9, read_s: 3, write_s: 9, finish: "stop" }] }) + "; dayPick = 0; showOne()");
  check(/It was started again after macOS needed the GPU\./.test(element("one").innerHTML), "a reply run again after an interruption says so");
  run("openRow = null; [models, storageMap, status] = " + kept);
}

// Warnings only for what is extraordinary: the status's `slowed_by` (each fixture case's list), one line per condition
// with its fix, also while a prompt is read; nothing at all when the list is empty, and `speed_notes` never warn.
{
  const cases = JSON.parse(readFileSync(new URL("Fixtures/status/slowed-by.json", import.meta.url), "utf8"));
  const reading = { status: "ready", queue: { busy: true, queued: 0 }, requests: { recent: [], current: { phase: "prefill", prompt_tokens: 50392, completed_prompt_tokens: 12000, reused_tokens: 0, elapsed_s: 9 } } };
  const lines = () => element("slowed-list").hidden ? 0 : element("slowed-list").innerHTML.split("<li>").length - 1;
  check(cases.every((c) => { run("live(" + JSON.stringify({ ...reading, slowed_by: c.slowed_by }) + ")"); return lines() === c.slowed_by.length && (element("chip").dataset.state === "warn") === c.slowed_by.length > 0; }),
    "every fixture case shows one line per condition, and nothing when its list is empty");
  const fault = [{ id: "far_slower", text: "The last 2 replies ran at 1.1 and 0.9 tokens a second, against the usual 4.5", fix: "Run `origami refresh`", since: null }];
  run("noticeKind = null; noticeMain = false; live(" + JSON.stringify({ ...reading, slowed_by: fault, usual: { tps: 4.5, replies: 30 } }) + ")");
  check(element("chip-text").textContent === "Much slower than usual" && element("stage-h").textContent === "Much slower than usual" && /against the usual 4\.5\.<\/b> Run <code>origami refresh<\/code>/.test(element("slowed-list").innerHTML), "far slower than usual is said once, in words, with its fix");
  run("live(" + JSON.stringify({ ...reading, slowed_by: [], speed_notes: fault }) + ")");
  check(lines() === 0 && element("chip").dataset.state !== "warn" && element("stage-h").textContent === "Reading your prompt", "a calm note is no warning");
  run('live({ status: "stopped", slowed_by: [] })');
  check(element("slowed-list").hidden, "no model loaded: no notice");
  // Tune for this Mac says the last replies' speed: their tokens over their writing time (two short slow ones do not halve it).
  const reply = (tokens, tps) => ({ decode_tps: tps, completion_tokens: tokens, mode: "exact" });
  run("base = null; status = " + JSON.stringify({ status: "ready", settings: { quality: { value: "exact" } }, requests: { recent: [reply(120, 5), reply(150, 6), reply(1500, 11)] } }) + "; showSpeed()");
  check(element("basis").textContent === "The last 3 replies averaged 9.5 tokens a second.", "the last replies' speed weighs them by their tokens");
  // Memory says first whether the limit is what slows replies: not while warming up, yes when replies wait on drives at
  // full memory (the server's finding and its fix), else that it is enough.
  const calm = { ...JSON.parse(JSON.stringify(nowStatus)), memory: { cap_bytes: 22.6e9, budget_bytes: 22.6e9, footprint_bytes: 18.3e9, budget_mode: "explicit" }, memory_learned: {}, slowed_by: [] };
  const full = { id: "memory_full", text: "The last replies spent about 40% of their writing time reading the model", fix: "Nothing to change: this Mac's memory is full" };
  check(/warming up, so the limit is not what slows it now/.test(memoryLine({ ...calm, speed_notes: [{ id: "warming_up", text: "", fix: "" }] }).text)
    && /^The limit is holding Origami back: the last replies spent about 40% of their writing time[^.]*\. Nothing to change: /.test(memoryLine({ ...calm, speed_notes: [full] }).text)
    && /^The limit is enough right now: replies hardly wait for the drive\./.test(memoryLine(calm).text), "memory says whether the limit holds Origami back");
  // A page left open across an upgrade reloads once, and not over unsaved settings.
  run('versionSeen("9.9.8"); versionSeen("9.9.8")');
  const before = context.location.reloads;
  run('versionSeen("9.9.8"); versionSeen("9.9.9"); versionSeen("9.9.9")');
  check(context.location.reloads - before === 1, "the page reloads once when the server's version changes: " + (context.location.reloads - before));
}

// How a copy of a model that is not loaded shares its drive with the loaded one's, its own keep box, and what each drive
// keeps free.
{
  const budget = [{ volume: "/Volumes/Fast", free_bytes: 300e9, reserve_bytes: 10e9, given_back_bytes: 2e9, give_backs: 1, saves_skipped: 2, holders: [
    { name: "hot copy", model: "glm-5.3-flash", loaded: true, bytes: 60e9, took: [{ from: "deepseek-v4.1-flash", bytes: 5e9, at: "2026-11-17T10:00:00Z" }] },
    { name: "hot copy", model: "deepseek-v4.1-flash", loaded: false, bytes: 40e9, cap: 40e9, floor_bytes: 22e9, keep_when_idle: false,
      gave: [{ to: "glm-5.3-flash", bytes: 5e9, records: 300, at: "2026-11-17T10:00:00Z" }] },
    { name: "hot copy", model: "qwen3.8-flash-next-4bit", loaded: false, bytes: 30e9, cap: 30e9, floor_bytes: 15e9, keep_when_idle: true, gave: [] }] }];
  const kept = run("JSON.stringify([models, storageMap])"), ids = ["glm-5.3-flash", "deepseek-v4.1-flash", "qwen3.8-flash-next-4bit"];
  run("models = " + JSON.stringify(ids.map((id, i) => ({ id, origami: { model: id, setting: id, running: !i } }))) + "; storageMap = " + JSON.stringify({ drives: [{ name: "Fast", path: "/Volumes/Fast", total_bytes: 1e12, free_bytes: 300e9,
    items: ids.map((id, i) => ({ path: "/f/" + id, name: "hot", role: "hot copy", model: id, bytes: [60e9, 40e9, 30e9][i], actions: i ? ["remove"] : [] })) }] }) + '; liveState = "ready"; noModel = false; status = ' + JSON.stringify({ status: "ready", model: { name: "glm-5.3-flash" }, disk_budget: budget, settings: { hot_copy_keep: { value: "false" } } }));
  check(/It gave 5\.0 GB to the loaded model&#39;s copy|It gave 5\.0 GB to the loaded model's copy/.test(openLibrary("m:deepseek-v4.1-flash").rows) && /it may give room down to 22 GB\./.test(openLibrary("m:deepseek-v4.1-flash").rows)
    && /It keeps its size while another model is loaded\./.test(openLibrary("m:qwen3.8-flash-next-4bit").rows), "a copy at rest says what it gave and what it keeps");
  routes["v1/hot-copy/usage"] = hotRow({ state: "ready", bytes: 40e9, records: 900, cap: 40e9, loaded: false });
  await openHot("deepseek-v4.1-flash");
  check(!element("x-keep-row").hidden && !element("x-keep").checked, "with a size of its own it has a box to keep it");
  sent.length = 0; routes["v1/hot-copy"] = { hot_copy: null, hot_copies: [], restart: false };
  element("x-keep").listeners.change({ target: { checked: true } }); await settle();
  const post = sent.find((r) => r.path === "v1/hot-copy");
  check(post && JSON.stringify(JSON.parse(post.body)) === '{"keep_when_idle":true,"model":"deepseek-v4.1-flash"}', "ticking it saves keep_when_idle for that model");
  const says = run("diskBudget(" + JSON.stringify({ disk_budget: budget }) + ")");
  check(says === "Origami leaves 10 GB free on Fast; hot copies gave back 2.0 GB for remembered prompts; 2 prompts were not saved for lack of room.", "what each drive keeps free is said under the sheets: " + says);
  run("closeCopy(); [models, storageMap] = " + kept);
}

// Presets: a row each with its settings in words; Use posts it with the page's revision; saving one waits for a draft
// changed elsewhere to be reviewed.
{
  const presets = [{ name: "Long chats", values: { model: "glm-5.3-flash", context: "128k", quality: "dynamic", reasoning_effort: "high", memory_limit: "25.500000000GB", sampling: "recommended" } }];
  run(`dashboard = { ...dashboard, presets: ${JSON.stringify(presets)} }; revision = "r-presets"; offline = false; applying = null; reloading = false; job = null; jobPost = null; conflict = false; liveState = "ready"; showPresets()`);
  const html = element("presets").innerHTML;
  check(/<h3>Long chats<\/h3><p>GLM 5\.3 Flash<\/p>/.test(html) && /128K context/.test(html) && /<span>Dynamic<\/span>/.test(html) && /High thinking<br>unless the app asks/.test(html) && /At most 25\.5 GB of memory/.test(html)
    && /data-preset="use" data-name="Long chats"/.test(html) && /data-preset="delete"/.test(html), "a preset names its model and settings in words: " + html);
  check(/No thinking<br>whatever the app asks/.test(run("presetHtml(" + JSON.stringify({ name: "x", values: { reasoning_effort: "none", reasoning_override: "true" } }) + ")")), "and whether an app may ask for its own thinking level");
  sent.length = 0; routes["v1/presets/Long%20chats"] = { saved: ["context"], presets };
  await element("presets").listeners.click({ target: { closest: () => ({ dataset: { preset: "use", name: "Long chats" }, disabled: false }) } }); await settle();
  const use = sent.find((r) => r.path === "v1/presets/Long%20chats");
  check(use && use.method === "POST" && use.headers["If-Match"] === "r-presets" && /^Using Long chats · reload/.test(element("preset-note").textContent),
    "Use posts the preset with the page's revision and says Reload runs it: " + element("preset-note").textContent);
  run("conflict = true; gate()");
  check(element("preset-save").disabled && /Settings changed elsewhere/.test(element("preset-save").title), "saving a preset waits while settings changed elsewhere");
  run("conflict = false; gate()");
}

// The update line: hidden without a newer release; its text set as text, never as markup; links only to the releases page.
{
  run("showUpdate(null)");
  check(element("update").hidden, "no newer release: no update line");
  const update = { version: "3.2.10", installed: "3.2.2", summary: "<img src=x onerror=alert(1)> Faster replies.", replies: "Replies: unchanged.",
    url: "https://evil.example/", commands: ["cd /src/origami", "git fetch --tags origin", "git checkout v3.2.10", "swift build -c release"], restart: "Then restart Origami." };
  run(`showUpdate(${JSON.stringify(update)})`);
  check(!element("update").hidden && element("update-title").textContent === "3.2.10 is available"
    && element("update-summary").textContent === update.summary && element("update-summary").innerHTML === ""
    && element("update-replies").textContent === "Replies: unchanged.", "a newer release shows its line and its own words as plain text");
  check(element("update-link").href === "https://github.com/janji/origami/releases", "a link from elsewhere is replaced by the releases page");
  check(element("update-commands").textContent === update.commands.join("\n"), "the commands to copy, one per line");
  run(`showUpdate(${JSON.stringify({ ...update, url: "https://github.com/janji/origami/releases/tag/v3.2.10" })})`);
  check(element("update-link").href === "https://github.com/janji/origami/releases/tag/v3.2.10", "the release's own page is kept");
}

// 3.3.2: the page's own question dialog, the word a button shows at work, the big figure's digits and the folded strips.
{
  confirmed = []; confirmAnswer = false;
  const no = await run('ask("Set the memory limit to 25.5 GB and reload the model? Requests wait while it reloads.", "Set and reload")');
  check(no === false && element("ask-title").textContent === "Set the memory limit to 25.5 GB and reload the model?" && element("ask-text").textContent === "Requests wait while it reloads."
    && element("ask-yes").textContent === "Set and reload" && !("data-danger" in element("ask").attrs), "a question's asking sentence is the dialog's title (a decimal point does not split it), and its button names the action");
  confirmAnswer = true;
  const yes = await run('ask("Delete the preset Long chats? The settings stay as they are.", "Delete", { danger: true })');
  check(yes === true && "data-danger" in element("ask").attrs && !element("ask").open, "a question that removes something is marked, and closes once answered");
  element("ask-input").value = ""; element("ask").showModal = function () { this.open = true; element("ask-input").value = "Short chats"; element("ask-yes").click(); };
  check(await run('ask("A new name for Long chats?", "Rename", { value: "Long chats" })') === "Short chats", "a question with a field answers with what was typed");
  element("ask").showModal = function () { this.open = true; confirmed.push(this.dataset.asked); element(confirmAnswer ? "ask-yes" : "ask-no").click(); };
  check(run('busyWord("Delete…") + busyWord("Stop and unload") + busyWord("Save & reload") + busyWord("")') === "Deleting…Stopping…Saving…Working…", "a button at work names what it is doing");
  element("measure").textContent = "Time a short reply"; run('hold($("measure"), true, true)');
  check(element("measure").dataset.busy === "Timing…" && element("measure").attrs["aria-busy"] === "true", "the working button carries its word for the page to show");
  run('digits.shown = ""; digits("12.6")');
  check(element("nv").innerHTML === '<i class="">1</i><i class="">2</i><i class="">.</i><i class="">6</i>' && run('digits("12.9"), $("nv").innerHTML') === '<i class="">1</i><i class="">2</i><i class="">.</i><i class="f">9</i>', "only a digit that changes folds over");
  const bar = run('strip([["Writing 3.0 s", 3, "#fff"], ["Reading 1.0 s", 1, "#aaa"], ["Waiting", 0, "#000"]], "Time")');
  check(/aria-label="Time: Writing 3\.0 s, Reading 1\.0 s"/.test(bar) && /flex:3 1 0/.test(bar) && /flex:1 1 0/.test(bar) && !/Waiting/.test(bar), "a strip's parts are as wide as their amounts, an empty part is left out, and the strip says itself in words");
}

// 3.5.3: an idle page asks every 5 s, a working one every 2 s; the storage scan runs for Library alone, and again only
// after a change or a failed one.
{
  const scans = () => sent.filter((r) => r.path === "v1/storage").length;
  const poll = async () => { delays.length = 0; await run("refresh()"); await settle(); return delays.at(-1); };
  const before = routes["v1/dashboard"], storage = routes["v1/storage"];
  const idle = { status: "ready", version: "3.5.3", model: { name: "GLM-5.3-Flash", fingerprint: "glm" }, requests: { recent: [] }, settings: {} };
  routes["v1/jobs"] = { job: null }; routes["v1/dashboard"] = idle;
  run('reloading = false; applying = null; job = null; offline = false; chooseWorkspace("run")'); await poll();
  check(await poll() === 5000, "with nothing running the page asks again after 5 s");
  routes["v1/dashboard"] = { ...idle, requests: { recent: [], current: { phase: "decode", seconds: 3, completion_tokens: 9 } } };
  check(await poll() === 2000, "during a reply it asks every 2 s");
  routes["v1/dashboard"] = { ...idle, queue: { queued: 1 } };
  check(await poll() === 2000, "and with a request waiting");
  routes["v1/dashboard"] = [{ status: "loading", version: "3.5.3", model: "glm-5.3-flash" }, 503];
  check(await poll() === 2000, "and while a model loads");
  routes["v1/dashboard"] = idle; await poll();
  delays.length = 0; run('reloadStarted("check")');
  check(delays.at(-1) === 1000, "a reload is asked for at once, not at the idle pace"); run("reloading = false");
  run("storageAt = 0"); let count = scans(); await poll(); await poll();
  check(scans() === count, "no storage scan while Library is not open");
  routes["v1/storage"] = { running: "glm-5.3-flash", drives: [] };
  run('chooseWorkspace("library")'); await settle();
  check(scans() === count + 1, "opening Library scans once");
  run("storageAt -= 3600e3"); await poll(); await poll();
  check(scans() === count + 1, "and no timer scans again");
  run("storageAt = 0"); await poll(); await poll();
  check(scans() === count + 2, "a change does, once");
  let finish; routes["v1/storage"] = () => new Promise((done) => { finish = () => done(answer({ running: "glm-5.3-flash", drives: [] })); });
  run("storageAt = 0"); await poll(); run("loadStorage()"); routes["v1/storage"] = { running: "glm-5.3-flash", drives: [] };
  finish(); await settle(); await poll(); await poll();
  check(scans() === count + 4, "a change during a scan is read by one more scan");
  routes["v1/storage"] = [{ error: { message: "no" } }, 500]; run("storageAt = 0"); await poll(); count = scans();
  await poll(); run("storageAt -= 21e3"); await poll();
  check(scans() === count + 1, "a failed scan is tried again after 20 s");
  routes["v1/storage"] = storage; routes["v1/dashboard"] = before; run('chooseWorkspace("run")');
}

process.exit(failures ? 1 : 0);
