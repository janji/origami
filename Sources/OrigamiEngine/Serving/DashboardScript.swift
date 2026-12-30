enum DashboardScript {
    static let js = #"""
        const fmt = new Intl.NumberFormat("en-US"), one = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
        // Memory amounts in decimal GB, as settings, the CLI and the logs read and print them ("25.5GB" reads 25.5 GB here
        // too); only this Mac's own size is named as macOS does (binary: a "32 GB" Mac). Drives as Finder does (decimal GB).
        const GIB = 1073741824, GB = 1e9;
        const gb = (bytes) => one.format(bytes / GB) + " GB", disk = (bytes) => one.format(bytes / 1e9) + " GB";
        const memoryText = (text) => String(text || "").replace(/(\d+(?:\.\d+)?) ?GB\b/g, (all, n) => gb(n * 1e9));
        // iPadOS before 15.4 has no <dialog>.showModal: the folder browser and the saved-prompt viewer open as a fixed overlay
        // there, close with Escape and say so with a close event, as a modal dialog does.
        document.querySelectorAll("dialog").forEach((dialog) => {
          if (typeof dialog.showModal === "function") return;
          if (!("open" in dialog)) Object.defineProperty(dialog, "open", { get: () => dialog.hasAttribute("open") });
          dialog.showModal = () => {
            dialog.setAttribute("open", ""); dialog.setAttribute("data-fallback", "");
            const first = dialog.querySelector("button, input"); if (first) first.focus();
          };
          dialog.close = () => { if (!dialog.hasAttribute("open")) return; dialog.removeAttribute("open"); dialog.dispatchEvent(new Event("close")); };
          dialog.addEventListener("keydown", (event) => { if (event.key === "Escape") dialog.close(); });
        });
        // The server's key when it has one: `origami dashboard` (and the QR code under Access) opens this page with it after
        // #key=, which never reaches a server or a log, or it is pasted when the page asks; this browser keeps it and sends it
        // with every request.
        const keyStore = (key) => { try { if (key !== undefined) localStorage.setItem("origami-key", key); return localStorage.getItem("origami-key") || ""; } catch (error) { return key || ""; } };
        let apiKey = (() => {
          const given = /(?:^#|&)key=([^&]*)/.exec(location.hash);
          if (given) history.replaceState(null, "", location.pathname);
          return keyStore(given ? decodeURIComponent(given[1]) : undefined);
        })();
        // `draftBase`: the revision the dials' draft was based on, sent with its save so the server refuses it when a key it
        // writes changed since; `review`: what changed elsewhere, from that refusal, until Keep mine or Take theirs.
        let workspace = "run", revision = null, generation = null, dashboard = null, conflict = false, syncedRevision = null, draftBase = null, review = null;
        let observed = 0, unanswered = 0, pollBusy = false, pollSeq = 0, auxAt = 0, storageAt = 0, setupSeq = 0;
        const api = (path, options = {}) => fetch(path, { cache: "no-store", ...(typeof AbortSignal !== "undefined" && AbortSignal.timeout ? { signal: AbortSignal.timeout(15000) } : {}), ...options,
          headers: { ...(options.headers || {}), ...(apiKey ? { Authorization: "Bearer " + apiKey } : {}) } });
        const post = (path, body, base = revision) => api(path, { method: "POST", headers: { "Content-Type": "application/json", ...(base && ["v1/config", "v1/hot-copy", "v1/memory/wired"].includes(path) ? { "If-Match": base } : {}) },
          // The administrator dialog and a whole reply (Measure) take longer than the 15 s every other call gets.
          ...(SLOW_POSTS[path] && typeof AbortSignal !== "undefined" && AbortSignal.timeout ? { signal: AbortSignal.timeout(SLOW_POSTS[path]) } : {}), body: JSON.stringify(body) });
        const SLOW_POSTS = { "v1/memory/wired": 135000, "v1/chat/completions": 300000 };
        // What an action said, as a toast at the top right. The notes that actions write (`SAID`) show this way: done fades by
        // itself, working stays until it ends, failed stays until dismissed. `from` names the source, whose next word replaces it.
        const SAID = ["model-note", "health-note", "prompt-note", "wired-note", "sm-note", "preset-note", "restore-note", "experts-note", "storage-note", "folders-note", "connect-note", "acc-note", "acc-copy-note", "update-note"];
        const DONE = /^(Saved|Copied|Deleted|Renamed|Using|Restored|Forgotten|Removed|Added|Done|Kept|Moved|Cleared|Created|Restarting)\b| holds the settings saved now/;
        const WRONG = /^(Could not|Not |No |It did not|That )|did not|not saved|failed|cannot|can't|refused|is not|was not|too (little|small|large)/i;
        function toast(text, from, kind) {
          const box = $("toasts");
          let el = [...box.children].find((t) => t.dataset.from === from);
          const gone = (t) => { clearTimeout(t.timer); t.setAttribute("data-out", ""); setTimeout(() => t.remove(), 220); };
          if (!text) { if (el && el.dataset.kind === "work") gone(el); return; }
          kind = kind || (/…$/.test(text) ? "work" : DONE.test(text) ? "ok" : WRONG.test(text) ? "bad" : "info");
          if (!el) { el = document.createElement("div"); el.className = "toast"; el.dataset.from = from; box.appendChild(el); }
          el.dataset.kind = kind; el.removeAttribute("data-out"); clearTimeout(el.timer);
          el.innerHTML = "<span>" + esc(text) + '</span><button type="button" aria-label="Dismiss"><svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true"><path d="M1 1l8 8M9 1 1 9" stroke="currentColor" fill="none"/></svg></button>';
          el.lastChild.onclick = () => gone(el);
          if (kind === "ok" || kind === "info") el.timer = setTimeout(() => gone(el), kind === "ok" ? 6000 : 12000);
        }
        SAID.forEach((id) => new MutationObserver(() => toast($(id).textContent.trim(), id)).observe($(id), { childList: true, characterData: true, subtree: true }));
        // The word a button shows while its action runs: "Delete…" turns to "Deleting…".
        const BUSY = { delete: "Deleting…", remove: "Removing…", unlist: "Unlisting…", save: "Saving…", load: "Loading…", start: "Starting…", stop: "Stopping…", unload: "Unloading…", time: "Timing…", change: "Changing…", try: "Starting…", measure: "Measuring…", add: "Adding…",
          move: "Moving…", check: "Checking…", look: "Looking…", use: "Applying…", apply: "Applying…", run: "Starting…", reload: "Reloading…", restart: "Restarting…", restore: "Restoring…", rename: "Renaming…",
          keep: "Saving…", cancel: "Cancelling…", dismiss: "Dismissing…", clear: "Clearing…", forget: "Forgetting…", recover: "Recovering…", create: "Creating…", discard: "Discarding…", update: "Updating…", set: "Setting up…", copy: "Copying…", locate: "Checking…" };
        const busyWord = (label) => BUSY[(/[a-z]+/i.exec(label || "") || [""])[0].toLowerCase()] || "Working…";
        // A question before something that cannot be undone, stops replies or takes long: its sentence that asks is the
        // title, and the button names the action. Resolves true or false; with `value`, the text typed or false.
        let asked = null;
        function ask(text, yes = "Continue", { danger = false, value = null } = {}) {
          if (asked) asked(false);
          const dialog = $("ask"), parts = String(text).match(/\S.*?[.?!](?=\s|$)/g) || [text], q = parts.findIndex((t) => /\?$/.test(t)), title = parts[q < 0 ? 0 : q];
          dialog.dataset.asked = text; dialog.toggleAttribute("data-danger", danger);
          $("ask-title").textContent = title; $("ask-text").textContent = parts.filter((t) => t !== title).join(" ");
          $("ask-yes").textContent = yes; $("ask-input").hidden = value == null; $("ask-input").value = value == null ? "" : value;
          return new Promise((resolve) => {
            asked = (answer) => { asked = null; if (dialog.open) dialog.close(); resolve(answer); };
            dialog.showModal();
            (value != null ? $("ask-input") : danger ? $("ask-no") : $("ask-yes")).focus();
          });
        }
        $("ask-yes").addEventListener("click", () => { if (asked) asked($("ask-input").hidden ? true : $("ask-input").value); });
        $("ask-no").addEventListener("click", () => { if (asked) asked(false); });
        $("ask").addEventListener("close", () => { if (asked) asked(false); });
        $("ask-input").addEventListener("keydown", (event) => { if (event.key === "Enter") $("ask-yes").click(); });
        function ago(when) {
          const s = Math.max(0, (Date.now() - new Date(when).getTime()) / 1000);
          return s < 60 ? "just now" : s < 3600 ? Math.round(s / 60) + " min ago" : s < 86400 ? Math.round(s / 3600) + " h ago" : Math.round(s / 86400) + " d ago";
        }
        // A few-token answer measures start-up and saving, not writing speed.
        const measured = (r) => r.decode_tps > 0 && r.completion_tokens >= 16;
        const endings = { length: "hit the length limit", tool_calls: "called a tool", error: "failed", cancelled: "cancelled", gpu_interrupted: "interrupted by macOS (GPU busy)" };
        // What the narrow table keeps under the prompt: the endings that say a request did not go as asked.
        const alarming = ["error", "cancelled", "gpu_interrupted"];
        const clock = (when) => new Date(when).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

        const macGB = (bytes) => Math.round(bytes / GIB) + " GB";
        // How long something took or takes, in a few words.
        const spell = (s) => s < 10 ? one.format(s) + " s" : s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : one.format(s / 3600) + " h";
        const exactly = (s) => s < 90 ? Math.round(s) + " s" : Math.floor(s / 60) + " min " + Math.round(s % 60) + " s";
        // This Mac's memory at the settings the dials show: what Origami would hold, by part, and what it leaves.
        const PARTS = { fixed: ["Always loaded", PAPER.mid], experts: ["Parts of the model", PAPER.pale], context: ["Context", PAPER.dusk, PAPER.ink], others: ["Everything else", PAPER.night, PAPER.ink] };
        function showMemory(m) {
          const order = Object.keys(PARTS), parts = m.split.slice().sort((a, b) => order.indexOf(a.part) - order.indexOf(b.part));
          if (swap("mem", strip(parts.map((p) => { const [name, paper, ink] = PARTS[p.part] || [p.label, PAPER.deep]; return [name + " " + amount(p.bytes / GB), p.bytes, paper, ink]; }), "This Mac's " + macGB(m.ram_bytes) + " of memory"))) trim($("mem"));
        }

        // The dials. Each holds a list of stops; the plan endpoint answers for the stop each one points at.
        // Quality: the levels the running model offers (its plan's or status's list).
        const LEVEL_LABELS = { exact: "Exact", close: "Close", dynamic: "Dynamic", fast: "Fast", fastest: "Fastest" };
        // What each level does, in plain words, where the plan has no measured description.
        const LEVEL_WORDS = {
          close: "Almost the model's own replies, a little faster: where the choice is close, it prefers what memory already holds.",
          dynamic: "Skips the parts that matter least, only where the model is sure of the next word. Replies differ a little.",
          fast: "Skips the parts that matter least everywhere. Quicker, and replies differ.",
          fastest: "The quickest. Replies differ the most.",
        };
        let LEVELS = [["exact", "Exact"]];
        function setLevels(names) {
          LEVELS = ["exact"].concat((names || []).filter((n) => n !== "exact" && LEVEL_LABELS[n])).map((n) => [n, LEVEL_LABELS[n]]);
          $("quality").max = String(LEVELS.length - 1);
          const floor = $("st-floor").value;
          $("st-floor").innerHTML = LEVELS.slice(1).map((l) => '<option value="' + l[0] + '">' + l[1] + "</option>").join("");
          if (LEVELS.some((l) => l[0] === floor)) $("st-floor").value = floor;
        }
        const chosenLevel = () => LEVELS[+$("quality").value] || LEVELS[LEVELS.length - 1];
        // A level the model does not offer shows as the one the server runs: fastest as the last, close (and anything else) as exact.
        const levelAt = (name) => { const at = LEVELS.findIndex((l) => l[0] === name); return at >= 0 ? at : LEVEL_LABELS[name] && name !== "exact" && name !== "close" ? LEVELS.length - 1 : 0; };
        // The plan's context.limit (the model's own) bounds the dial: 256K for Flash, 1M for a model that declares it.
        const CONTEXTS = [[8192, "8K"], [32768, "32K"], [65536, "64K"], [131072, "128K"], [262144, "256K"], [524288, "512K"], [1048576, "1M"]];
        let base = null, memoryStops = [], autoMemory = true, ready = false, kind = "qwen", modelChoice = null, modelInitial = null, initial = null, status = null, launched = [];
        // The dashboard's job (preparing smaller experts, adding a model), models found on this Mac, and the model being added.
        // `jobLive`: the job this page saw running or started (kind and start time), whose end alone chooses or previews anything;
        // `modelByJob`: the model menu's choice came from an add job, not from the menu itself.
        let job = null, jobLive = null, modelByJob = false, addedNow = null, found = null, models = [], addSource = null;
        const jobId = (j) => j && j.kind + "@" + j.started;
        const running = () => !!job && job.state === "running";
        // No model runs (none yet, or one that did not start): only the model menu and what fixes it show.
        let noModel = false;
        function setNoModel(on) {
          noModel = on;
          $("tune").hidden = on; $("setup-empty").hidden = !on;
          showStart(); showFolders();
        }
        function showStart() { $("use-model").hidden = !noModel || !modelChoice || modelChoice === modelInitial || noticeKind === "missing"; gate(); }
        const driveLabel = (name) => name === "internal drive" ? "This Mac" : name;
        // A dial's stops as a folded strip to choose from; its hidden input (`t-context`: `context`) holds the choice.
        function ticks(id, labels, on, far = []) {
          const off = $(id.slice(2)).disabled ? " disabled" : "";
          swap(id, labels.map((text, i) => '<button type="button" role="radio" aria-checked="' + (i === on) + '" tabindex="' + (i === on ? 0 : -1) + '" data-stop="' + i + '" data-key="' + id + "-" + i + '"' +
            (far.includes(i) ? ' class="far"' : "") + off + "><span>" + esc(text) + "</span></button>").join(""));
        }
        $("dials").addEventListener("click", (event) => {
          const b = event.target.closest && event.target.closest("button[data-stop]");
          if (!b || b.disabled) return;
          const id = b.parentNode.id.slice(2);
          if ($(id).value === b.dataset.stop) return;
          $(id).value = b.dataset.stop; dialMoved(id);
        });
        // The arrow keys go through the parts of any strip of choices, as in a group of radio buttons.
        document.addEventListener("keydown", (event) => {
          const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key], at = step && event.target.closest && event.target.closest('button[role="radio"]');
          if (!at) return;
          const group = at.closest('[role="radiogroup"]'), all = [...group.querySelectorAll('button[role="radio"]')].filter((b) => !b.disabled), next = all[(all.indexOf(at) + step + all.length) % all.length];
          event.preventDefault();
          if (!next || next === at) return;
          const key = next.dataset.key; next.focus(); next.click();
          const again = group.querySelector('[data-key="' + CSS.escape(key) + '"]'); if (again) again.focus();
        });
        function setFill(input) { const max = +input.max || 1; input.style.setProperty("--fill", (100 * (+input.value) / max) + "%"); }
        // The thinking a reply does when its request asks for none (`reasoning_effort`); a request's own level still wins.
        const EFFORT_INFO = [["none", "Not at all", "Answers at once."], ["low", "Low", "A moment, for simple things."], ["medium", "Medium", "For everyday questions."],
          ["high", "High", "For hard questions. Slower to start."], ["max", "Max", "As long as it wants."]];
        // The stops are the levels the running model tells apart (`reasoning_efforts` in `v1/models`), each once.
        const EFFORTS = EFFORT_INFO.slice();
        const effortRank = (name) => ["none", "minimal", "low", "medium", "high", "xhigh", "max"].indexOf(name);
        // A level's stop: its own, else the highest listed level below it (`minimal` is `none`; `xhigh` is Qwen's `high`).
        const effortIndex = (name) => { const rank = effortRank(name); let at = 0;
          EFFORTS.forEach((e, i) => { if (e[0] === name || effortRank(e[0]) <= rank) at = i; }); return at; };
        function setEfforts(names) {
          const list = EFFORT_INFO.filter((e) => names.includes(e[0]));
          if (!list.length || list.map((e) => e[0]).join() === EFFORTS.map((e) => e[0]).join()) return;
          const name = EFFORTS[+$("reasoning").value][0];
          EFFORTS.splice(0, EFFORTS.length, ...list);
          $("reasoning").max = String(EFFORTS.length - 1);
          $("reasoning").value = String(effortIndex(name));
          drawThinking();
        }
        function setReasoning(s) {
          const at = s && s.settings && s.settings.reasoning_effort, own = s && s.settings && s.settings.reasoning_override;
          $("reasoning").value = String(effortIndex(at ? at.value : "none"));
          $("reasoning").disabled = launched.includes("reasoning"); $("d-reasoning").toggleAttribute("data-off", $("reasoning").disabled);
          $("d-override").hidden = !own; $("override").value = own && own.value === "true" ? "1" : "0"; $("override").disabled = launched.includes("override");
        }
        // How long it thinks, and whose level wins when an app sends one of its own (`reasoning_override`).
        function drawThinking() {
          const effort = EFFORTS[+$("reasoning").value], mine = $("override").value === "1";
          ticks("t-reasoning", EFFORTS.map((x) => x[1]), +$("reasoning").value);
          $("h-reasoning").textContent = effort[2];
          ticks("t-override", ["Follow the app", "Always use mine"], mine ? 1 : 0);
          $("h-override").textContent = effort[0] === "none" ? mine ? "No reply thinks first, whatever the app sends." : "The app's level wins. Apps that do not choose get no thinking."
            : mine ? "Every reply uses " + effort[1] + ", whatever the app sends." : "The app's level wins. " + effort[1] + " is for apps that do not choose.";
          if (launched.includes("reasoning")) $("h-reasoning").textContent = "Set by the command that started Origami.";
        }
        function current() {
          return { context: CONTEXTS[+$("context").value][0], quality: chosenLevel()[0],
                   memory: autoMemory ? "auto" : memoryStops[+$("memory").value], reasoning: EFFORTS[+$("reasoning").value][0], override: $("override").value === "1" };
        }
        const wiredMemory = () => dashboard && dashboard.wired_memory;
        // Explicit decimal GB to byte precision: unitless values mean GB to Settings.parseBytes, and rounding a final
        // slider stop to hundredths of GB could exceed this Mac's safe maximum.
        const memorySetting = (value) => value === "auto" ? "auto" : (Math.floor(value * GB) / 1e9).toFixed(9) + "GB";
        function memoryRange(maximum, selected) {
          const most = maximum / GB;
          memoryStops = [];
          for (let g = Math.min(8, Math.floor(most)); g <= most; g += 1) memoryStops.push(g);
          if (!memoryStops.length || memoryStops[memoryStops.length - 1] < most) memoryStops.push(most);
          $("memory").max = String(Math.max(0, memoryStops.length - 1));
          const at = memoryStops.findIndex(g => g * GB >= selected);
          $("memory").value = String(at < 0 ? memoryStops.length - 1 : at);
        }
        function showWiredMemory() {
          const w = wiredMemory(); $("wired-memory").hidden = !w;
          if (!w) return;
          const amount = (value, absent = "Unavailable") => typeof value === "number" && value > 0 ? gb(value) : absent;
          $("wired-saved").textContent = amount(w.configured_budget_bytes, "Automatic");
          $("wired-active").textContent = amount(w.active_budget_bytes, "Not loaded");
          $("wired-usable").textContent = amount(w.usable_budget_bytes, "Not loaded");
          $("wired-footprint").textContent = amount(w.physical_footprint_bytes, "Not loaded");
          $("wired-system").textContent = w.system_default ? "Automatic · " + amount(w.effective_limit_bytes) : amount(w.system_limit_bytes);
          $("wired-metal").textContent = amount(w.metal_recommended_bytes);
          $("wired-help").textContent = w.supported ? "Save sets Origami’s target and raises the macOS ceiling if needed. Raising it asks for an administrator on this Mac. The macOS change lasts until reboot; the saved limit is kept. Footprint includes all model-process memory."
            : "The macOS memory limit for the GPU is unavailable on this Mac. Origami’s saved budget remains separate from Metal’s recommendation.";
          const changedMemory = initial && current().memory !== initial.memory;
          const target = current().memory === "auto" ? null : current().memory * GB;
          const effective = w.effective_limit_bytes ?? w.system_limit_bytes;
          $("wired-state").textContent = changedMemory ? (w.supported && target > effective ? "Saving this budget requires administrator approval on this Mac. " : "") + "Save and reload to use it."
            : w.requires_raise ? "The saved budget exceeds the current macOS ceiling. Restore the ceiling after a reboot."
            : dashboard.reload_required ? pendingText()
            : w.temporarily_reduced ? "The allowance is temporarily reduced to relieve memory pressure or stay within the loaded limit. It recovers when macOS is stable." : "";
          $("wired-restore").hidden = !w.supported || !w.requires_raise;
        }
        const CONTEXT_WORDS = { 8192: "A few pages.", 32768: "A long article, or some code.", 65536: "A short book.", 131072: "A long book.", 262144: "About 500 pages: a long working session with a coding agent.",
          524288: "Two long books.", 1048576: "Everything it can. Needs more memory." };
        function drawDials(plan) {
          const v = current(), c = plan ? plan.context : null, inMemory = c ? c.in_memory_up_to : 262144;
          // Only the lengths the model takes (GLM and DeepSeek stop at their own).
          const stops = CONTEXTS.slice(0, +$("context").max + 1);
          ticks("t-context", stops.map((x) => x[1]), +$("context").value, stops.map((x, i) => x[0] > inMemory ? i : -1).filter((i) => i >= 0));
          $("h-context").textContent = CONTEXT_WORDS[v.context] + (c && c.paged ? " Above " + fmt.format(inMemory / 1024) + "K this Mac keeps it in a file on disk: long replies slow down." : "");
          ticks("t-quality", LEVELS.map((x) => x[1]), +$("quality").value);
          drawThinking();
          const level = plan && (plan.quality.levels || []).find((l) => l.name === v.quality);
          $("h-quality").textContent = v.quality === "exact" ? "The model's own replies, nothing skipped." : LEVEL_WORDS[v.quality] || (level && level.quality ? level.quality.split(";")[0].replace(/^./, (c) => c.toUpperCase()) + "." : "Replies can differ slightly from exact.");
          const w = wiredMemory(), m = plan ? plan.memory : w ? { cap_bytes: w.active_budget_bytes || w.configured_budget_bytes || w.safe_max_budget_bytes, ram_bytes: w.physical_memory_bytes } : null;
          if (m) {
            // A saved limit between two stops shows as saved until the slider moves (Apply sends it only then).
            const kept = !autoMemory && storedMemory && initial && v.memory === initial.memory, limit = autoMemory ? plan && plan.memory.cap_bytes || 0 : kept ? storedMemory : v.memory * GB;
            $("o-memory").textContent = limit ? "up to " + gb(limit) : "";
            $("h-memory").textContent = (autoMemory ? "Origami takes what this Mac can spare" + (limit ? ", up to " + gb(limit) : "") + ", and gives it back when other apps need it." : "Never more than " + gb(limit) + ". macOS can take some back for a while when memory runs short.")
              + (w && !autoMemory ? " At most " + gb(w.safe_max_budget_bytes) + " here, which leaves " + gb(w.os_headroom_bytes) + " for macOS and other apps." : "");
          }
          $("auto").setAttribute("aria-pressed", String(autoMemory));
          const lowBit = /low-bit/.test(status && status.model && status.model.experts || "") && modelChoice === modelInitial;
          if (lowBit && v.quality === "exact") $("h-quality").textContent = "This model's low-bit experts make its replies differ from the exact model at every level.";
          ["context", "quality", "memory"].filter((id) => launched.includes(id)).forEach((id) => { $("h-" + id).textContent = "Set by the command that started Origami."; });
          setFill($("memory"));
          const name = nice(modelInitial).name;
          $("tune-for").textContent = modelInitial ? "These apply to " + name + ". Each model keeps its own." : "";
          showWiredMemory();
        }
        // What moved since the setup loaded (a setting the dials cannot show exactly, such as a 100K context, moved only when its dial does).
        // Only a dial the user moved in this page is ever saved: a value a refresh, a reload or another model left on a
        // dial is not an edit. `rebase` takes what the dials show as the saved state and forgets the moves.
        const touched = new Set();
        function rebase() { initial = current(); touched.clear(); draftBase = revision; }
        function changes() {
          const out = {}, v = current();
          if (initial) {
            const moved = (k) => touched.has(k) && v[k] !== initial[k];
            if (moved("context")) out.context = v.context / 1024 + "k";
            if (moved("quality")) out.quality = v.quality;
            if (moved("reasoning")) out.reasoning_effort = v.reasoning;
            if (moved("override")) out.reasoning_override = String(v.override);
            if (moved("memory")) out.memory_limit = memorySetting(v.memory);
          }
          if (modelChoice !== null && modelChoice !== modelInitial) out.model = modelChoice;
          return out;
        }
        const changed = () => Object.keys(changes()).length > 0;
        const dirty = () => changed() || Object.keys(samplingChanges()).length > 0;
        // A page left open across an upgrade runs the old page's code: it reloads once when the server's version changes,
        // not over unsaved settings (the next status tries again).
        let pageVersion = null;
        function versionSeen(v) {
          if (!v) return;
          if (!pageVersion) pageVersion = v;
          else if (v !== pageVersion && !dirty()) { pageVersion = v; location.reload(); }
        }
        let planTimer = null, planSeq = 0, storedMemory = null;
        // A dial names itself when the user moves it; a call without a name takes every dial that differs as moved.
        function dialMoved(id) {
          if (typeof id === "string") touched.add(id);
          else if (initial) { const v = current(); for (const k of Object.keys(v)) if (v[k] !== initial[k]) touched.add(k); }
          redrawDials();
        }
        function redrawDials() {
          if (!applying && !reloading) $("apply-note").textContent = "";
          drawDials(lastPlan);
          showStart();
          clearTimeout(planTimer); planTimer = setTimeout(previewPlan, 140);
        }
        let lastPlan = null, planRefused = false;
        async function previewPlan() {
          if (!base) { showEffects(); return; }
          const v = current(), seq = ++planSeq, started = generation;
          try {
            const query = { context: v.context, quality: v.quality, memory_limit: memorySetting(v.memory) };
            const response = await api("v1/plan?" + new URLSearchParams(query)), plan = await response.json();
            if (seq !== planSeq || started !== generation) return;
            planRefused = response.status === 400 || response.status === 422;
            if (!response.ok) { $("fits").dataset.state = "warn"; $("fits").textContent = ((plan.error && plan.error.message) || "No plan for these settings.").replace(/^No plan for these settings: /, "These settings cannot run: "); showEffects(); gate(); return; }
            lastPlan = plan; readout(plan); drawDials(plan); gate();
          } catch (error) { if (seq === planSeq) { $("fits").dataset.state = "warn"; $("fits").textContent = "Could not reach Origami."; } }
        }
        // This Mac's own speed: the tokens its last replies wrote over the time they took to write, at the current setup (so
        // a short reply, which writes slower, weighs as little as it is). Nothing here is predicted.
        function nowSpeed() {
          // The level replies run at: the plan's, else the server's setting (a level name; a custom mix counts every reply).
          const setting = status && status.settings && status.settings.quality ? status.settings.quality.value : null;
          const quality = base ? base.settings.quality : LEVELS.some((l) => l[0] === setting) ? setting : null;
          const values = ((status && status.requests && status.requests.recent) || []).filter((r) => measured(r) && (!quality || (r.mode || "exact") === quality)).slice(-5);
          const n = values.length, tokens = values.reduce((sum, r) => sum + r.completion_tokens, 0), time = values.reduce((sum, r) => sum + r.completion_tokens / r.decode_tps, 0);
          return n ? { tps: tokens / time, count: n } : null;
        }
        // The writing speed as Tune for this Mac says it, beside the button that times a short reply.
        function showSpeed() {
          if (measuring) return;
          const up = status && status.status === "ready" && !reloading, now = up ? nowSpeed() : null;
          $("basis").textContent = now ? "The last " + (now.count === 1 ? "reply" : now.count + " replies") + " averaged " + one.format(now.tps) + " tokens a second." : up ? "No timed reply yet." : "";
        }
        // Tuning (`origami tune`, run as a job): the memory search, or each quality level's speed with a level to apply.
        function showSelfTune(s) {
          const t = s.tuning;
          ["st-options", "st-scope", "st-go"].forEach((id) => { $(id).hidden = !t; });
          if (!t) return;
          const run = dashboard && dashboard.last_tuning, relevant = run && run.key === t.key;
          const labels = { incomplete: "Incomplete · settings unchanged", aborted: "Interrupted · settings unchanged", comparison: "Comparison ready" };
          $("st-line").textContent = relevant && labels[run.outcome] || "Times it here and suggests settings";
          if (relevant && ["incomplete", "aborted"].includes(run.outcome) && !running()) $("st-note").textContent = run.reason || "No complete comparison measured.";
          const p = dashboard && dashboard.tuning_proposal;
          // A proposal of an older build's timing comparison (kind "performance") is not offered.
          if (!p || p.kind !== "tradeoffs" || p.key !== t.key || p.revision !== revision) { $("st-result").innerHTML = ""; return; }
          $("st-result").innerHTML = '<p class="note">Speed measurements only; answer quality is not scored. Large variation makes close speed differences unreliable.</p><table><thead><tr><th>Mode</th><th>Tokens a second</th><th>First token</th><th>Samples</th><th>Variation</th><th></th></tr></thead><tbody>' + (p.results || []).map(r => {
            const valid = Number.isFinite(r.decode_tps) && r.decode_tps > 0 && Number.isFinite(r.first_token_seconds) && r.first_token_seconds >= 0 && Number.isFinite(r.spread) && r.spread >= 0 && Number.isInteger(r.samples) && r.samples >= 2;
            return '<tr><td>' + esc(r.quality) + '</td><td>' + (valid ? one.format(r.decode_tps) : '—') + '</td><td>' + (valid ? one.format(r.first_token_seconds) + ' s' : '—') + '</td><td>' + (Number.isInteger(r.samples) && r.samples >= 0 ? fmt.format(r.samples) : '—') + '</td><td>' + (valid ? Math.round(r.spread * 100) + '%' : 'Not measured') + '</td><td><button type="button" data-tune-apply="' + esc(r.quality) + '"' + (valid ? '' : ' data-why="At least two complete speed measurements are required" data-blocked disabled title="At least two complete speed measurements are required"') + '>Apply</button></td></tr>';
          }).join("") + '</tbody></table>';
        }
        // Memory in plain words, for Settings and the unfolded crane: how much Origami uses and may use (the
        // title), who decided that figure (`who`), and what to know or do (`lines`), with the limit a button can set (`use`)
        // and the measurement a button can start (`measure`). Every state is in Tests/dashboard-checks.mjs.
        const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        const onDay = (iso) => { const d = new Date(iso); return isNaN(d) ? "an earlier day" : d.getDate() + " " + MONTHS[d.getMonth()]; };
        // `MemoryGovernor.lastCut`'s reason as what happened (`SlowReason.cutWhy` says the same for the Slowed-by box).
        const cutWhy = (r) => /^macOS reports critical/.test(r) ? "it was very short of memory" : /^macOS reports/.test(r) ? "it was running short of memory"
          : /^the system swap/.test(r) ? "the Mac had started to use swap (memory written to disk)" : /^process memory exceeds/.test(r) ? "Origami had gone over its own limit" : "free memory had run low";
        // `SelfTuning.memoryStaleness` as why a measurement no longer counts.
        const staleWhy = (r) => /^cut on (\d+) days/.test(r) ? "macOS took memory back on " + /^cut on (\d+)/.exec(r)[1] + " days since then"
          : /^another /.test(r) ? "it was made for " + r : /^over (\d+) days old/.test(r) ? "it is " + r : r;
        function memoryWords(s) {
          const m = s.memory || {}, ml = s.memory_learned || {}, a = ml.limit_advice || null, may = m.cap_bytes || 0;
          const saved = dashboard && dashboard.saved_settings || {}, explicit = m.budget_mode === "explicit";
          const testing = running() && job.kind === "tune" && /memory limit/.test(job.title || "");
          const measuredKind = !!a && "measured" in a, sugg = a && a.suggested_bytes || 0, near = (x) => Math.abs(may - x) < 3e8;
          // A measurement under the ceiling is where automatic memory starts (`MemoryGovernor`'s `start`), not its top.
          const startsAt = measuredKind && a.applied === true && !!sugg && sugg + 3e8 <= may;
          const inForce = measuredKind && a.applied === true && !!sugg && (near(sugg) || startsAt);
          const yours = saved.memory_limit ? /^\d/.test(saved.memory_limit.value || "") : explicit && !inForce;
          // `SlowedBy.reduced`, as the status says it: a budget lower because other apps hold the rest is no warning.
          const lower = !!m.temporarily_reduced;
          // Under the limit all the same: other apps hold the rest, or it rests at the level this Mac kept lately (`MemoryHistory.kept`).
          const keeps = !lower && (m.budget_bytes || may) + 2.5e8 < (m.target_bytes || 0);
          // What it may use now, and the limit as a second figure where that is less.
          const back = m.recovery_target_bytes || 0, less = back > 0 && back + 2.5e8 < (m.target_bytes || 0), now = less ? back : may;
          const w = { lines: [], use: 0, measure: "" };
          w.title = lower ? "Origami uses <b>" + gb(m.footprint_bytes || 0) + "</b>. It may use up to " + gb(now) + (less ? " now" : "") + " but holds itself to " + gb(m.budget_bytes) + " for now."
            : "Origami uses <b>" + gb(m.footprint_bytes || 0) + "</b>" + (m.footprint_bytes > now ? ", just over the " : " of the ") + gb(now) + (less ? " it may use now. Its limit is " + gb(may) + "." : " it may use.");
          w.who = testing ? "A memory search is running. Origami reloads the model at a few limits to find the most memory this Mac keeps, so these figures change until it ends."
            : startsAt ? "Automatic starts at the " + gb(sugg) + " Origami measured on " + onDay(a.measured) + ", the most this Mac kept for Origami then. Origami uses more by itself while memory stays free."
            : inForce ? "Automatic uses the " + gb(sugg) + " Origami measured on " + onDay(a.measured) + ". It is the most memory this Mac kept for Origami without macOS taking any back."
            : yours ? "You set this limit yourself."
            : measuredKind && a.stale ? "Origami chose this limit from this Mac's memory size, because its measurement from " + onDay(a.measured) + " no longer counts (" + staleWhy(a.stale) + ")."
            : "Origami chose this limit from this Mac's memory size, leaving room for macOS and other apps.";
          // Whether the limit is what slows replies now, first: the server's own findings (`SlowedBy`), so the page and
          // `origami status` cannot disagree.
          const found = Array.isArray(s.slowed_by) ? s.slowed_by.concat(s.speed_notes || []) : null, full = found && found.find((c) => c.id === "memory_full");
          const timed = ((s.requests && s.requests.recent) || []).some((r) => r.stage_seconds && r.stage_seconds.generation > 0);
          if (testing || lower || !found) { }
          else if (found.some((c) => c.id === "warming_up")) w.lines.push("Origami has just loaded the model and is warming up, so the limit is not what slows it now. Wait for the first reply before changing it.");
          else if (full) w.lines.push("The limit is holding Origami back: " + full.text.replace(/^The/, "the") + ". " + full.fix);
          else if (timed) w.lines.push("The limit is enough right now: replies hardly wait for the drive.");
          w.lines.push(w.who);
          const cutAgo = m.last_cut ? (Date.now() - new Date(m.last_cut.at).getTime()) / 1000 : Infinity;
          if (lower && m.last_cut) w.lines.push("macOS took memory back " + ago(m.last_cut.at) + " because " + cutWhy(m.last_cut.reason) + ". Origami grows back by itself once memory is free again.");
          else if (lower) w.lines.push(explicit ? "macOS was short of memory when the model loaded, so Origami started lower. It grows back to your limit by itself." : "Little memory was free when the model loaded, so Origami started lower. It grows by itself while memory stays free.");
          else if (keeps && !startsAt) w.lines.push("Other apps are using memory, so Origami keeps to " + gb(m.budget_bytes) + " for now" + (m.last_cut ? " (macOS took memory back " + ago(m.last_cut.at) + ")" : "") + (explicit ? ". It tries more by itself, about 1 GB an hour." : ". It takes more by itself as soon as memory is free."));
          else if (cutAgo < 3600) w.lines.push("macOS took memory back " + ago(m.last_cut.at) + " because " + cutWhy(m.last_cut.reason) + ". Origami has grown back since.");
          if (a && !testing) {
            if (!measuredKind && sugg && yours) {
              w.lines.push("macOS took memory back from this limit " + (a.cuts || 0) + " times on several days. About " + gb(sugg) + " is the most this Mac kept.");
              w.use = sugg;
            } else if (measuredKind && a.stale) {
              if (!yours) w.measure = "Measure again";
            } else if (measuredKind && !sugg) {
              w.lines.push("A measurement on " + onDay(a.measured) + " found no limit this Mac kept without taking memory back.");
            // As `SlowedBy.limitNotKept`: a measurement under what Origami holds now is not this Mac's limit.
            } else if (measuredKind && yours && !near(sugg) && !(sugg < may && (m.budget_bytes || 0) >= sugg + 1e9)) {
              w.lines.push("A measurement on " + onDay(a.measured) + " found this Mac keeps " + (sugg > may ? "up to " : "only ") + gb(sugg) + " for Origami without taking memory back.");
              w.use = sugg;
            }
          }
          if (!a && !yours && !testing) w.measure = "Find the best amount";
          return w;
        }
        let tuneBy = null;
        // What a moved dial does to speed here, as a step from much slower (-3) to much faster (+3), judged from this Mac's
        // facts: how often its experts are missed (only misses are skipped by the faster levels), how many experts its memory
        // holds at each setting, and which context tier the setting lands in.
        const WORDS = ["much slower", "slower", "a little slower", "about the same", "a little faster", "faster", "much faster"];
        const clampStep = (x) => Math.max(-3, Math.min(3, Math.round(x)));
        function missShare() {
          const c = status && status.expert_cache;
          if (c && c.hits + c.misses > 5000) return c.misses / (c.hits + c.misses);
          const e = base && base.experts;
          return e && e.total ? Math.max(0, 1 - e.cache_experts / e.total) : 0.5;
        }
        const QUALITY_GAIN = { exact: 0, close: 1, dynamic: 2, fast: 3, fastest: 4 };
        const contextPace = (c) => c.paged ? 0.35 : c.tier <= 8192 ? 1 : c.tier <= 32768 ? 0.89 : c.tier <= 65536 ? 0.73 : c.tier <= 131072 ? 0.63 : 0.6;
        // Much faster or slower means about twice or half the speed.
        function paceStep(ratio) { return ratio >= 1.8 ? 3 : ratio >= 1.25 ? 2 : ratio >= 1.05 ? 1 : ratio > 0.95 ? 0 : ratio > 0.8 ? -1 : ratio > 0.55 ? -2 : -3; }
        function effects() {
          const rows = [], v = current();
          // Each row: what moved, its step, an optional word, and the dial it belongs to.
          if (modelChoice !== null && modelChoice !== modelInitial) rows.push([modelSwitch(), null, "shows once it runs", "model"]);
          if (!initial) return rows;
          const misses = missShare(), weight = misses < 0.05 ? 0 : misses < 0.25 ? 0.5 : 1;
          if (v.quality !== initial.quality) rows.push(["Quality " + LEVELS.find((l) => l[0] === v.quality)[1].toLowerCase(), clampStep((QUALITY_GAIN[v.quality] - QUALITY_GAIN[initial.quality]) * weight), null, "quality"]);
          // Thinking changes how long a reply takes to start, not the speed it writes at.
          if (v.reasoning !== initial.reasoning) {
            const more = effortIndex(v.reasoning) > effortIndex(initial.reasoning);
            rows.push(["Thinking: " + EFFORTS[effortIndex(v.reasoning)][1].toLowerCase(), null, more ? "starts later" : "starts sooner", "reasoning"]);
          }
          if (v.override !== initial.override) rows.push([v.override ? "Always your thinking level" : "Apps choose the thinking level", null, "", "override"]);
          // Without a plan (GLM, DeepSeek) a context's cost here is known once it runs.
          if (!base || !lastPlan) { if (v.context !== initial.context) rows.push(["Context " + fmt.format(v.context / 1024) + "K", null, "shows once it runs", "context"]); return rows; }
          if (v.context !== initial.context) rows.push(["Context " + fmt.format(v.context / 1024) + "K", paceStep(contextPace(lastPlan.context) / contextPace(base.context)), null, "context"]);
          const heldNow = base.experts.cache_experts, heldNext = lastPlan.experts.cache_experts;
          if (v.memory !== initial.memory && heldNow > 0) {
            const r = heldNext / heldNow, step = weight === 0 ? 0 : r >= 2 ? 2 : r >= 1.2 ? 1 : r > 0.83 ? 0 : r > 0.5 ? -1 : -2;
            rows.push([fmt.format(heldNext) + " experts in memory", step, null, "memory"]);
          }
          return rows;
        }
        function showEffects() {
          const rows = planRefused ? [] : effects();
          for (const dial of ["context", "quality", "memory"]) {
            const row = rows.find((r) => r[3] === dial);
            $("e-" + dial).textContent = row && row[1] != null ? "Here: " + (row[1] === 0 ? "about the same as now." : WORDS[row[1] + 3] + " than now.") : "";
          }
          if (!rows.length) { $("overall").textContent = ""; return; }
          const steps = rows.filter((r) => r[1] != null).map((r) => r[1]), total = clampStep(steps.reduce((a, b) => a + b, 0));
          const mixed = steps.some((x) => x > 0) && steps.some((x) => x < 0), thinking = rows.find((r) => r[3] === "reasoning");
          const speed = rows.every((r) => ["reasoning", "override"].includes(r[3])) ? "The same writing speed." : !steps.length ? "Its speed shows once it runs." : mixed && total === 0 ? "Faster in one way, slower in another."
            : total === 0 ? "About the same speed as now." : WORDS[total + 3].replace(/^./, (c) => c.toUpperCase()) + " than now.";
          $("overall").textContent = rows.map((r) => r[0]).join(", ") + ". " + speed + (thinking ? " The answer " + thinking[2] + "." : "");
        }
        function readout(plan) {
          showSpeed(); showEffects();
          showMemory(plan.memory);
          const warn = [];
          if (plan.context.paged) warn.push("The context is kept in a file on disk, which needs about 37 GB free on its drive.");
          (plan.notes || []).slice(0, 1).forEach((n) => warn.push(n.charAt(0).toUpperCase() + n.slice(1) + (/[.!?]$/.test(n) ? "" : ".")));
          $("fits").dataset.state = warn.length ? "warn" : "ok";
          $("fits").textContent = warn.join(" ");
        }
        // What the page lets you do, from Origami's state: one place (`gate`) enables and disables the actions, and marks the
        // one at work. `liveState` is the chip's state; `offline` a status poll that failed; `applying` the control whose
        // request is on its way (a save, a reload, a look again); `reloadBy` the one that started a reload, which turns until
        // the new model runs or fails; `jobPost` a job being started; `measuring` the speed test; `checking` the source being checked.
        let reloading = false, reloadBy = null, reloadAt = 0, reloadSeen = false, liveState = "down", offline = true;
        // Whether Origami's front answers (its jobs do), which stops and starts the model; a one-model server has no Stop.
        let front = false;
        let applying = null, jobPost = null, measuring = false, checking = false, addFits = true;
        // Sampling as saved (`smSaved`: the choice, the dials' values, the override, a setting given at launch) and as the dials show it.
        let smSaved = null, smSeen = null, smValues = {};
        // Access as last read (`v1/lan`), and a restart this page asked for, until Origami listens as saved.
        let access = null, restarting = false, restartSince = 0;
        // The storage map as last read, the item whose move or removal this page started, and a read under way.
        let storageMap = null, storagePath = null, storageLoading = false;
        // A new reload clears the marks an earlier failed one left.
        function reloadStarted(by) {
          reloading = true; reloadBy = by; reloadAt = Date.now(); reloadSeen = false; setupFor = null;
          clearTimeout(timer); timer = setTimeout(refresh, 1000);
          ["apply", "use-model", "notice-retry", "folders-reload", "power"].forEach((id) => failed($(id), false));
        }
        // A control that cannot act now is disabled; `working` gives it its spinner, and a failed try's mark goes. The keyboard
        // focus a disabled control drops comes back to it once it can act again.
        // No silently disabled action: a control held back (not one turning while it works) says why, as its tooltip and in
        // the note next to it (`<id>-why`) when it has one. The reason: the one given, the control's own `data-why`, or
        // what holds the whole page back.
        function hold(el, disabled, working = false, why = "") {
          if (disabled && document.activeElement === el) el.dataset.refocus = "1";
          if (working) el.toggleAttribute("data-failed", false);
          el.disabled = disabled; el.setAttribute("aria-busy", String(working));
          if (working) el.dataset.busy = busyWord(el.textContent);
          if (!disabled && el.dataset.refocus) { delete el.dataset.refocus; if (!el.hidden && document.activeElement === document.body) el.focus(); }
          const reason = disabled && !working ? why || el.getAttribute("data-why") || waitReason() : "";
          if (reason || el.hasAttribute("data-held")) { el.title = reason; el.toggleAttribute("data-held", !!reason); }
          // "Nothing changed" stays a tooltip: only a reason that asks for a step stands under a control in view.
          const note = el.id && document.getElementById(el.id + "-why");
          if (note) note.textContent = reason && !el.hidden && !QUIET.includes(reason) ? reason + "." : "";
        }
        const QUIET = ["Nothing changed", "Nothing to discard"];
        // What holds every action back now ("" when nothing does).
        function waitReason() {
          return offline ? "Not connected to Origami" : running() || jobPost ? "Another job is running" + (job && job.title ? ": " + job.title : "")
            : applying ? "Wait for the current change to finish" : liveState === "stopping" ? "Origami is stopping"
            : reloading || ["loading", "reloading", "unavailable"].includes(liveState) ? "The model is loading" : "";
        }
        // A list's buttons share one note: the first reason one of them is held for.
        function listWhy(note, buttons) {
          const held = [...buttons].find((b) => b.disabled && b.getAttribute("aria-busy") !== "true" && b.title && !QUIET.includes(b.title));
          $(note).textContent = held ? held.title + "." : "";
        }
        const failed = (el, on) => el.toggleAttribute("data-failed", on);
        // Every disabled control says so to assistive technology as well.
        new MutationObserver((list) => list.forEach((m) => m.target.setAttribute("aria-disabled", String(!!m.target.disabled))))
          .observe(document.body, { attributes: true, attributeFilter: ["disabled"], subtree: true });
        function coreGate() {
          // A model loading or reloading takes no dial, switch or test until it runs; with no answer at all nothing acts.
          // Stopped (or stopping), nothing that needs the model acts until Start.
          const halted = liveState === "stopped" || liveState === "stopping";
          const starting = reloading || liveState === "loading" || liveState === "stopping", serving = !starting && (liveState === "ready" || liveState === "busy");
          const by = (id) => applying === id || (reloading && reloadBy === id), jobFor = (kind) => jobPost === kind || (running() && job.kind === kind);
          // The control a moment without an answer takes the keyboard from gets it back when Origami answers again.
          const page = $("page"), at = document.activeElement;
          if (offline && !page.disabled && at && at !== document.body && page.contains(at)) page.refocus = at;
          page.disabled = offline;
          if (!offline && page.refocus) { if (document.activeElement === document.body && !page.refocus.disabled) page.refocus.focus(); page.refocus = null; }
          // Busy on the dials alone: on the whole setup it would hold back the notes its live regions announce meanwhile.
          $("dials").disabled = starting || !!applying; $("dials").setAttribute("aria-busy", String(starting || !!applying));
          hold($("model"), starting || !!applying);
          hold($("use-model"), starting || !!applying, by("use-model"));
          hold($("apply"), !ready || !changed() || starting || !!applying, by("apply"));
          hold($("notice-retry"), !!applying || reloading || liveState === "stopping", by("notice-retry"));
          // Unload (Stop and unload during a reply), Load now once stopped, Try again after a failed start: it turns while the
          // model unloads or loads again (by this page or another).
          const powering = liveState === "stopping" || by("power") || by("notice-retry") && noticeKind === "stopped", starts = halted && liveState !== "stopping" || powering && reloading;
          const powerLabel = starts ? "Load now" : liveState === "failed" ? "Try again" : liveState === "busy" ? "Stop and unload" : "Unload";
          $("power").hidden = offline || !front && !halted;
          hold($("power"), offline || powering || !halted && (reloading || !!applying), powering);
          if ($("power").textContent !== powerLabel) { $("power").textContent = powerLabel; $("power").dataset.starts = String(starts || liveState === "failed"); }
          hold($("folders-reload"), starting || !!applying, by("folders-reload"));
          // Sampling: the dials move only for Custom; a setting the command line gave stays put.
          const smWaits = starting || !!applying || !smSaved || smSaved.launched;
          $("sm-group").disabled = smWaits; $("sm-dials").disabled = smWaits || !$("sm-custom").checked;
          const smWhy = smSaved && smSaved.launched ? "Set by the command that started Origami" : !smSaved ? "The model's word choice is not loaded yet" : "";
          hold($("sm-reset"), smWaits || !$("sm-custom").checked, false, smWhy || (!starting && !applying ? "Only your own choice is reset" : ""));
          hold($("acc-save"), !Object.keys(accessChanges()).length || !!applying || restarting, by("acc-save"), restarting ? "Origami is restarting" : !applying ? "Nothing changed" : "");
          hold($("acc-restart"), !!applying || restarting, by("acc-restart") || restarting);
          // One job at a time: its own button turns while it runs.
          const busyJob = running() || !!jobPost;
          hold($("add-go"), !addFits || busyJob, jobFor("add"), !busyJob ? "Not enough room on that drive: Write it elsewhere…" : "");
          hold($("add-to"), busyJob);
          hold($("add-check"), !!checking, !!checking);
          $("add-info").setAttribute("aria-busy", String(!!checking));
          $("job").setAttribute("aria-busy", String(running()));
          // A move or removal turns the button that started it; while any job runs the others wait.
          const storing = ["move", "remove", "prune"].includes(jobPost) || running() && ["move", "remove", "prune"].includes(job.kind);
          $("model-list").querySelectorAll('button[data-sact="move"], button[data-sact="remove"], button[data-sact="prune"]').forEach((b) => hold(b, busyJob, storing && b.dataset.path === storagePath));
          hold($("storage-refresh"), storageLoading, storageLoading);
          // Folder and drive choices and each saved prompt's Open wait for a job, a start or an Apply too; one saving keeps turning.
          const waits = busyJob || starting || !!applying;
          for (const b of [...$("folders").querySelectorAll("button[data-act]"), ...$("prompts").querySelectorAll("button[data-open], button[data-keep], button[data-forget]")]) if (b.getAttribute("aria-busy") !== "true") hold(b, waits);
          // The hot copy: a family model changes it live; Qwen's is a job, so it waits for one running.
          // A pack's Move… is a job: it waits for one running.
          const xWaits = starting || !!applying || (kind !== "family" && busyJob), panelWaits = xWaits || !!xPost || (!!xOpen && xOpen !== "hot" && busyJob);
          hold($("x-change"), panelWaits, false, xPost ? "Wait for the current change to finish" : "");
          hold($("x-use"), panelWaits, xPost === "use", xPost ? "Wait for the current change to finish" : "");
          $("x-acts").querySelectorAll("button[data-xact]").forEach((b) => b.dataset.xact.startsWith("move:") ? hold(b, xWaits) : hold(b, xWaits || !!xPost || b.hasAttribute("data-blocked"), xPost === b.dataset.xact));
          $("x-unused").querySelectorAll("button[data-xact]").forEach((b) => hold(b, starting || !!applying || !!xPost, xPost === "clear", xPost ? "Wait for the current change to finish" : ""));
          listWhy("x-acts-why", $("x-acts").querySelectorAll("button"));
          // What waits for you: the way to the permission macOS asks for.
          const asks = (noticeKind === "permission" || noticeKind === "found") && !reloading;
          $("notice-settings").toggleAttribute("data-ask", asks && !$("notice-settings").hidden);
          $("notice-retry").toggleAttribute("data-ask", asks && $("notice-settings").hidden);
        }
        async function apply(reload = true, restoreWired = false, modelOnly = false) {
          const w = wiredMemory();
          if (restoreWired && (!w || !w.supported || !w.requires_raise || dirty())) return;
          const body = restoreWired ? { memory_limit: w.configured_budget_bytes == null ? "auto" : memorySetting(w.configured_budget_bytes / GB) } : modelOnly ? { model: modelChoice } : { ...changes(), ...samplingChanges() };
          const by = restoreWired ? "wired-restore" : noModel ? "use-model" : reload ? "apply" : "save", note = $(restoreWired ? "wired-note" : "apply-note");
          if (conflict || !Object.keys(body).length) return;
          if (body.model && modelByJob && Object.keys(body).length > 1 && !(await ask("This also switches the model. " + modelSwitch() + ". Apply both?", "Apply both"))) return;
          const wired = "memory_limit" in body;
          applying = by; gate(); note.textContent = wired ? "Saving the memory limit… If macOS asks, approve the administrator dialog on this Mac." : "Saving…";
          let ok = false;
          try {
            const saved = await post(wired ? "v1/memory/wired" : "v1/config", body, restoreWired ? revision : draftBase || revision), result = await saved.json();
            if (!saved.ok) {
              if (saved.status === 409) { conflict = true; if (result.changes && !restoreWired) review = { changes: result.changes, reload }; }
              throw Error(review ? "" : result.error && result.error.message || "Not saved");
            }
            review = null; revision = result.revision || revision; syncedRevision = null;
            if (dashboard && result.wired_memory) { dashboard.wired_memory = result.wired_memory; showWiredMemory(); }
            rebase(); modelInitial = modelChoice;
            if (smSaved) smSaved = { ...smSaved, custom: $("sm-custom").checked, override: $("sm-override").checked, values: { ...smValues } };
            const shouldReload = reload && (!restoreWired || result.reload_required && liveState !== "stopped");
            if (shouldReload) {
              const response = await post(liveState === "stopped" ? "v1/start" : "v1/reload", {});
              if (!response.ok) throw Error("Saved. Reload when the current operation finishes.");
              reloadStarted(by); base = lastPlan = null; ready = false; smSeen = null;
            }
            ok = true; note.textContent = shouldReload ? "Loading saved settings…" : restoreWired ? "macOS ceiling restored until reboot." : "";
            auxAt = storageAt = 0; await refresh();
          } catch (error) { note.textContent = error.message || "Could not save"; }
          finally { applying = null; failed($(by), !ok); gate(); }
        }
        // A dial given at launch (a flag such as --context 8k, or ORIGAMI_*) would win again after the reload: it stays put.
        function launchedDials(status) {
          const given = (key) => { const at = status && status.settings && status.settings[key]; return !!at && (at.source === "flag" || at.source === "env"); };
          return [["context", "context"], ["quality", "quality"], ["reasoning", "reasoning_effort"], ["memory", "memory_limit"], ["override", "reasoning_override"]]
            .filter(([, key]) => given(key)).map(([id]) => id);
        }
        // A model whose server gives no plan (`v1/plan` refused): context and quality are set from the server's settings, and
        // the expert memory is sized to what this Mac has free when it starts. GLM and DeepSeek have plans: `loadSetup`.
        function familySetup(s) {
          const value = (key) => s.settings[key] ? s.settings[key].value : "";
          const text = value("context"), tokens = parseFloat(text) * (/k$/i.test(text) ? 1024 : 1);
          ready = true; base = null; lastPlan = null; kind = "family"; autoMemory = true;
          $("context").max = String(CONTEXTS.findIndex((x) => x[0] === 262144));
          $("context").value = String(Math.max(0, CONTEXTS.findIndex((x) => x[0] >= tokens)));
          setLevels(s.quality_levels); $("quality").value = String(levelAt(value("quality")));
          launched = launchedDials(s); setReasoning(s);
          $("context").disabled = launched.includes("context");
          $("quality").disabled = launched.includes("quality") || value("allow_fast") === "false";
          $("memory").disabled = $("auto").disabled = true;
          const wired = wiredMemory();
          if (wired && wired.safe_max_budget_bytes > 0) {
            autoMemory = wired.configured_budget_bytes == null; storedMemory = wired.configured_budget_bytes;
            memoryRange(wired.safe_max_budget_bytes, storedMemory || wired.active_budget_bytes || wired.safe_max_budget_bytes);
            $("memory").disabled = $("auto").disabled = launched.includes("memory") || !wired.supported;
          }
          ["context", "quality"].forEach((id) => $("d-" + id).toggleAttribute("data-off", $(id).disabled));
          $("d-memory").toggleAttribute("data-off", $("memory").disabled);
          swap("mem", ""); $("fits").textContent = "";
          reloadedNotes();
          if (reloading) $("model-note").textContent = "";
          reloading = false;
          rebase();
          drawDials(null);
          if (!wired) {
            $("h-memory").textContent = "This model sizes its expert memory to what this Mac has free when it starts.";
          }
          showSpeed(); showEffects(); syncSaved(); showFolders(); gate();
        }
        async function loadSetup(status) {
          const seq = ++setupSeq, started = generation;
          try {
            const response = await api("v1/plan");
            if (seq !== setupSeq || started !== generation) return;
            if (!response.ok) { if (status && status.settings) familySetup(status); else { reloading = false; setupUnavailable(); } return; }
            const plan = await response.json(), s = plan.settings, m = plan.memory;
            if (seq !== setupSeq || started !== generation) return;
            base = plan; lastPlan = plan; ready = true;
            // GLM and DeepSeek; Qwen's affine 4-bit builds; NVFP4 and GGUF experts ("fixed").
            kind = status && status.model && status.model.family && status.model.family !== "qwen" ? "family"
              : status && status.model && !/^affine/.test(status.model.quantization || "affine") ? "fixed" : "qwen";
            const longest = (plan.context && plan.context.limit) || 262144;
            $("context").max = String(Math.max(0, CONTEXTS.filter((x) => x[0] <= longest).length - 1));
            $("context").value = String(Math.min(+$("context").max, Math.max(0, CONTEXTS.findIndex((x) => x[0] >= s.context))));
            setLevels((plan.quality.levels || []).map((l) => l.name)); $("quality").value = String(levelAt(s.quality));
            launched = launchedDials(status); setReasoning(status);
            $("context").disabled = launched.includes("context");
            $("memory").disabled = $("auto").disabled = launched.includes("memory");
            $("quality").disabled = !plan.quality.allowed || launched.includes("quality");
            ["context", "memory"].forEach((id) => $("d-" + id).toggleAttribute("data-off", $(id).disabled));
            $("d-quality").toggleAttribute("data-off", launched.includes("quality"));
            // The host policy supplies the upper bound, even when it exceeds the ceiling in the current model's plan.
            autoMemory = s.memory_limit === "auto"; storedMemory = autoMemory ? null : s.memory_limit;
            memoryRange(wiredMemory() && wiredMemory().safe_max_budget_bytes || m.most_bytes, autoMemory ? m.cap_bytes : s.memory_limit);
            reloadedNotes();
            if (reloading) $("model-note").textContent = "";
            reloading = false;
            rebase();
            drawDials(plan); readout(plan); syncSaved(); showFolders(); gate();
          } catch (error) { if (seq === setupSeq && started === generation) { reloading = false; setupUnavailable(); } }
        }
        // Once a reload is back, the bar that started it says so.
        function reloadedNotes() {
          $("apply-note").textContent = "";
          if (reloading) { $("health-note").textContent = ""; toast("Reloaded with the new settings.", "reload", "ok"); }
        }
        function setupUnavailable(why) {
          ready = true; base = null; initial = null; lastPlan = null;
          ["context", "quality", "reasoning", "memory"].forEach((id) => { $(id).disabled = true; $("d-" + id).toggleAttribute("data-off", true); });
          $("h-context").textContent = why || "This model is set from Terminal (origami config set); another one can be loaded here.";
          swap("mem", ""); showSpeed(); $("fits").textContent = ""; gate();
        }

        // The model menu: the models Origami has, those found on this Mac that it could add, and "Add a model…". The front keeps
        // both lists and each model's state; a failed ask keeps the last lists, and a check or search still running is asked
        // for again in a few seconds (up to 20 times), so entries settle in place instead of coming and going.
        let modelPolls = 0, foundPolls = 0;
        const pending = (state) => state === "checking" || state === "slow";
        async function loadModels(again) {
          if (!again) modelPolls = 0;
          const expected = revision, request = loadModels.request = (loadModels.request || 0) + 1;
          try {
            const response = await api("v1/models?all"), result = response.ok ? await response.json() : null;
            if (expected !== revision || request !== loadModels.request) return;
            // Before any model is added the list holds the built-in default as "missing", with no setting: not a model to load.
            if (result) models = (result.data || []).filter((m) => !m.origami || m.id === m.origami.model && !(m.origami.availability === "missing" && !m.origami.setting));
          } catch (error) {}
          const def = models.find((m) => m.origami && m.origami.default) || models[0];
          const wasInitial = modelInitial;
          modelInitial = dashboard ? dashboard.configured_model : def && def.origami ? def.origami.setting : "";
          if (modelChoice === wasInitial && !conflict) modelChoice = modelInitial;
          if (modelChoice === null || !models.some((m) => (m.origami ? m.origami.setting : m.id) === modelChoice)) modelChoice = modelInitial;
          // The model an add job just added is chosen once a list holds it: the add changes the revision, so the first read can be dropped.
          if (addedNow && models.some((m) => m.origami && m.origami.setting === addedNow)) {
            modelChoice = addedNow; modelByJob = true; addedNow = null;
            $("model-note").textContent = "Added " + modelChoice + "." + (noModel ? "" : " Load model switches to it.");
            redrawDials();
          }
          fillPicker();
          if (status) notice(status);
          if (!found) loadFound(false);
          clearTimeout(loadModels.t);
          if (models.some((m) => m.origami && pending(m.origami.availability)) && modelPolls++ < 20) loadModels.t = setTimeout(() => loadModels(true), 3000);
        }
        async function loadFound(fresh, again) {
          if (!again) foundPolls = 0;
          try {
            const response = await api("v1/models/found" + (fresh ? "?fresh" : ""));
            if (response.ok) { found = await response.json(); fillPicker(); if (status) notice(status); }
          } catch (error) {}
          clearTimeout(loadFound.t);
          if (found && found.searching && foundPolls++ < 20) loadFound.t = setTimeout(() => loadFound(false, true), 3000);
          else if (again) storageAt = 0;  // a storage map read while the search ran is incomplete
        }
        // A model set by its folder shows the folder's name.
        const named = (m) => m.origami && /^[\/~]/.test(m.origami.setting) ? m.origami.setting.replace(/\/+$/, "").split("/").pop() : m.id;
        const settingName = (setting) => { const m = models.find((x) => x.origami && x.origami.setting === setting); return m ? named(m) : setting || "none"; };
        // A model's name in plain words, long and short; two that would read the same keep what tells their ids apart.
        const FAMILIES = { "qwen3.8-flash-next": ["Qwen3.8 Flash Next", "Qwen"], "glm-5.3-flash": ["GLM 5.3 Flash", "GLM"], "deepseek-v4.1-flash": ["DeepSeek V4.1 Flash", "DeepSeek"], nemochonk: ["NemoChonk", "NemoChonk"] };
        const modelOf = (x) => models.find((m) => m.id === x || m.origami && (m.origami.setting === x || m.origami.alias === x));
        const familyOf = (id, family) => FAMILIES[family] ? family : Object.keys(FAMILIES).find((k) => id.toLowerCase().startsWith(k));
        function plainName(id, family) {
          const known = familyOf(id, family);
          if (!known) return [id, id];
          const kind = known === "nemochonk" && /^nemochonk-([a-z]+)/i.exec(id);
          return [FAMILIES[known][0] + (kind ? " " + kind[1][0].toUpperCase() + kind[1].slice(1) : ""), FAMILIES[known][1]];
        }
        function nice(x) {
          const m = modelOf(x), idOf = (m) => m.origami ? named(m) : m.id, id = m ? idOf(m) : String(x || "").replace(/\/+$/, "").split("/").pop(), family = m && m.origami && m.origami.family;
          const [name, short] = plainName(id, family), known = familyOf(id, family), rest = known && id.toLowerCase().startsWith(known) ? id.slice(known.length).replace(/^-/, "") || id : id;
          const twin = (at) => m && known && models.some((o) => o !== m && plainName(idOf(o), o.origami && o.origami.family)[at] === [name, short][at]);
          return { name: name + (twin(0) ? " (" + rest + ")" : ""), short: twin(1) ? twin(0) ? short + " " + rest : name : short, id };
        }
        const modelSwitch = () => "Model: " + (modelInitial ? nice(modelInitial).name : "none") + " → " + nice(modelChoice).name;
        // A model's state, as the front last checked it, in a few words: a drive that sleeps, is unplugged or is not allowed yet
        // is named as such, never taken for a missing model.
        function stateText(state, drive) {
          const d = drive && drive !== "internal drive" ? drive : "drive";
          return { checking: "checking…", slow: d + " slow to answer", not_connected: d + " not connected", no_permission: "needs permission to read " + (d === "drive" ? "it" : d), missing: "not found" }[state] || "";
        }
        function fillPicker() {
          const label = (m) => [nice(m.id).name, m.origami && stateText(m.origami.availability, m.origami.drive), m.origami && m.origami.bytes ? Math.round(m.origami.bytes / 1e9) + " GB" : "",
            m.origami && m.origami.variant_of ? "low-bit experts, replies differ" : m.origami && m.origami.quantization && m.origami.quantization !== "unknown" ? m.origami.quantization : ""].filter(Boolean).join(" · ");
          const extra = (found && found.models) || [];
          // Rewritten only when it changes: a poll that brings nothing new leaves a menu being chosen from (and a screen reader) alone.
          const html = '<optgroup label="Added">' + models.map((m) => '<option value="' + esc(m.origami ? m.origami.setting : m.id) + '">' + esc(label(m)) + "</option>").join("") + "</optgroup>" +
            (extra.length ? '<optgroup label="Found on this Mac">' + extra.map((m) => '<option value="' + esc("found:" + m.path) + '">' + esc([m.name, stateText(m.state, m.drive), Math.round(m.bytes / 1e9) + " GB", m.verdict === "converts" ? "converts once" : ""].filter(Boolean).join(" · ")) + "</option>").join("") + "</optgroup>" : "") +
            '<option value="add">Add a model…</option>';
          if (html !== fillPicker.html) $("model").innerHTML = fillPicker.html = html;
          modelList();
          $("model").value = addSource && $("model").querySelector('option[value="' + CSS.escape("found:" + addSource) + '"]') ? "found:" + addSource : addSource !== null && $("add-row").hidden === false ? "add" : modelChoice || "";
        }
        function closeAdd() { $("add").hidden = true; $("add-open").setAttribute("aria-expanded", "false"); $("add-base-row").hidden = true; $("add-base").value = ""; addSource = null; addTo = null; $("add-info").textContent = ""; $("add-go").hidden = true; $("add-to").hidden = true; }
        // Where a download or conversion is written: the folder chosen with the browser, else the data folder's models folder.
        let addTo = null, addDestination = null, addLossy = null;
        // What adding a model would do, from its headers: run as it is, convert once, or download; and whether there is room.
        async function checkSource(source) {
          addSource = source; addLossy = null; $("add-go").hidden = true; $("add-to").hidden = true; $("add-source").setAttribute("aria-invalid", "false");
          if (!source) { $("add-info").textContent = ""; $("add-base-row").hidden = true; return; }
          if (baseChoices(source) && $("add-base").value) return baseChosen();
          $("add-info").textContent = "Checking…"; checking = source; gate();
          try {
            const response = await api("v1/models/check?" + new URLSearchParams(addTo ? { source, to: addTo } : { source })), c = await response.json();
            if (source !== addSource) return;
            if (!response.ok || c.verdict === "refused") { $("add-info").textContent = ((c.error && c.error.message) || c.reason || "Origami cannot add this.").replace(/([^.])$/, "$1.") +
              ($("add-base-row").hidden ? "" : " If it holds a model's low-bit experts, choose that model under Add as.");
              $("add-source").setAttribute("aria-invalid", "true"); return; }
            const hub = !/^[\/~]/.test(source), converts = c.verdict === "converts";
            const what = hub ? "downloads " + disk(c.bytes) + (converts ? ", then converts once" : "") : converts ? "converts once" + (c.needs_bytes > 1e10 ? ", writing about " + disk(c.needs_bytes - 1e10) : "") : "runs as it is";
            const room = c.needs_bytes > 1e10 ? " to " + (addTo ? addTo + " on " : "") + driveLabel(c.drive) + ", which has " + disk(c.free_bytes) + " free" : "";
            addDestination = c.destination || null; $("add-to").hidden = !(c.needs_bytes > 1e10);
            $("add-info").textContent = c.family + ": " + what + room + "." + (c.lossy ? " " + c.lossy : "") + (c.fits === false ? " Not enough room: it needs " + disk(c.needs_bytes) + ", 10 GB to spare included." : "");
            addLossy = c.lossy || null;
            $("add-go").hidden = false; addFits = c.fits !== false;
            $("add-go").textContent = hub ? "Download and add" : converts ? "Convert and add" : "Add model";
          } catch (error) { if (source === addSource) $("add-info").textContent = "Could not reach Origami."; }
          finally { if (checking === source) { checking = false; gate(); } }
        }

        // What keeps Origami from working, and how to fix it: a drive macOS has not let it read, or a model that did not start.
        let noticeKind = null, noticeMain = false, noticeGone = false, goneFailure = null;
        function notice(s) {
          // Drives macOS has not let Origami read: the model search's, and those of added models refused.
          const storeDrive = ((s.stores || []).find((d) => d.permission) || {}).drive, unreadable = ((found && found.unreadable) || [])
            .concat(models.filter((m) => m.origami && m.origami.availability === "no_permission" && m.origami.drive !== "internal drive").map((m) => m.origami.drive));
          let title = "", text = "";
          noticeKind = null;
          if (s.status === "stopped" || s.status === "stopping") {
            noticeKind = "stopped"; title = s.status === "stopped" ? "Origami is stopped" : "Origami is stopping";
            text = "The model is " + (s.status === "stopped" ? "unloaded" + (s.freed_bytes ? " and about " + gb(s.freed_bytes) + " of memory is back with macOS" : "") : "unloading")
              + ". Apps get “Origami is stopped” until you start it; it stays stopped when the Mac restarts.";
          } else if (s.permission && s.permission.drive) {
            noticeKind = "permission"; title = "Origami can't read " + s.permission.drive + " yet";
            text = "The model is on " + s.permission.drive + ", and macOS asks before an app reads an external drive. Origami starts once you allow it.";
          } else if (storeDrive) {
            noticeKind = "permission"; title = "Origami can't read " + storeDrive + " yet";
            text = "The experts it keeps on " + storeDrive + " are skipped until you allow it, so replies read from the model's drive alone and can be slower.";
          } else if (s.status === "degraded") {
            // The model's own drive went away: its files and copies reopen by themselves once it is back (Reload loads what
            // is there when the model process refuses a different file at the path).
            noticeKind = "degraded"; title = "The model's drive is not answering";
            text = s.degraded ? sentence(s.degraded) : "";
          } else if (s.status === "failed" && /No model (found|at)/.test(s.failure || "")) {
            noticeKind = "missing"; title = "No model yet";
            text = "Add one below: Origami lists what it found on this Mac, and can download one from Hugging Face.";
          } else if (s.status === "failed") {
            const chosen = models.find((m) => m.origami && m.origami.setting === modelInitial), gone = chosen && chosen.origami.availability === "missing" ? chosen : null;
            // Once Locate… has recorded the new place, the failure from the old one no longer says what to do.
            if (gone) goneFailure = s.failure; const located = !gone && chosen && goneFailure && s.failure === goneFailure;
            noticeKind = "failed"; noticeGone = !!gone; title = gone ? named(gone) + " is not where it was" : located ? named(chosen) + " is found again" : "The model did not start";
            text = located ? "Its new location is recorded. Try again loads it from there."
              : (s.failure || s.error || "It stopped while loading.").replace(/^[^ ]+ did not start: /, "") + (gone ? " If it moved, Locate… on its row in Models records where it is now; another model can be loaded there too." : "");
            const limit = dashboard && dashboard.saved_settings && dashboard.saved_settings.memory_limit;
            if (/too little memory/.test(text) && limit && /^\d/.test(limit.value || "")) text = memoryText(text).replace(/\.?$/, ".") + " Your memory limit is " + memoryText(limit.value) + ": raise it, or set it to Automatic, in Settings.";
          } else if (unreadable.length) {
            noticeKind = "found"; title = "Origami can't read " + unreadable[0] + " yet";
            text = "macOS asks before an app reads an external drive. Models there show under Models once you allow it.";
          }
          showFirst(s);
          // What stops Origami is the headline itself (`stageWords`); a drive only the search or a copy wants is a box beside it.
          noticeMain = ["failed", "degraded"].includes(noticeKind) || noticeKind === "permission" && !!(s.permission && s.permission.drive);
          $("notice").hidden = !noticeKind || noticeKind === "missing" || noticeKind === "stopped"; $("notice").dataset.kind = noticeKind || ""; $("notice").toggleAttribute("data-main", noticeMain);
          $("notice-title").hidden = noticeMain;
          if (!noticeKind) return;
          $("notice-title").textContent = title; $("notice-text").textContent = text;
          const asks = noticeKind === "permission" || noticeKind === "found";
          $("notice-steps").hidden = !asks;
          // System Settings opens only from a browser on this Mac.
          $("notice-settings").hidden = !asks || !["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
          $("notice-retry").hidden = ["missing", "failed"].includes(noticeKind); $("notice-setup").hidden = noticeKind !== "failed" || !noticeGone && $("tune").hidden;
          $("notice-setup").textContent = noticeGone ? "Open Models" : "Change the settings";
          $("notice-retry").textContent = noticeKind === "degraded" ? "Load again" : noticeKind === "found" ? "Look again" : "Check again";
        }

        // The job band: progress while running, then its actual outcome until dismissed.
        const duration = (s) => s < 60 ? "under a minute" : s < 3600 ? Math.round(s / 60) + " min" : Math.floor(s / 3600) + " h " + Math.round((s % 3600) / 60) + " min";
        function showJob(j) {
          job = j;
          $("job").hidden = !j;
          if (!j) return live.s && !offline ? live(live.s) : gate();
          const going = j.state === "running", unfinished = ["interrupted", "incomplete"].includes(j.state), pct = j.percent != null ? Math.round(j.percent * 100) : null;
          const stage = /pack$|^converting$/i.test(j.stage) ? "Converting" : j.stage === "Downloading" ? "Downloading" : (j.kind === "tune" ? memoryText(j.stage) : j.stage).replace(/\s+/g, " ").slice(0, 120);
          // A tuning run ends at its time limit, whatever its early percent would predict.
          const left = going && j.kind !== "tune" && j.percent > 0.02 && j.seconds > 20 ? j.seconds * (1 - j.percent) / j.percent : null;
          $("job").dataset.state = j.state;
          $("job-title").textContent = j.title + ({ done: ": done", failed: ": stopped", cancelled: ": cancelled", interrupted: ": interrupted", incomplete: ": incomplete" }[j.state] || "");
          $("job-figure").textContent = going && pct != null ? pct + "%" : "";
          $("job-stage").textContent = going ? stage + " · " + duration(j.seconds) + " so far" + (left ? " · about " + duration(left) + " left" : "")
            : unfinished ? j.message || j.error || stage || "Tuning did not finish. Settings were not changed."
            : j.state === "failed" ? j.error || "It stopped." : j.state === "cancelled" ? (j.kind === "tune" ? (/memory/i.test(j.title || "") ? "Stopped. Nothing was changed." : "Stopped. No setting changed; measurements finished so far are kept, and the next run continues from them.") : j.kind === "move" ? "Stopped. The original is where it was." : "Stopped. Anything half written is removed the next time it runs.")
            : j.message ? j.message : j.kind === "tune" ? memoryText(j.lines[j.lines.length - 1] || "Done.").replace(/[;,]? set it with `[^`]*`/, "")
            : j.kind === "hot-copy" ? "Done." : "Added" + (j.added ? " as " + j.added + (noticeKind === "missing" ? "" : "; it is under Models") : "") + ".";
          $("job-track").hidden = unfinished;
          $("job-fill").style.width = (going ? pct || 0 : unfinished ? 0 : 100) + "%";
          if (unfinished) $("job-track").removeAttribute("aria-valuenow");
          else $("job-track").setAttribute("aria-valuenow", going ? pct || 0 : 100);
          $("job-button").textContent = going ? "Cancel" : "Dismiss";
          // `v1/jobs` keeps the last job until it is dismissed: one that ended before this page loaded (or on another page) only
          // shows its result line, and never chooses a model here.
          if (going) jobLive = jobId(j);
          else if (jobLive === jobId(j)) {
            jobLive = null;
            if (j.kind === "hot-copy") $("experts-note").textContent = "";
            if (j.state === "done") jobDone(j); else if (["move", "remove", "prune"].includes(j.kind)) loadStorage();
          }
          // The header's job text follows this poll's job, not the last one's (a page without its key keeps its own words).
          if (live.s && !offline) live(live.s); else gate();
        }
        async function jobDone(j) {
          if (j.kind === "add") {
            found = null; closeAdd(); addedNow = j.added || null; auxAt = 0; await loadModels();
            redrawDials();
          } else { loadModels(); loadFolders(); }
          loadStorage();
        }

        // The state in a few words, for the header's small crane (docs/dashboard.md lists them); Now says it in full (`stage`).
        const STATE = { ready: "Ready", loading: "Loading", stopping: "Unloading", stopped: "Resting", failed: "Did not start", reload: "Reload needed", job: "Job running", drive: "Drive gone" };
        // The state behind every page: the header's words and mark, what the actions may do (`gate`), and the stage on Now.
        function live(s) {
          live.s = s;
          const current = s.requests && s.requests.current, queue = s.queue || {}, slowed = Array.isArray(s.slowed_by) && s.slowed_by.length > 0;
          let state = s.status === "ready" ? "ready" : s.status === "loading" ? "loading" : "failed", chip, text = "";
          // A reload is seen through once Origami has answered as not ready: until then a ready answer is still the old model.
          if (reloading && s.status !== "ready" && s.status !== "failed") reloadSeen = true;
          if (s.status === "stopping") { state = "stopping"; chip = STATE.stopping; text = "A running reply gets up to " + (s.wait_seconds || 30) + " s to finish."; }
          else if (s.status === "stopped") { state = "stopped"; chip = STATE.stopped; text = s.note || ""; }
          else if (reloading && (!s.pending || reloadBy === "power")) { state = "reloading"; chip = STATE.loading; }
          else if (s.status === "degraded") chip = STATE.drive;
          else if (s.status === "loading") { chip = STATE.loading; text = s.loading ? s.loading.seconds + " s" + (s.loading.line ? " · " + s.loading.line : "") : ""; }
          else if (s.status === "failed" && /No model (found|at)/.test(s.failure || "")) { state = "down"; chip = "No model"; }
          else if (s.status === "failed") chip = STATE.failed;
          else if (s.status === "unavailable") { state = "unavailable"; chip = "Not responding"; }
          else if (current && current.phase === "prefill") { state = "busy"; chip = "Reading, " + readShare(current) + "%"; }
          else if (current && (current.completion_tokens > 0 || current.output_pieces > 0)) { state = "busy"; const v = liveSpeed(current); chip = v ? "Writing, " + one.format(v.tps) + " tokens a second" : "Writing"; }
          else if (current) { state = "busy"; chip = "Starting a reply"; }
          else chip = running() ? STATE.job : dashboard && dashboard.reload_required ? STATE.reload : STATE.ready + (s.model && s.model.name ? ", " + nice(dashboard && dashboard.active_model || s.model.name).short : "");
          if (slowed && s.status !== "degraded") chip = s.slowed_by.some((c) => c.id === "far_slower") ? "Much slower than usual" : "Something slows it down";
          if (queue.queued > 0) text = [text, fmt.format(queue.queued) + (queue.queued === 1 ? " more request waits" : " more requests wait") + " for this one."].filter(Boolean).join(" ");
          // A first run, with no model added yet, is no fault.
          $("chip").dataset.state = slowed || noticeKind && !["stopped", "found"].includes(noticeKind) && !(noticeKind === "missing" && !models.length) ? "warn" : state; $("chip-text").textContent = chip; $("page").dataset.state = state;
          if ($("live-text").textContent !== text) $("live-text").textContent = text;
          liveState = state;
          // What slows Origami down far beyond the usual, each with its fix (`SlowedBy` on the server): most of the time, nothing.
          const slowing = slowed && s.status !== "degraded" ? s.slowed_by.map((c) => "<li><b>" + esc(c.text) + ".</b> " + withCode(c.fix) + "</li>").join("") : "";
          $("slowed-list").hidden = !slowing; swap("slowed-list", slowing);
          stage(); gate();
        }
        const withCode = (text) => esc(text || "").replace(/`([^`]+)`/g, "<code>$1</code>");
        const readShare = (c) => Math.round(100 * (c.completed_prompt_tokens || 0) / Math.max(1, c.prompt_tokens));

        // The speed right now: the tokens written in the last 15 seconds of this reply, from the readings this page took; until
        // it has three seconds of them, the average since the first word (`since`). A new reply starts over.
        let pace = [];
        function liveSpeed(c) {
          const n = c.completion_tokens, t = c.elapsed_s;
          if (!(n >= 1)) return null;
          if (!(t > 0)) return c.decode_tps > 0 && n >= 16 ? { tps: c.decode_tps, since: true } : null;
          const last = pace[pace.length - 1];
          if (last && (t < last[0] || n < last[1])) pace = [];
          if (!pace.length || t > pace[pace.length - 1][0]) pace.push([t, n]);
          while (pace.length > 2 && t - pace[1][0] >= 15) pace.shift();
          const [t0, n0] = pace[0];
          if (t - t0 >= 3 && t - t0 < 60 && n > n0) return { tps: (n - n0) / (t - t0) };
          return c.decode_tps > 0 && n >= 16 ? { tps: c.decode_tps, since: true } : null;
        }
        // The reply the figures on Now belong to: the one being read or written, else the last one for an hour. Everything
        // else (another model, a stopped or silent Origami) has none: an old figure never stands as a current one.
        const LAST_SHOWN = 3600;
        function theReply() {
          const s = live.s;
          if (!s || offline || reloading || s.status !== "ready") return null;
          const c = s.requests && s.requests.current, age = s.report_age_seconds > 10 ? s.report_age_seconds : 0;
          if (c && c.prompt_tokens > 0) {
            const reused = Math.min(c.prompt_tokens, c.reused_tokens || 0), reading = c.phase === "prefill", first = c.ttft_s != null ? c.ttft_s : c.elapsed_s || 0, v = reading ? null : liveSpeed(c);
            return { now: true, reading, age, prompt: c.prompt_tokens, reused, read: Math.max(0, (reading ? c.completed_prompt_tokens || 0 : c.prompt_tokens) - reused), first: reading ? c.elapsed_s || 0 : first,
              written: c.completion_tokens || 0, writing: Math.max(0, (c.elapsed_s || 0) - first), tps: v && v.tps, since: v && v.since, counters: c.phase_counters };
          }
          if (c) return { now: true, starting: true };
          const r = ((s.requests && s.requests.recent) || []).filter((r) => r.prompt_tokens > 0 && r.completion_tokens > 0).slice(-1)[0], ago = r ? (Date.now() - new Date(r.time).getTime()) / 1000 : Infinity;
          if (!(ago < LAST_SHOWN)) return null;
          const reused = Math.min(r.prompt_tokens, r.cached_tokens || 0);
          return { now: false, ago, prompt: r.prompt_tokens, reused, read: r.prompt_tokens - reused, first: r.ttft_s || 0, written: r.completion_tokens, writing: Math.max(0, (r.seconds || 0) - (r.ttft_s || 0)),
            tps: measured(r) ? r.decode_tps : null, readTps: r.prefill_tps, counters: r.phase_counters };
        }
        // What Now says: the big figure, one headline, one sentence with the model's name (which is also the way to another
        // model), and what to do. What keeps Origami from working (`notice`) takes the headline.
        const minutes = (s) => s < 90 ? "a moment ago" : Math.round(s / 60) + " min ago";
        function stageWords() {
          const s = live.s || {}, name = nice(dashboard && (noModel || reloading || s.status === "stopped" ? dashboard.configured_model : dashboard.active_model) || (s.model && s.model.name) || (typeof s.model === "string" ? s.model : "") || modelInitial);
          const w = (h, pre = "", post = "", model = true) => ({ h, pre, post, model: model && !!name.name, name });
          if (offline) return observed ? w("No word from Origami", "Last heard at " + clock(observed) + ". Figures are hidden until it answers again.", "", false)
            : failures ? w("Origami does not answer", "Nothing answers at this address. This page keeps trying.", "", false) : w("Connecting", "", "", false);
          if (bird.open) { const m = memoryWords(s); return w(macGB(s.mac.memory_bytes) + " of memory, unfolded", "The crane is folded from this Mac's memory. " + m.title.replace(/<\/?b>/g, "") + " " + (m.lines[0] || ""), "", false); }
          if (noticeMain) return w($("notice-title").textContent, "", "", false);
          if (noticeKind === "missing") return w(models.some((m) => !(m.origami && m.origami.availability === "missing")) ? "No model is loaded" : "No model yet", "", "", false);
          if (reloading || s.status === "loading") return w("Folding " + (reloading && reloadBy === "use-model" ? nice(modelInitial) : name).short, "The model is being read into memory. Requests wait until it is ready.", "", false);
          if (s.status === "stopping") return w("Unfolding", "", " is being unloaded, and this Mac gets its memory back.");
          if (s.status === "stopped") return w("Resting", "No model is loaded" + (s.freed_bytes ? ", and about " + amount(s.freed_bytes / GB) + " of memory is back with this Mac" : "") + (s.note ? ". Load " : ". Until you load ")
            , s.note ? " when you need it." : " again, apps are told that Origami is stopped.");
          if (s.status === "unavailable") return w("Waiting for an answer", "", " has not answered for a moment. It may be reading a long prompt.");
          const reply = theReply(), usual = s.usual && s.usual.tps;
          if (Array.isArray(s.slowed_by) && s.slowed_by.length) return w(s.slowed_by.some((c) => c.id === "far_slower") ? "Much slower than usual" : "Something slows it down", "", usual ? " usually writes " + one.format(usual) + " tokens a second here." : " is running.");
          if (reply && reply.starting) return w("Starting a reply", "", " has the request.");
          if (reply && reply.now && reply.reading) return w("Reading your prompt", "", " starts writing when it has read it all.");
          if (reply && reply.now) {
            const k = usual && reply.tps && reply.written >= 50 ? reply.tps / usual : 0;
            return w("Writing a reply", "", !k ? " is at work." : k > 1.25 ? ", faster than its usual " + one.format(usual) + "." : k > 0.75 ? ", at its usual speed on this Mac." : ", a little slower than its usual " + one.format(usual) + ".");
          }
          return w("Ready", "", " is loaded and waiting for an app to ask something.");
        }
        function stage() {
          const w = stageWords(), reply = bird.open ? null : theReply(), s = live.s || {}, warn = !offline && Array.isArray(s.slowed_by) && s.slowed_by.length > 0;
          const say = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
          say("stage-h", w.h); say("stage-pre", w.pre); say("stage-post", w.post);
          // With something wrong, the list of causes says more than the sentence.
          $("picker").hidden = !w.model; if (w.model) say("title", w.name.name);
          $("live-text").hidden = offline || bird.open;
          const big = reply && !reply.starting && (reply.reading || reply.tps);
          $("num").hidden = !big; $("stage").classList.toggle("has", !!big); $("stage").classList.toggle("open", bird.open);
          if (big) {
            $("num").className = "num" + (reply.now ? warn ? " warn" : "" : " past");
            const left = reply.reading && reply.read > 0 && reply.first > 2 ? (reply.prompt - reply.reused - reply.read) / (reply.read / reply.first) : 0;
            digits(reply.reading ? Math.round(100 * (reply.reused + reply.read) / reply.prompt) + "%" : one.format(reply.tps));
            say("nu", reply.reading ? "of the prompt read" + (left > 0 ? ", about " + exactly(Math.max(1, left)) + " to go" : "") : !reply.now ? "tokens a second in the last reply, " + minutes(reply.ago)
              : reply.age ? "tokens a second, " + Math.round(reply.age) + " s ago" : reply.since ? "tokens a second in this reply so far" : "tokens a second, right now");
          }
          const can = !offline && !reloading && s.status === "ready" && s.memory && s.memory.footprint_bytes > 0 && s.mac;
          if (!can && bird.open) { bird.open = false; return stage(); }
          $("unfold").hidden = !can; say("unfold", bird.open ? "Fold it back" : "Unfold"); $("unfold").setAttribute("aria-expanded", String(bird.open));
          figures(reply); craneState();
        }
        // The big figure's digits: one that changes folds over.
        function digits(text) {
          const old = digits.shown || "";
          if (old === text) return;
          digits.shown = text;
          $("nv").innerHTML = [...text].map((c, i) => '<i class="' + (old.length === text.length && old[i] !== c ? "f" : "") + '">' + c + "</i>").join("");
        }
        // The three figures of that reply: how much of the prompt was remembered, how fast the rest was read, and how full the
        // context is.
        function figures(r) {
          const box = $("figs"), context = live.s && (live.s.context || live.s.model && live.s.model.context) || 0;
          box.hidden = !r || !!r.starting;
          if (box.hidden) return;
          const fresh = r.prompt - r.reused, used = r.prompt + r.written, share = 100 * used / (context || used), speed = r.readTps > 0 ? r.readTps : r.first > 0 ? r.read / r.first : 0;
          const block = (title, value, unit, bar, note) => "<div><h2>" + title + '</h2><p class="n">' + value + (unit ? "<small>" + unit + "</small>" : "") + "</p><p>" + note + "</p>" + bar + "</div>";
          const timing = [["Reading " + spell(r.first), r.first, PAPER.dusk, PAPER.ink], ["Writing " + spell(r.writing), r.writing, PAPER.lit]];
          const left = r.reading && speed > 0 ? (fresh - r.read) / speed : 0;
          const html = '<p class="when">' + (r.now ? "<b>This reply</b>, " + exactly(r.first + r.writing) + " so far" : "<b>Last reply</b>, finished " + minutes(r.ago)) + "</p>" +
            block("Prompt reused", Math.round(100 * r.reused / r.prompt) + "%", "", strip([["Reused " + fmt.format(r.reused), r.reused, PAPER.pale]].concat(r.reading ? [["Read " + fmt.format(r.read), r.read, PAPER.lit], ["To read " + fmt.format(fresh - r.read), fresh - r.read, PAPER.night, PAPER.ink]]
              : [["New " + fmt.format(fresh), fresh, PAPER.dusk, PAPER.ink]]), "The prompt"), r.reused ? fmt.format(r.reused) + " of " + fmt.format(r.prompt) + " tokens were remembered." : "All " + fmt.format(r.prompt) + " tokens of it are new.") +
            // A short prompt's wait is the start of a reply, not reading: it has no speed.
            (fresh >= 500 ? block("Prompt reading speed", speed > 0 ? fmt.format(speed < 10 ? +speed.toFixed(1) : Math.round(speed)) : "–", "tokens a second", strip(r.reading ? [["Reading " + spell(r.first), r.first, PAPER.lit], ["about " + spell(left) + " to go", left, PAPER.night, PAPER.ink]] : timing, "Time"),
              r.reading ? "New text only; remembered text is not read again." : "The first word came after " + exactly(r.first) + ".")
              : block("First word after", r.reading ? "…" : exactly(r.first), "", strip(timing, "Time"), "Only " + fmt.format(fresh) + " new tokens, too few to time.")) +
            (context ? block("Tokens in context", fmt.format(used), "", strip([["Prompt " + fmt.format(r.prompt), r.prompt, PAPER.pale], ["Reply " + fmt.format(r.written), r.written, PAPER.lit], ["Room for " + fmt.format(Math.max(0, context - used)) + " more", Math.max(0, context - used), PAPER.night, PAPER.ink]], "Context"),
              (share < 1 ? "Under 1" : Math.round(share)) + "% of what the model can keep in mind.") : "");
          if (swap("figs", html)) trim(box);
        }

        // The crane is the state: folded while a model is loaded, a flat sheet without one, folding while it loads. It beats its
        // wings while it writes (letters leave its back) and gathers letters while it reads; unfolded, it is this Mac's memory.
        const bird = { p: 0, from: 0, to: 0, start: 0, ms: 1, open: false, key: "", timer: 0 };
        function birdLook() {
          const c = live.s && live.s.requests && live.s.requests.current, warn = !offline && (noticeKind === "degraded" || live.s && Array.isArray(live.s.slowed_by) && live.s.slowed_by.length > 0);
          const flat = ["stopped", "stopping", "down", "failed"].includes(liveState), loading = ["loading", "reloading"].includes(liveState) && !offline;
          return { tone: offline || flat || liveState === "unavailable" ? "rest" : warn ? "warn" : "paper", to: flat || bird.open ? 0 : 1, loading, fly: offline || liveState !== "busy" || bird.open ? 0 : c && c.phase === "prefill" ? -1 : 1 };
        }
        function craneState() {
          const look = birdLook(), key = JSON.stringify(look);
          if (key === bird.key) return;
          const was = bird.look; bird.key = key; bird.look = look;
          if (look.loading && !(was && was.loading)) { bird.p = 0; fold(1, 5200); }
          else if (look.to !== bird.to || was && was.loading) fold(look.to, was ? 700 : 1400);
          else craneTick();
        }
        function fold(to, ms) { bird.from = bird.p; bird.to = to; bird.start = performance.now(); bird.ms = reduced.matches ? 1 : ms; craneTick(); }
        function craneTick() {
          clearTimeout(bird.timer);
          if (document.hidden || workspace !== "run") return;
          const now = performance.now(), k = Math.min(1, (now - bird.start) / bird.ms), look = bird.look || birdLook(), move = !reduced.matches;
          bird.p = bird.from + (bird.to - bird.from) * k;
          const sheet = bird.open && k >= 1;
          if (sheet !== !$("memwrap").hidden) { $("memwrap").hidden = !sheet; $("crane").hidden = sheet; if (sheet) { memorySheet.since = now; memorySheet(); } }
          if (sheet) return;
          const fly = move && bird.p > 0.98 ? look.fly : 0, r = theReply();
          drawCrane($("crane"), { p: bird.p, flap: fly > 0 ? (1 - Math.cos(now / 420)) / 2 : 0, tone: look.tone, scan: move && (look.loading || fly < 0) ? now % 2600 / 2600 : null, fly, speed: r && r.tps || 1 });
          if (look.loading && k >= 1 && move) { bird.p = 0; bird.from = 0; bird.start = now + 300; }
          if (k < 1 || fly || look.loading && move) bird.timer = setTimeout(craneTick, k < 1 ? 33 : 66);
        }
        $("crane").addEventListener("pointermove", (event) => { const at = $("crane").getBoundingClientRect(); pointer = [event.clientX - at.left, event.clientY - at.top]; if (!bird.look || !bird.look.fly) craneTick(); });
        $("crane").addEventListener("pointerleave", () => { pointer = null; craneTick(); });
        function unfold() {
          if ($("unfold").hidden) return;
          bird.open = !bird.open;
          if (!bird.open) { $("memwrap").hidden = true; $("crane").hidden = false; bird.p = 0; }
          stage(); showNow(status); fold(bird.open ? 0 : 1, 650);
        }
        ["unfold", "crane", "memwrap"].forEach((id) => $(id).addEventListener("click", unfold));
        // This Mac's memory as a sheet: what Origami holds by kind, what is free, and the rest.
        function memoryPieces(s) {
          const m = s.memory, ram = s.mac.memory_bytes, use = m.footprint_bytes, owners = Object.entries(m.owners || {}), sum = (re) => owners.reduce((n, [k, v]) => n + (re.test(k) ? v : 0), 0);
          const parts = Math.min(use, sum(/^(family-experts|expert-slabs)$/)), always = Math.min(use - parts, sum(/dense|fixed|weights/)), free = Math.max(0, Math.min(ram - use, m.available_bytes || 0));
          return [{ kind: "other", name: "macOS and apps", bytes: ram - use - free, fill: "#1a2420" }, { kind: "model", name: "Parts of the model", short: "Model parts", bytes: parts, fill: PAPER.pale, dark: true },
            { kind: "model", name: "Always loaded", bytes: always, fill: PAPER.mid, dark: true }, { kind: "free", name: "Free", bytes: free }, { kind: "chat", name: "Working space", bytes: use - parts - always, fill: PAPER.dusk }]
            .map((p) => ({ ...p, gb: p.bytes / GB })).filter((p) => p.gb >= 0.05);
        }
        function memorySheet() {
          if ($("memwrap").hidden || !status || !status.memory) return;
          const box = $("memsheet"), pieces = memoryPieces(status), age = performance.now() - memorySheet.since, label = "This Mac's memory: " + pieces.map((p) => p.name + " " + amount(p.gb)).join(", ");
          if (!box.querySelector("canvas")) box.innerHTML = sheetBox(label);
          const drawn = paintSheet(box, sheetOf(pieces, box.clientWidth || 400), () => "", (i) => reduced.matches ? 1 : ease((age - i * 60) / 480));
          if (drawn) box.style.paddingBottom = drawn.rows ? drawn.rows * 20 + 16 + "px" : "";
          if (age < 1000 && !reduced.matches) requestAnimationFrame(memorySheet);
        }
        // Beside the unfolded sheet: where the replies read the model from, and what sets the speed, as calm facts.
        function showWhy(s) {
          const open = bird.open && s && s.status === "ready", r = theReply(), c = r && r.counters || {}, from = s && s.experts_from || {}, look = +c.decode_expert_lookups || 0;
          $("why").hidden = !open; $("why").classList.toggle("open", !!open);
          if (!open) return;
          let split = from.split && from.split.reads ? [from.split.memory, from.split.hot_copy || 0, from.split.model_drive] : null, title = "Where Origami read the model from since it loaded";
          if (look > 500) {
            const memory = Math.min(1, (+c.decode_expert_hits || 0) / look), copy = +c.decode_expert_copy_bytes || 0, drive = +c.decode_expert_model_bytes || 0, rest = copy + drive ? (1 - memory) * copy / (copy + drive) : 0;
            split = [memory, rest, 1 - memory - rest]; title = r.now ? "Where this reply reads the model from" : "Where the last reply read the model from";
          }
          const notes = (s.speed_notes || []).slice(0, 2), m = models.find((x) => x.origami && x.origami.running), bytes = m && m.origami.bytes, held = s.memory.footprint_bytes, name = nice(dashboard && dashboard.active_model || s.model && s.model.name).short;
          const drive = m && m.origami.drive ? place(m.origami.drive) : "the drive";
          const words = notes.length ? notes.map((n) => "<p>" + esc(n.text) + ". " + withCode(n.fix) + "</p>").join("") : bytes > held ? "<p>" + esc(name) + " is " + amount(bytes / 1e9) + " and memory holds " + amount(held / GB) + " of it, so part of each reply is spent waiting for " + esc(drive === "This Mac" ? "this Mac's drive" : drive) + ". This is normal for this model on this Mac.</p>" : "<p>All of the model is in memory, so replies never wait for a drive.</p>";
          if (swap("why", (split ? "<div><h2>" + title + "</h2>" + strip([["Memory " + pct(split[0]), split[0], PAPER.pale], ["Hot copy " + pct(split[1]), split[1], PAPER.mid], ["Drive " + pct(split[2]), split[2], PAPER.shade, PAPER.ink]], title) + "</div>" : "") +
            "<div><h2>What sets the speed</h2>" + words + "</div>")) trim($("why"));
        }

        // The API's base URL as apps need it: this page's own, also behind a proxy path.
        // On this Mac the page is at 127.0.0.1; once Origami listens on the network, the address it reports reaches it from anywhere.
        const lanPage = () => local() && access && access.listening === "lan" && (access.urls || [])[0];
        const v1Base = () => (lanPage() ? access.urls[0].replace(/#.*$/, "") : location.origin + location.pathname).replace(/\/?(dashboard)?$/, "/v1");

        // The replies of a day (`v1/replies`), as points of light; a server without them gives the last ones of the running model.
        let day = null, dayAsked = null, dayPick = -1, dayHover = -1, dayDrawn = null, dotsLaid = null, dotsBorn = 0, dayMark = "";
        // When a finished request ended: its row has when it began and how long it took.
        const finishedAt = (r) => +new Date(r.time) + 1000 * (r.seconds || 0);
        async function loadReplies(which = dayAsked) {
          const seq = loadReplies.seq = (loadReplies.seq || 0) + 1;
          let next = null;
          try { const response = await api("v1/replies" + (which ? "?" + new URLSearchParams({ day: which }) : "")); if (response.ok) next = await response.json(); } catch (error) { return; }
          if (seq !== loadReplies.seq) return;
          if (!next || !Array.isArray(next.replies)) {
            const recent = ((status && status.requests && status.requests.recent) || []).filter((r) => r.completion_tokens > 0);
            next = { fallback: true, today: true, replies: recent.map((r) => ({ time: new Date(finishedAt(r)).toISOString(), model: dashboard && dashboard.active_model || "", level: r.mode, prompt: r.prompt_tokens, cached: r.cached_tokens || 0, written: r.completion_tokens,
              tps: measured(r) ? r.decode_tps : null, read_s: r.ttft_s || 0, write_s: Math.max(0, (r.seconds || 0) - (r.ttft_s || 0)), seconds: r.seconds, finish: r.finish })) };
          }
          const more = !day || day.day !== next.day, last = dayPick === (day ? day.replies.length - 1 : -1);
          day = next; dayAsked = which;
          if (more || last || dayPick >= day.replies.length) dayPick = day.replies.length - 1;
          if (more) dotsBorn = performance.now() + 150;
          showDay();
        }
        const usualOf = (r) => ((day && day.usual || []).find((u) => u.model === r.model && u.level === r.level) || {}).tps || 0;
        function showDay() {
          const list = day ? day.replies : [], n = list.length, date = day && day.day ? new Date(day.day + "T12:00:00") : new Date(), when = date.getDate() + " " + date.toLocaleDateString("en-GB", { month: "long" });
          const never = !n && !dayAsked;
          $("day").hidden = never || !day; showEmpty(never && !!day);
          if (!n && never) return;
          $("day-title").textContent = (n ? fmt.format(n) + (n === 1 ? " reply" : " replies") : "No replies") + (day.fallback ? " since it loaded" : day.today ? " today" : " on " + when);
          $("dots-scroll").hidden = $("one").hidden = !n;
          $("day-back").hidden = !!day.fallback; $("day-next").hidden = !!day.fallback || day.today;
          if (!n) return;
          const runs = [];
          list.forEach((r, i) => { const u = usualOf(r), run = runs[runs.length - 1]; if (run && run.model === r.model && run[2] === u) run[1] = i; else runs.push(Object.assign([i, i, u, nice(r.model).short], { model: r.model })); });
          dotsLaid = dotsLayout(list.map((r) => { const t = new Date(r.time); return { at: t.getHours() * 60 + t.getMinutes(), clock: clock(r.time), tps: r.tps, written: r.written }; }), runs);
          $("dots").style.minWidth = Math.min(4000, Math.max(n > 12 ? 720 : 320, dotsWidth(dotsLaid))) + "px";
          $("dots").setAttribute("aria-label", "The " + n + " replies of " + when + " by time of day and speed in tokens a second. The left and right arrow keys go through them.");
          if (showDay.day !== day.day) { showDay.day = day.day; $("dots-scroll").scrollLeft = 1e6; }
          showOne(); dotsDraw();
        }
        function dotsDraw() {
          clearTimeout(dotsDraw.timer);
          if (!dotsLaid || workspace !== "run" || $("day").hidden) return;
          const age = reduced.matches ? 9 : (performance.now() - dotsBorn) / 1000;
          dayDrawn = drawDots($("dots"), dotsLaid, { pick: dayPick, hover: dayHover, age });
          if (age < 1.9) dotsDraw.timer = setTimeout(dotsDraw, 16);
        }
        // The chosen reply in words. Only one far slower than usual gets a reason (`slowReason`), while its timings are at hand.
        function showOne() {
          const r = day && day.replies[dayPick];
          if (!r) { swap("one", ""); return; }
          const usual = usualOf(r), q = usual && r.tps ? r.tps / usual : 0, kept = r.prompt ? r.cached / r.prompt : 0, name = nice(r.model).short, level = r.level && r.level !== "exact" ? LEVEL_LABELS[r.level] || r.level : "";
          const pace = !r.tps ? "Too short to time" : !q ? "" : q < 0.5 ? "far slower than usual" : q < 0.8 ? "slower than usual" : q > 1.25 ? "faster than usual" : "usual for " + name;
          const full = ((status && status.requests && status.requests.recent) || []).find((x) => Math.abs(finishedAt(x) - new Date(r.time)) < 3000 && x.completion_tokens === r.written), reason = full && q && q < 0.5 ? slowReason(full, status) : "nothing unusual";
          const read = r.read_s || 0, write = r.write_s || 0, end = endings[r.finish] && r.finish !== "tool_calls" ? " It " + endings[r.finish].replace(/^cancelled/, "was cancelled").replace(/^interrupted/, "was interrupted") + "." : full && full.gpu_retries ? " It was started again after macOS needed the GPU." : "";
          if (swap("one", "<p><b>" + clock(r.time) + ", " + fmt.format(r.written || 0) + " tokens" + (r.tps ? " at " + one.format(r.tps) + " a second" : "") + "</b>" + (pace ? (r.tps ? ", " : ". ") + esc(pace) : "") + ". " +
            (r.prompt < 200 ? "It answered a short question" : "The prompt was " + fmt.format(r.prompt || 0) + " tokens, " + (kept > 0.98 ? "nearly all remembered" : kept > 0.05 ? Math.round(kept * 100) + "% remembered" : "none of it remembered")) + "." + end +
            (reason !== "nothing unusual" ? " " + esc(reason.replace(/^slower than usual: /, "").replace(/^./, (c) => c.toUpperCase())) + "." : "") + '<small>' + esc([nice(r.model).name, level, r.effort && r.effort !== "none" ? r.effort + " thinking" : ""].filter(Boolean).join(", ")) + "</small></p>" +
            strip([["Reading " + spell(read), read, PAPER.dusk, PAPER.ink], ["Writing " + spell(write), write, PAPER.lit]], "Time"))) trim($("one"));
        }
        // Before the first reply: the two things an app needs.
        function showEmpty(on) {
          $("recent").hidden = !on;
          if (!on) return;
          const line = (name, value) => '<div class="cp"><span>' + name + "</span><code>" + esc(value) + '</code><button type="button" class="link sm" data-key="copy:' + name + '" data-copy-text="' + esc(value) + '" aria-label="Copy the ' + name.toLowerCase() + '">Copy</button></div>';
          swap("recent", "<h2>No replies yet</h2><p>Give any app that lets you add your own model these two, and its replies show here.</p>" + line("Address", v1Base()) + line("Model", "origami"));
        }
        $("recent").addEventListener("click", (event) => copyClick(event));
        async function copyClick(event) {
          const b = event.target.closest && event.target.closest("button[data-copy-text]");
          if (!b) return false;
          try { await navigator.clipboard.writeText(b.dataset.copyText); toast("Copied " + b.dataset.copyText, "copy"); }
          catch (error) { toast("Copy it by hand: " + b.dataset.copyText, "copy", "info"); }
          return true;
        }
        const dotAt = (event) => { const at = $("dots").getBoundingClientRect(); return dayDrawn ? dayDrawn.at(event.clientX - at.left, event.clientY - at.top) : -1; };
        const pickReply = (i) => { if (i < 0) return; dayPick = i; showOne(); dotsDraw(); };
        $("dots").addEventListener("click", (event) => pickReply(dotAt(event)));
        $("dots").addEventListener("pointermove", (event) => { const i = dotAt(event); if (i !== dayHover) { dayHover = i; dotsDraw(); } });
        $("dots").addEventListener("pointerleave", () => { dayHover = -1; dotsDraw(); });
        $("dots").addEventListener("keydown", (event) => { const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key]; if (step && day) { event.preventDefault(); pickReply(Math.max(0, Math.min(day.replies.length - 1, dayPick + step))); } });
        $("dots-scroll").addEventListener("scroll", () => dotsDraw());
        const dayMove = (by) => { const d = new Date((day && day.day || new Date().toISOString().slice(0, 10)) + "T12:00:00"); d.setDate(d.getDate() + by); loadReplies([d.getFullYear(), String(d.getMonth() + 1).padStart(2, "0"), String(d.getDate()).padStart(2, "0")].join("-")); };
        $("day-back").addEventListener("click", () => dayMove(-1));
        $("day-next").addEventListener("click", () => dayMove(1));

        // Now, after each reading: the stage is `live`'s; here what lies under it. The day's replies are read again when one
        // ends, and once a minute.
        function showNow(s) {
          if (!s) return;
          showWhy(s); if (bird.open) memorySheet();
          const recent = (s.requests && s.requests.recent) || [], mark = (recent.length ? recent[recent.length - 1].time : "") + "|" + (dashboard && dashboard.active_model || "") + "|" + Math.floor(Date.now() / 60000);
          if (mark !== dayMark && workspace === "run") { dayMark = mark; if (!dayAsked || !day || day.today) loadReplies(day && day.today ? null : dayAsked); }
        }
        // Saved prompts, a model at a time: the loaded one's entry by entry (kept ones as folded notes, the others below, each
        // with a corner to fold to keep it), the other models' as totals from the storage map.
        let savedOf = null, savedAll = false;
        const promptName = (e) => e.name || (e.kind === "system" ? "Instructions, unnamed" : "Conversation, unnamed");
        const small = (bytes) => bytes < 1e9 ? Math.max(1, Math.round(bytes / 1e6)) + " MB" : one.format(bytes / 1e9) + " GB";
        function savedModels(s) {
          const cache = s && s.status === "ready" && s.prompt_cache, active = cache && dashboard && dashboard.active_model || cache && s.model && s.model.name || null, out = new Map();
          if (active) out.set(active, { model: active, bytes: (cache.entries || []).reduce((n, e) => n + (e.bytes || 0), 0), count: (cache.entries || []).length, entries: cache.entries || [] });
          for (const b of (storageMap && storageMap.saved_prompts) || []) {
            if (b.state === "unusable" || !b.model) continue;
            const known = out.get(b.model) || { model: b.model, owner: b.owner, bytes: 0, count: 0, kept: 0, unchecked: true };
            if (known.entries) { if (b.state === "in_use") known.bytes = Math.max(known.bytes, b.bytes); } else { known.bytes += b.bytes; known.count += b.conversations; known.kept += b.kept.length; known.unchecked = known.unchecked && !!b.unchecked; }
            out.set(b.model, known);
          }
          return [...out.values()];
        }
        function prompts(s) {
          const list = savedModels(s), who = list.find((m) => m.model === savedOf) || list[0], dead = ((storageMap && storageMap.saved_prompts) || []).filter((b) => b.state === "unusable");
          $("prompt-models").hidden = list.length < 2;
          swap("prompt-models", list.map((m) => '<button type="button" role="radio" aria-checked="' + (m === who) + '" tabindex="' + (m === who ? 0 : -1) + '" data-saved="' + esc(m.model) + '" data-key="saved:' + esc(m.model) + '"><span>' + esc(m.owner || nice(m.model).short) + ", " + small(m.bytes) + "</span></button>").join(""));
          const button = (act, e, label) => '<button type="button" class="link sm" data-' + act + '="' + esc(e.id) + '" data-key="' + act + ":" + esc(e.id) + '" aria-label="' + esc(label + " " + promptName(e) + ", " + fmt.format(e.tokens) + " tokens") + '">' + label + "</button>";
          const used = (e) => "used " + ago(e.last_used) + (e.restores ? ", brought back " + fmt.format(e.restores) + (e.restores === 1 ? " time" : " times") : "");
          let html;
          if (!who) html = '<p class="empty">Nothing yet. An app\'s instructions are kept here after its first reply, so the next chat starts at once; recent conversations are kept for the next message.</p>';
          else if (!who.entries) html = "<p>" + fmt.format(who.count) + (who.count === 1 ? " prompt" : " prompts") + (who.kept ? ", " + fmt.format(who.kept) + " of them named or kept" : "") + "." + (who.unchecked ? " This version of Origami has not used them yet: it checks them when the model next loads." : "") + " Only the loaded model's prompts can be opened one by one.</p>" +
            (modelOf(who.model) ? '<div class="acts2"><button type="button" class="btn sm" data-mload="' + esc(modelOf(who.model).origami.setting || who.model) + '">Load ' + esc(nice(who.model).name) + "</button></div>" : "");
          else {
            const all = who.entries.slice().sort((a, b) => (b.kind === "system") - (a.kind === "system") || new Date(b.last_used) - new Date(a.last_used)), kept = all.filter((e) => e.pinned), passing = all.filter((e) => !e.pinned);
            const most = Math.max(1, ...all.map((e) => e.tokens)), shown = savedAll ? passing : passing.slice(0, 8);
            html = !all.length ? '<p class="empty">Nothing yet for ' + esc(nice(who.model).name) + ".</p>" : (kept.length ? "<h3>Kept, " + kept.length + '</h3><div class="notes">' + kept.map((e) => '<article class="paper-note on"><h4>' + esc(promptName(e)) + "</h4><p>" + fmt.format(e.tokens) + " tokens, " + small(e.bytes) + "<br>" + esc(used(e).replace(/^u/, "U")) +
              '</p><div class="acts2">' + (e.id ? button("open", e, "Open") + button("keep", e, "Stop keeping") + button("forget", e, "Forget…") : "") + "</div></article>").join("") + "</div>" : "") +
              (passing.length ? "<h3>Passing through, " + passing.length + '</h3><div class="saves">' + shown.map((e) => '<div class="save">' + (e.id ? '<button type="button" class="corner" data-keep="' + esc(e.id) + '" data-key="corner:' + esc(e.id) + '" aria-label="' + esc("Keep " + promptName(e)) + '" title="Fold the corner to keep it"></button>' : "<i></i>") +
                "<span>" + esc(promptName(e)) + "<small>" + fmt.format(e.tokens) + " tokens, " + esc(used(e)) + '</small></span><span class="bar" style="width:' + Math.max(3, 100 * e.tokens / most) + '%"></span><span class="gb">' + small(e.bytes) + '</span><span class="acts2">' +
                (e.id ? button("keep", e, "Keep") + button("open", e, "Open") + button("forget", e, "Forget…") : "") + "</span></div>").join("") + "</div>" +
                (passing.length > 8 ? '<button type="button" class="link" data-saved-all="1" data-key="saved-all">' + (savedAll ? "Show fewer" : "Show " + (passing.length - 8) + " more") + "</button>" : "") : "");
          }
          if (dead.length) html += '<p class="fine">' + small(dead.reduce((n, b) => n + b.bytes, 0)) + ' of older ones no longer fit any model here. <button type="button" class="link sm" data-sact="prune" data-path="" data-key="prune">Remove them…</button></p>';
          if (swap("prompts", html)) gate();
        }
        $("prompt-models").addEventListener("click", (event) => { const b = event.target.closest && event.target.closest("[data-saved]"); if (b) { savedOf = b.dataset.saved; savedAll = false; prompts(status); } });
        async function promptChange(method, id, body, said) {
          const note = $("prompt-note");
          try {
            const response = await api("v1/prompts/" + encodeURIComponent(id), { method, ...(body ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}) });
            const result = await response.json().catch(() => ({}));
            note.textContent = response.ok ? said : (result.error && result.error.message) || "Not done.";
            if (response.ok) { storageAt = 0; await refresh(); }
          } catch (error) { note.textContent = "Could not reach Origami."; }
        }
        // The hot copy, in its model's detail under Models: where the loaded model is read from (`experts_from`), and the choice
        // of the copy's drive, folder and size (`x-change`), which works for a model that is not loaded too (`v1/hot-copy/usage`).
        // Each state in words.
        const STATES = { reading: "Reading", not_read: "Not read", ready: "Ready", building: "Being written", paused: "Waits while the model reads", learning: "Written after the first reply", off: "Off",
          not_needed: "Not needed", not_possible: "Not possible here", not_connected: "Not connected", not_allowed: "Not allowed", failed: "Could not be written", not_built: "Not written yet", not_known: "Not known" };
        const place = (drive) => !drive || drive === "internal drive" ? "This Mac" : drive;
        const gbs = (bytes) => (bytes >= 1e10 ? fmt.format(Math.round(bytes / 1e9)) : one.format(bytes / 1e9)) + " GB";
        const soon = (s) => s < 60 ? Math.max(5, Math.round(s / 5) * 5) + " s" : duration(s);
        const pct = (x) => Math.round(100 * (x || 0)) + "%";
        // A path, escaped, that wraps after its slashes rather than inside a folder's name; words with `commands` set as such.
        const wpath = (p) => esc(p).replace(/\//g, "/<wbr>");
        // `xFrom`, `xHot`: the loaded model's sources and its hot copy; `xPost`: the action on its way; `xOpen` with `xModel`: whose
        // place and size are being chosen; `xUsage`: the copies of models that are not loaded, as last read.
        let xFrom = null, xHot = null, xPost = null, xOpen = false, xModel = null, xUsage = {}, xCleared = [];
        // The choice: a drive (its path), a folder of one's own, and a size ("auto", "off", or "40GB" with its bytes in `xCap`).
        let xDrive = null, xFolder = null, xSize = null, xCap = null;
        const xLoaded = () => { const m = loadedModel(); return m ? m.id : (status && status.model && status.model.name) || null; };
        const xPanel = () => !xOpen ? null : xModel === xLoaded() ? xHot : xUsage[xModel] || null;
        // A copy's counted uses, when there are any to draw.
        const xPop = (row) => row && row.popularity && row.popularity.counted_uses > 0 && row.popularity.bytes > 0 ? row.popularity : null;
        // "Is it faster?": the median writing speed of recent replies the hot copy served reads to against those it did not, only
        // with three replies or more on each side.
        const median = (a) => { const b = a.slice().sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
        function hotSpeed(s) {
          const done = ((s.requests && s.requests.recent) || []).filter((r) => measured(r) && typeof r.hot_copy === "boolean");
          const on = done.filter((r) => r.hot_copy).map((r) => r.decode_tps), off = done.filter((r) => !r.hot_copy).map((r) => r.decode_tps);
          return on.length < 3 || off.length < 3 ? "" : "Writing with the hot copy: " + one.format(median(on)) + " tokens a second (median of " + on.length + " replies), "
            + one.format(median(off)) + " without it (" + off.length + " replies).";
        }
        // One place the experts are read from, in a sentence and, while a copy is written, how far it is.
        function sourceLine(r) {
          const p = r.progress, writing = (r.state === "building" || r.state === "paused") && p && p.total_bytes, done = writing ? Math.round(100 * p.done_bytes / p.total_bytes) : 0;
          const what = r.role === "hot" ? "Hot copy" + ((r.place || 0) > 0 ? " " + (r.place + 1) : "") : r.role === "pack" ? "All experts, " + (r.bits || "") + "-bit" : r.role === "more" ? "More of the most used" : "The model";
          const state = (STATES[r.state] || r.state) + (r.state === "ready" && r.records ? ", " + fmt.format(r.records) + " experts" : "") + (writing ? ", " + gbs(p.done_bytes).replace(" GB", "") + " of " + gbs(p.total_bytes) + (r.state === "building" && p.seconds_left != null ? ", about " + soon(p.seconds_left) + " left" : "") : "");
          const worn = r.since_rewrite && (r.since_rewrite.due || r.since_rewrite.high) ? r.since_rewrite.text || "" : "";
          const notes = [r.detail || worn, r.backlog_records > 0 ? fmt.format(r.backlog_records) + " experts wait for their turn to be copied in." : ""].filter(Boolean);
          return "<p><b>" + esc(what) + "</b>, on " + esc(place(r.drive)) + ". " + esc(state) + "." + (writing ? '<span class="job-track" role="progressbar" aria-label="Hot copy written" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + done + '"><span style="width:' + done + '%"></span></span>' : "") +
            (notes.length ? "<small>" + notes.map(withCode).join(" ") + (r.state === "not_allowed" ? ' <a href="#notice" data-go="run">How to allow it</a>' : "") + "</small>" : "") + "</p>";
        }
        const hundredths = (memory, copy) => { const m = Math.round(memory), c = Math.round(copy); return [m, c, Math.max(0, 100 - m - c)]; };
        const readStrip = (memory, copy, drive) => strip([["Memory " + Math.round(memory), memory, PAPER.pale], ["Hot copy " + Math.round(copy), copy, PAPER.lit], ["Drive " + hundredths(memory, copy)[2], drive, PAPER.shade, PAPER.ink]], "Of 100 reads");
        function expertsCard(s) {
          const from = !noModel && s && s.experts_from;
          if (!from || !(from.sources || []).length) { xFrom = xHot = null; $("x-now").hidden = true; modelList(); showChange(); return; }
          xFrom = from; const sources = from.sources, hot = xHot = sources.find((r) => r.role === "hot") || null, sp = from.split || {}, name = s.model && s.model.name || "this model";
          $("x-now").hidden = false;
          swap("x-sources", (sp.reads ? "<h3>Of 100 reads since it was loaded</h3>" + readStrip(100 * (sp.memory || 0), 100 * (sp.hot_copy || 0), 100 * (sp.model_drive || 0)) : "") + sources.map(sourceLine).join(""));
          $("x-said").textContent = sp.reads ? "" : "No replies yet.";
          $("x-speed").textContent = hot ? hotSpeed(s) : "";
          // Settings saved that do nothing for this model, each named, with one Clear.
          const unused = (from.unused_settings || []).filter((u) => !xCleared.includes(u.key));
          swap("x-unused", unused.length ? "Not used by " + esc(name) + ": " + unused.map((u) => esc(u.label) + " (" + esc(u.why) + ")").join("; ") + ' <button type="button" class="link sm" data-xact="clear">Clear</button>' : from.no_hot_copy ? esc(from.no_hot_copy) : "");
          // The actions, only where they apply: Build now (which waits for a first reply, and says so), Turn on, a drive that has
          // room when the copy cannot be where it is, and for Qwen a further copy on each drive with room that holds none yet.
          const acts = [];
          if (hot && (["learning", "failed", "not_built"].includes(hot.state) || hot.state === "ready" && hot.topup_bytes > 0)) acts.push(["build", "Build now", hot.can_build ? "" : ' data-why="Available after the first reply" data-blocked']);
          if (hot && hot.state === "off") acts.push(["on", "Turn on", ""]);
          if (hot && hot.state === "not_possible" && /share/.test(hot.detail || ""))
            (hot.choices || []).filter((c) => c.status === "has room").forEach((c) => acts.push(["put:" + c.path, "Put it on " + place(c.drive), ""]));
          const packed = sources.some((r) => r.role === "pack");
          (from.copy_to || []).forEach((c) => acts.push(["copy:" + c.path, (packed ? "Copy to " : "Copy all experts, 4-bit, to ") + place(c.drive), ""]));
          swap("x-acts", acts.map(([act, label, extra]) => '<button type="button" class="btn sm" data-key="' + esc(act) + '" data-xact="' + esc(act) + '"' + extra + ">" + esc(label) + "</button>").join(""));
          modelList(); showChange(); trim($("experts")); gate();
        }
        // The size as saved: "auto", "off" or a size such as "40GB".
        function savedSize(row = xPanel()) {
          if (row && row.cap != null) return row.cap === "auto" || row.cap === "off" ? row.cap : copySize(row.cap);
          const v = status && status.settings && status.settings.hot_copy ? String(status.settings.hot_copy.value) : "auto";
          return v === "off" ? "off" : /^\(?auto/.test(v) || !parseFloat(v) ? "auto" : copySize(parseFloat(v) * (/TB/i.test(v) ? 1e12 : 1e9));
        }
        const xCan = (c) => c.status !== "holds all experts" && c.status !== "too small", xCurrent = (row) => ((row && row.choices) || []).find((c) => c.status === "goes here");
        // Whether what is chosen differs from what is saved.
        function xDirty() { const row = xPanel(), at = xCurrent(row); return !!row && (!!xFolder || !!xDrive && (!at || xDrive !== at.path) || xSize != null && xSize !== savedSize(row)); }
        function closeCopy() { xOpen = false; xModel = xDrive = xFolder = xSize = xCap = xPlaces = null; $("x-change").hidden = true; }
        // Opens the choice for a model, reading what a model that is not loaded used so far.
        async function openCopy(id) {
          if (xOpen && xModel === id) { closeCopy(); showLibrary(); return; }
          closeCopy(); xOpen = true; xModel = id; $("experts-note").textContent = ""; showLibrary(); showChange();
          if (id !== xLoaded()) {
            try {
              const response = await api("v1/hot-copy/usage?model=" + encodeURIComponent(id)), row = await response.json();
              if (!response.ok) throw Error(row.error && row.error.message || "Its hot copy could not be read.");
              xUsage[id] = row;
            } catch (error) { if (xModel === id) $("experts-note").textContent = error.message || "Could not reach Origami."; }
            if (xModel !== id) return;
            showChange(); drawSheets(); gate();
          }
          const first = $("x-drives").querySelector("input:checked"); if (first) first.focus({ preventScroll: true });
        }
        const once = (tokens, uses, n) => { const t = tokens * n / uses; return !(uses > 0) ? "not used yet" : t < 1.5 ? "every token" : "once in " + fmt.format(t < 100 ? Math.round(t) : Math.round(t / 10) * 10) + " tokens"; };
        // What a copy of `bytes` holds, from the bars (runs of experts, most used first): how many experts, their share of the
        // uses and, where counted, of the reads memory did not serve; a bar the edge cuts counts for its part.
        function inCopy(pop, bytes) {
          let at = 0, n = 0, uses = 0, misses = 0, last = -1;
          pop.bars.forEach((b, i) => { const part = Math.max(0, Math.min(1, (bytes - at) / b[1])); n += b[0] * part; uses += b[2] * part; misses += (b[5] || 0) * part; if (part > 0) last = i; at += b[1]; });
          return { n: Math.round(n), share: uses / pop.counted_uses, misses, last };
        }
        // The size the slider stands for: at most the drive's room and the whole model; at the left end, no copy.
        const capClamp = (bytes, room, whole) => Math.max(0, Math.min(bytes, room, whole));
        // A size as saved (`hot_copy`): decimal GB to a tenth, as `origami config` takes it.
        const copySize = (bytes) => Math.round(bytes / 1e8) / 10 + "GB";
        // The chosen drive (a folder's drive is the one whose path it is under), its room with the copy already on it, and the whole.
        function xRoom(row) {
          const choices = (row && row.choices) || [], under = xFolder && choices.filter((c) => /^\/Volumes\//.test(c.path) && (xFolder + "/").startsWith(c.path.replace(/\/$/, "") + "/"))[0];
          const chosen = xFolder ? under || choices.find((c) => !/^\/Volumes\//.test(c.path)) : choices.find((c) => c.path === xDrive), pop = xPop(row), room = chosen && chosen.room_bytes != null ? chosen.room_bytes : Infinity;
          return { chosen, room, whole: pop ? pop.bytes : Math.min(room, 2e11), pop };
        }
        // The change: one row per drive, the one in use marked, a folder of one's own, and for the size a slope of how often each
        // expert is used, with what a copy of the chosen size would hold and serve.
        function showChange() {
          if (!xOpen) { $("x-change").hidden = true; return; }
          const row = xPanel(), choices = (row && row.choices) || [], name = nice(xModel).name;
          $("x-change").hidden = false;
          for (const id of ["x-drives", "x-folder-row", "x-size-row", "x-use"]) $(id).hidden = !choices.length;
          $("x-change-text").textContent = !row ? "Reading what " + name + " used so far…" : choices.length ? "" : row.detail || "No drive here can hold one.";
          if (!choices.length) { for (const id of ["x-keep-row", "x-places-row"]) $(id).hidden = true; $("x-plan").textContent = ""; return; }
          const current = xCurrent(row);
          if (!choices.some((c) => c.path === xDrive && xCan(c))) xDrive = (current || choices.find(xCan) || {}).path || null;
          const why = (c) => c === current ? "Where it is now, " + disk(c.free_bytes) + " free" : c.status === "holds all experts" ? "Holds the model itself, so a copy there would not help" : c.status === "too small" ? "Too little room" + (c.free_bytes != null ? ", " + disk(c.free_bytes) + " free" : "") : c.free_bytes != null ? disk(c.free_bytes) + " free" : "";
          const { chosen, room, whole, pop } = xRoom(row);
          swap("x-drives", choices.map((c) => '<label class="' + (xCan(c) ? "" : "no") + '"><input type="radio" name="x-drive" data-key="x-drive:' + esc(c.path) + '" value="' + esc(c.path) + '"' + (c === chosen ? " checked" : "") + (xCan(c) ? "" : ' disabled aria-disabled="true"') + "><span>" + esc(place(c.drive)) + "<small>" + esc(why(c)) + "</small></span></label>").join(""));
          $("x-folder-text").innerHTML = "Folder: " + (xFolder ? wpath(xFolder) : wpath((chosen && (chosen.folder || chosen.path)) || ""));
          const saved = savedSize(row), auto = row.budget_bytes || Math.min(room, whole, 2e10), slider = $("x-cap");
          if (xSize == null) { xSize = saved; xCap = null; }
          if (xCap == null) xCap = xSize === "off" ? 0 : capClamp(xSize === "auto" ? auto : parseFloat(xSize) * 1e9, room, whole);
          const cap = xSize === "off" ? 0 : xCap;
          $("x-size").textContent = xSize === "off" ? "off" : xSize === "auto" ? "automatic, now " + gbs(cap) : gbs(cap);
          $("x-auto").setAttribute("aria-pressed", String(xSize === "auto"));
          slider.min = "0"; slider.step = "1"; slider.max = String(Math.max(1, Math.floor(whole / 1e9)));
          if (Math.abs(parseFloat(slider.value) * 1e9 - cap) >= 1e9 || !dragging) slider.value = String(Math.round(cap / 1e9));
          const holds = pop && inCopy(pop, cap), uses = (i) => once(pop.tokens, pop.bars[i][2], pop.bars[i][0]), full = cap >= room - 5e8 && room < whole ? " " + place(chosen.drive) + " has no room for more: Origami leaves some free." : "";
          slider.setAttribute("aria-valuetext", cap ? gbs(cap) + (holds ? ", " + fmt.format(holds.n) + " experts" : "") : "Off");
          const learning = pop && !(pop.tokens >= 1000);
          $("x-size-note").innerHTML = !cap ? "No hot copy: everything memory does not hold is read from the model's own drive." : !pop ? "Nothing counted yet. After a few replies, this shows how much a copy of each size would help." :
            "<b>" + fmt.format(holds.n) + " experts</b> of the " + fmt.format(pop.experts || pop.bars.reduce((n, b) => n + b[0], 0)) + " used so far." + (learning ? " Still learning: " + fmt.format(pop.tokens || 0) + " tokens counted." : "");
          const now = !learning && holds && holds.last >= 0 ? uses(holds.last) : "", next = now && holds.last < pop.bars.length - 1 ? uses(holds.last + 1) : "";
          $("x-size-edge").textContent = ((now && cap ? "The last one in is needed " + now + (next ? "; the next one left out, " + (next === now ? "about as often" : next) : "") + "." : "") + full + (xSize === "auto" ? " Origami settles the size as it learns what you use." + (saved === "auto" && row.size_note ? " " + row.size_note : "") : "")).trim();
          $("land").hidden = $("x-ends").hidden = !pop;
          if (pop) { drawLand(pop, cap, room, chosen === current ? row.bytes || 0 : 0); swap("x-hundred", hundred(row, pop, cap, holds)); trim($("x-size-row")); } else swap("x-hundred", "");
          // A fixed size can be kept while another model is loaded (`hot_copy_keep`).
          const live = xModel === xLoaded(), setting = live && status && status.settings && status.settings.hot_copy_keep, held = ((status && status.disk_budget) || []).flatMap((v) => v.holders || []).find((h) => h.model === xModel && !h.loaded);
          $("x-keep-row").hidden = saved === "auto" || saved === "off" || !(live ? setting : held);
          $("x-keep").checked = live ? !!setting && setting.value === "true" : !!(held && held.keep_when_idle);
          const moves = !!xFolder || chosen !== current, to = place(chosen && chosen.drive), from = current && place(current.drive);
          $("x-plan").textContent = !xDirty() ? "Nothing changes until you confirm." : (live ? "" : "When " + name + " next loads, ") + (xSize === "off" ? "Origami stops reading the copy. Its files stay until you clear them."
            : moves ? "Origami writes the copy again on " + to + ", after replies" + (live && row.bytes && from !== to ? ", then removes the one on " + from : "") + "." : (live ? "It " : "it ") + (cap < (row.bytes || 0) ? "shrinks" : "grows") + " by itself, after replies.");
          $("x-use").textContent = moves ? "Move it" : "Change size"; $("x-use").classList.toggle("main", xDirty());
          showPlaces(live ? pop : null, cap);
        }
        // Of 100 reads, how many memory, the copy and the drive would serve, from the counted misses.
        function hundred(row, pop, cap, held) {
          if (!cap && !(pop.counted_misses >= 0)) return "";
          if (!(pop.counted_misses >= 0) || pop.bars[0].length < 6) return "<p>It would hold " + pct(held.share) + " of what is used.</p>";
          const missed = 100 * pop.counted_misses / pop.counted_uses, copy = 100 * held.misses / pop.counted_uses, sp = xModel === xLoaded() && xFrom && xFrom.split;
          return "<h3>Of 100 reads, about</h3>" + readStrip(100 - missed, copy, missed - copy) + '<p class="fine">An estimate from what ' + esc(nice(xModel).short) + " used so far, once the copy is filled." +
            (sp && sp.reads ? " Measured since it was loaded: " + hundredths(100 * (sp.memory || 0), 100 * (sp.hot_copy || 0)).join(", ").replace(/, (\d+)$/, " and $1") + (row.backlog_records > 0 ? ", as " + fmt.format(row.backlog_records) + " experts still wait to be copied in" : "") + "." : "") + "</p>";
        }
        // The slope: experts along, most used first, as wide as their bytes; the height is how often each is used. In the copy lit,
        // out of it dark, beyond the drive's room darker; a dashed line where the copy is now.
        function drawLand(pop, cap, room, now) {
          const canvas = $("land"); if (!canvas.clientWidth) return;
          const [x, W, H] = fit(canvas), B = H - 4, step = Math.max(1, Math.ceil(pop.bars.length / 48)), folds = [];
          for (let i = 0; i < pop.bars.length; i += step) folds.push(pop.bars.slice(i, i + step).reduce((a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], [0, 0, 0]));
          const rate = folds.map((f) => f[2] / f[0]), least = Math.min(...rate.filter((v) => v > 0)), most = Math.max(...rate), log = most > 20 * least, low = log ? Math.log(least) - 0.6 : 0, high = log ? Math.log(most) : most;
          const X = (bytes) => W * bytes / pop.bytes, Y = (v) => B - (B - 12) * Math.max(0.01, ((log ? Math.log(Math.max(v, least / 2)) : v) - low) / (high - low || 1));
          const quad = (a, b, ya, yb, colour) => { x.fillStyle = colour; x.beginPath(); x.moveTo(X(a), ya); x.lineTo(X(b) + 0.4, yb); x.lineTo(X(b) + 0.4, B); x.lineTo(X(a), B); x.fill(); };
          let at = 0;
          folds.forEach((f, i) => {
            const end = at + f[1], ya = Y(rate[i]) - (i % 2 ? 0 : 5), yb = Y(rate[Math.min(rate.length - 1, i + 1)]) - (i % 2 ? 5 : 0), cut = Math.max(at, Math.min(end, cap)), yc = ya + (yb - ya) * (cut - at) / f[1];
            if (cut > at) quad(at, cut, ya, yc, i % 2 ? "#6fd8a6" : PAPER.lit);
            if (cut < end) quad(cut, end, yc, yb, at >= room ? (i % 2 ? "#0f1512" : "#121a16") : i % 2 ? "#1c2722" : PAPER.shade);
            at = end;
          });
          if (now > 0) { x.setLineDash([3, 4]); x.strokeStyle = PAPER.ink; x.beginPath(); x.moveTo(X(now), 4); x.lineTo(X(now), B); x.stroke(); x.setLineDash([]); }
          x.strokeStyle = "#fff"; x.lineWidth = 2; x.beginPath(); x.moveTo(X(cap), 0); x.lineTo(X(cap), B); x.stroke();
        }
        const volumeName = (v) => v === "/" ? "This Mac" : v.split("/").pop() || v;
        // What each drive keeps free for remembered prompts, what copies gave back for them and the saves skipped for space.
        function diskBudget(s) {
          return ((s && s.disk_budget) || []).filter((v) => v.reserve_bytes && (v.holders || []).length || v.give_backs || v.saves_skipped).map((v) =>
            "Origami leaves " + gbs(v.reserve_bytes || 0) + " free on " + esc(volumeName(v.volume)) + (v.given_back_bytes ? "; hot copies gave back " + gbs(v.given_back_bytes) + " for remembered prompts" : "") +
            (v.saves_skipped ? "; " + fmt.format(v.saves_skipped) + (v.saves_skipped === 1 ? " prompt was" : " prompts were") + " not saved for lack of room" : "") + ".").join(" ");
        }
        // More drives (`hot_copy_more`): one row per further copy place (`experts_from.sources`, role hot, `place` > 0) and per
        // drive that could hold one (`unused_drives`). A ticked drive holds a copy with its own size, its experts after the faster
        // drives'; saving posts the whole list (`v1/hot-copy {"places": [...]}`). `xPlaces`: the edited list (null: as the server
        // has it). `xSavedAt`: after a save, the polls asked for before it (their status is the old list): the saved list stays,
        // and cannot be saved again, until a later one arrives.
        let xPlaces = null, xSavedAt = null;
        const speedText = (bps) => bps > 0 ? "reads " + one.format(bps / 1e9) + " GB a second" : "speed not measured yet";
        function placeList() {
          const hots = ((xFrom && xFrom.sources) || []).filter((r) => r.role === "hot"), more = hots.filter((r) => (r.place || 0) > 0);
          // The server's rows stay current (state, size held); what the owner ticked or sized stays until saved or closed.
          for (const p of xPlaces || []) if (p.was) p.row = more.find((r) => (r.place_folder || r.path) === p.key) || p.row;
          if (xPlaces == null) {
            xPlaces = more.map((r) => ({ key: r.place_folder || r.path, folder: r.place_folder, drive: r.drive, row: r, on: true, was: true,
              cap: r.cap === "auto" ? null : r.cap === "off" ? 0 : r.cap })).concat(((xFrom && xFrom.unused_drives) || []).map((d) => ({ key: d.folder || d.path,
              path: d.path, folder: d.folder, drive: d.drive, unused: d, on: false, was: false, cap: null })));
          }
          return xPlaces;
        }
        // The bytes a place's copy would take: its size, else (automatic) what the keeper chose or the drive's room.
        // Past the ranks no faster drive holds, a place's room holds the most-used again (duplicates), up to the whole
        // model; automatic, it starts at the ranks left, at least 20 GB, as the keeper's automatic size does.
        function placeCap(p, pop, start = 0) {
          const room = placeRoom(p), whole = pop ? pop.bytes : room, left = pop ? Math.max(0, pop.bytes - start) : room;
          if (p.cap != null) return Math.min(p.cap, room, whole);
          return Math.min(p.row && p.row.budget_bytes ? p.row.budget_bytes : Math.max(left, 2e10), room, whole);
        }
        function placeRoom(p) {
          if (p.unused) return Math.max(0, (p.unused.free_bytes || 0) - 2e10);
          const c = ((p.row && p.row.choices) || []).find((x) => x.status === "goes here");
          return c && c.room_bytes != null ? c.room_bytes : Math.max(0, (p.row.free_bytes || 0) + (p.row.bytes || 0) - (p.row.reserve_bytes || 0));
        }
        function showPlaces(pop, firstCap) {
          // Only drives that could hold one are offered: the model's own drive alone is no choice.
          const list = xModel === xLoaded() ? placeList() : [], shown = list.some((p) => p.was || !p.unused.why_not);
          $("x-places-row").hidden = !shown;
          if (!shown) return;
          const facts = (p) => {
            const r = p.row, u = p.unused, why = u && u.why_not;
            return [speedText((r || u).speed_bytes_per_second), (r || u).free_bytes != null ? disk((r || u).free_bytes) + " free" : "", r ? (STATES[r.state] || r.state).toLowerCase() + (r.records ? ", " + fmt.format(r.records) + " experts" : "") : why ? "" : "not used"].filter(Boolean).join(", ");
          };
          // The rows, redrawn only when which drives are ticked changes (a slider being dragged is never replaced); the lines are
          // filled in each time. Faster first: the server's start for a place it has, a new one after them.
          swap("x-places", list.map((p, i) => {
            const why = p.unused && p.unused.why_not || "", name = place(p.drive), id = "x-pl-" + i;
            return '<div class="x-place"><label class="check' + (why ? " no" : "") + '"><input type="checkbox" data-key="' + id + '" data-place="' + i + '"' + (p.on ? " checked" : "")
              + (why ? ' disabled aria-describedby="' + id + '-why"' : "") + ' aria-label="Keep a copy on ' + esc(name) + '"><span>' + esc(name) + '<small id="' + id + '-facts">' + esc(facts(p)) + "</small></span></label>"
              + (why ? '<p class="fine" id="' + id + '-why">' + esc(why.replace(/^./, (c) => c.toUpperCase())) + ".</p>" : "")
              + (p.on && pop ? '<input type="range" data-key="' + id + '-cap" data-pcap="' + i + '" id="' + id + '-cap" step="1" aria-label="Copy size on ' + esc(name) + '" aria-describedby="' + id + '-note"><p id="' + id + '-note"></p>' : "") + "</div>";
          }).join(""));
          let start = firstCap;
          list.forEach((p, i) => {
            const id = "x-pl-" + i, r = p.row;
            if ($(id + "-facts")) $(id + "-facts").textContent = facts(p);
            if (!(p.on && pop) || !$(id + "-cap")) return;
            const name = place(p.drive), room = placeRoom(p), at = r && r.popularity && r.popularity.before_bytes != null ? r.popularity.before_bytes : start, cap = placeCap(p, pop, at);
            const adds = pct(inCopy(pop, at + cap).share - inCopy(pop, at).share), again = Math.max(0, at + cap - pop.bytes);
            // Up to the end of the ranking or its room; a size past the experts left holds the most used again.
            const slider = $(id + "-cap"), max = Math.max(1, Math.round(Math.min(pop.bytes, room) / 1e9));
            slider.min = "0"; slider.max = String(max);
            if (!dragging) slider.value = String(Math.min(max, Math.round(cap / 1e9)));
            slider.setAttribute("aria-valuetext", gbs(cap) + ", adds " + adds + " of what is used");
            $(id + "-note").textContent = (p.cap == null ? "Automatic: " : "") + gbs(cap) + " on " + name + " adds " + adds + " of what is used, after the faster drives"
              + (again > 5e8 ? "; " + gbs(again) + " of it holds the most used again, read from whichever drive is sooner." : ".") + (r && r.duplicates ? " " + fmt.format(r.duplicates) + " experts here are also on a faster drive." : "");
            start = at + cap;
          });
          const sizeOf = (r) => r.cap === "auto" ? null : r.cap === "off" ? 0 : r.cap;
          const changed = list.some((p) => p.on !== p.was || p.on && p.was && p.cap !== sizeOf(p.row));
          $("x-places-save").disabled = !changed || !!xPost || xSavedAt != null;
          $("x-places-why").textContent = $("x-places-save").title = xPost || xSavedAt != null ? "Wait for the current change to finish." : changed ? "" : "Tick a drive or move a size to save.";
        }
        $("x-places").addEventListener("change", (event) => {
          const i = event.target.dataset && event.target.dataset.place;
          if (i == null) return;
          xPlaces[+i].on = event.target.checked; showChange();
        });
        $("x-places").addEventListener("input", (event) => {
          const i = event.target.dataset && event.target.dataset.pcap;
          if (i == null) return;
          xPlaces[+i].cap = Math.max(1e9, parseFloat(event.target.value) * 1e9); showChange();
        });
        const sentence = (text) => String(text).replace(/^./, (c) => c.toUpperCase()).replace(/([^.!?])$/, "$1.");
        $("x-places-save").addEventListener("click", async () => {
          const list = placeList(), removed = list.filter((p) => p.was && !p.on);
          const body = { places: list.filter((p) => p.on).map((p) => Object.assign(p.folder && !p.unused ? { folder: p.folder } : { drive: p.path }, { size: p.cap == null ? "auto" : p.cap === 0 ? "off" : copySize(p.cap) })) };
          if (removed.length) body.delete_removed = await ask("Also delete the hot copy's files on " + removed.map((p) => place(p.drive)).join(", ") + "? Cancel keeps them.", "Delete the files", { danger: true });
          const note = $("experts-note");
          xPost = "places"; gate();
          let ok = false;
          try {
            const response = await post("v1/hot-copy", body), result = await response.json();
            if (!response.ok) { note.textContent = result.error && result.error.message ? sentence(result.error.message) : "Not saved."; return; }
            ok = true; xSavedAt = pollSeq;
            note.textContent = result.restart ? "Saved. Reload to apply: a new or removed drive is used once the model reloads." : result.restart === false && !result.hot_copy ? "Saved. Origami uses it once a model runs." : "Saved.";
            refresh();
          } catch (error) { note.textContent = "Could not reach Origami."; }
          finally { xPost = null; failed($("x-places-save"), !ok); gate(); showChange(); }
        });
        $("x-keep").addEventListener("change", (event) => hotCopy({ keep_when_idle: event.target.checked, ...(xModel === xLoaded() ? {} : { model: xModel }) }, "keep", "Saved."));
        async function hotCopy(body, act, said) {
          const note = $("experts-note"), id = xModel;
          xPost = act; gate();
          let ok = false;
          try {
            const response = await post("v1/hot-copy", body), result = await response.json();
            if (!response.ok) { note.textContent = result.error && result.error.message ? sentence(result.error.message) : "Not saved."; return; }
            ok = true;
            if (act === "use") { closeCopy(); delete xUsage[id]; storageAt = 0; showLibrary(); }
            // A further Qwen copy is written by a job, after which the model reloads if the copies changed; with no model running
            // the change waits for one, and for a model that is not loaded for its next load.
            note.textContent = result.job ? "Saved. Copying the experts; if that changes the copies, the model reloads after the current reply."
              : result.applies === "next_load" && body.model && act !== "keep" ? "Saved. It applies when " + nice(body.model).name + " next loads." : result.restart === false ? "Saved. Origami uses it once a model runs." : said;
            if (act === "use" && !xFrom) $("storage-note").textContent = note.textContent;
            refresh();
          } catch (error) { note.textContent = "Could not reach Origami."; }
          finally { xPost = null; const b = $("x-acts").querySelector('button[data-xact="' + CSS.escape(act) + '"]') || (act === "use" ? $("x-use") : null); if (b) failed(b, !ok); gate(); }
        }
        // Clear: the leftover settings go from the settings file; they did nothing, so nothing reloads.
        async function clearUnused(button) {
          const keys = ((xFrom && xFrom.unused_settings) || []).map((u) => u.key).filter((k) => !xCleared.includes(k)), note = $("experts-note");
          if (!keys.length) return;
          xPost = "clear"; gate();
          let ok = false;
          try {
            const response = await post("v1/config", Object.fromEntries(keys.map((k) => [k, ""]))), result = await response.json();
            if (!response.ok) { note.textContent = (result.error && result.error.message) || "Not cleared."; return; }
            ok = true; xCleared = xCleared.concat(keys); note.textContent = "Cleared; they did nothing for this model.";
            expertsCard(status); loadFolders();
          } catch (error) { note.textContent = "Could not reach Origami."; }
          finally { xPost = null; if (button) failed(button, !ok); gate(); }
        }
        $("x-acts").addEventListener("click", async (event) => {
          const button = event.target.closest && event.target.closest("button[data-xact]"), act = button && button.dataset.xact, hot = xHot;
          if (!act) return;
          if (act.startsWith("copy:")) {
            const c = ((xFrom && xFrom.copy_to) || []).find((x) => x.path === act.slice(5)), packed = (xFrom.sources || []).some((r) => r.role === "pack");
            // About 100 MB/s, as the hot copy's own estimate.
            const size = c && c.bytes ? (packed ? "up to " : "") + gbs(c.bytes) + ", about " + duration(c.bytes / 1e8) : "";
            if (!(await ask("Origami writes " + (packed ? "another copy of the 4-bit experts" : "all experts, 4-bit,") + " to " + place(c && c.drive) + (size ? " (" + size + ")" : "")
              + (packed ? ", so replies read from both drives" : "") + ", then reloads the model; requests wait while it reloads. Replies are unchanged. Copy them?", "Copy the experts"))) return;
            return hotCopy({ copy: act.slice(5) }, act, "Saved. Origami copies the experts to " + place(c && c.drive) + " at its next setup.");
          }
          if (!hot) return;
          if (act === "build") return hotCopy({ build: true }, act, "Writing the hot copy now.");
          if (act === "on") return hotCopy({ size: "auto" }, act, hot.has_counts ? "Saved. Writing the hot copy now." : "Saved. The hot copy is on; it is written after the first reply.");
          if (act.startsWith("put:")) { const c = (hot.choices || []).find((x) => x.path === act.slice(4)); return hotCopy({ drive: act.slice(4) }, act, building(c && c.drive)); }
        });
        $("x-unused").addEventListener("click", (event) => { const b = event.target.closest && event.target.closest("button[data-xact]"); if (b) clearUnused(b); });
        $("experts").addEventListener("click", (event) => { const a = event.target.closest && event.target.closest("a[data-go]"); if (a) chooseWorkspace(a.dataset.go); });
        // Choosing redraws the card and previews it on the sheets; nothing is sent before Change size or Move it.
        const xChosen = (fold) => { if (fold) unfoldSheets(); showChange(); drawSheets(); gate(); };
        $("x-drives").addEventListener("change", (event) => { xDrive = event.target.value; xFolder = null; if (xSize !== "auto") xSize = xSize || savedSize(); xCap = null; xChosen(true); });
        $("x-folder").addEventListener("click", async () => {
          const row = xPanel(), at = row && (row.choices || []).find((c) => c.path === xDrive), chosen = await browse("Where the hot copy goes", { start: xFolder || (at && at.path) });
          if (chosen && xOpen) { xFolder = chosen.path; xCap = null; xChosen(true); }
        });
        $("x-auto").addEventListener("click", () => { const row = xPanel(); if (!row) return; xSize = xSize === "auto" ? copySize(xCap || row.budget_bytes || 2e10) : "auto"; xCap = null; xChosen(); });
        $("x-cap").addEventListener("input", (event) => {
          const { room, whole } = xRoom(xPanel());
          xCap = capClamp(Math.round(parseFloat(event.target.value)) * 1e9, room, whole); xSize = xCap < 5e8 ? "off" : copySize(xCap); xChosen();
        });
        $("x-cancel").addEventListener("click", () => { closeCopy(); showLibrary(); });
        $("x-use").addEventListener("click", async () => {
          const row = xPanel(); if (!row) return;
          const { chosen } = xRoom(row), current = xCurrent(row), body = {}, own = xModel === xLoaded(), to = chosen || current;
          if (xFolder) body.folder = xFolder; else if (xDrive && (!current || xDrive !== current.path)) body.drive = xDrive;
          if (xSize && xSize !== savedSize(row)) body.size = xSize;
          if (!Object.keys(body).length) { closeCopy(); showLibrary(); $("experts-note").textContent = "Nothing changed: the hot copy stays where it is."; return; }
          if (!own) body.model = xModel;
          hotCopy(body, "use", body.size === "off" ? "Saved. The hot copy is off; its files stay until you clear them." : !body.drive && !body.folder ? "Saved. The copy changes size by itself, after replies." : building(to && to.drive));
        });
        // What a saved drive or size does next: written now, or after the first reply when there are no counts yet.
        const building = (drive) => xHot && xHot.has_counts ? "Saved. Writing the hot copy on " + place(drive) + " now." : "Saved. The hot copy goes on " + place(drive) + "; it is written after the first reply.";
        // Redraws a part only when what it says changed, and gives the keyboard its place back (each control names itself in
        // data-key); a part folded open stays open (data-k).
        const drawn = {};
        function swap(id, html) {
          const el = $(id);
          if (drawn[id] === html) return false;
          const at = document.activeElement, key = at && el.contains && el.contains(at) && at.getAttribute("data-key"), open = [...el.querySelectorAll("details[data-k][open]")].map((d) => d.dataset.k);
          el.innerHTML = drawn[id] = html;
          if (open.length) el.querySelectorAll("details[data-k]").forEach((d) => { if (open.includes(d.dataset.k)) d.open = true; });
          if (key) { const again = el.querySelector('[data-key="' + CSS.escape(key) + '"]'); if (again) again.focus(); }
          return true;
        }
        // Why the last request was slow: its first word split into the prompt read (new, restored, and why fewer were restored
        // than wanted), its writing into the GPU and each drive's wait, and one verdict by the rules `SlowReason` (the engine)
        // applies for `origami status`; both are checked against one fixture.
        const RESTORE_WHY = { save_skipped_disk: "there was too little free disk space to save it last time", save_failed: "saving it last time failed",
          save_not_finished: "it was sent before the last reply had finished saving", entry_evicted: "its saved copy had been replaced by newer conversations",
          entry_not_used: "its saved copy could not be used", no_entry: "it had not been saved before", saved_by_other_build: "its saved copy was made by another version of Origami" };
        const restoreWhy = (why) => /^prefix_differs_at=/.test(why) ? "the app changed the start of the conversation (after " + fmt.format(+why.slice(18) || 0) + " tokens it no longer matched the saved copy)"
          : RESTORE_WHY[why] || "its saved copy could not be used";
        function slowParts(r) {
          const pc = r.phase_counters || {}, st = r.stage_seconds || {}, v = (k) => +pc[k] || 0, waits = [];
          for (const k in pc) { const m = /^decode\.drive_activity\.(model_drive|copy_place_(\d+))\.busy_seconds\.reads$/.exec(k); if (m) waits.push([m[2] == null ? "the model's drive" : "copy " + (+m[2] + 1), +pc[k] || 0]); }
          const late = v("generation.decode_late_wait_seconds"), times = [["the model's drive", v("generation.reads_internal_seconds")], ["the pack's drive", v("generation.reads_external_seconds")], ["the hot copy", v("generation.reads_hot_seconds")]];
          const all = times.reduce((n, t) => n + t[1], 0);
          if (late > 0 && all > 0) times.filter((t) => t[1] > 0).forEach((t) => waits.push([t[0], late * t[1] / all]));
          waits.sort((a, b) => b[1] - a[1]);
          const pr = r.prompt_restore && typeof r.prompt_restore === "object" ? r.prompt_restore : null, restored = r.cached_tokens || 0;
          return { read: +(st.prefill_and_capture != null ? st.prefill_and_capture : st.prefill_and_save) || 0, write: +st.generation || 0, waits, restored,
            gpu: "generation.decode_gpu_seconds" in pc ? v("generation.decode_gpu_seconds") : v("decode.drive_activity.wall_seconds.gpu"),
            fresh: Math.max(0, (r.prompt_tokens || 0) - restored), lost: pr ? Math.max(0, (pr.wanted || 0) - (pr.restored || 0)) : 0, wanted: pr ? pr.wanted || 0 : 0, why: pr && pr.reason };
        }
        function slowReason(r, s) {
          const p = slowParts(r), t = +r.seconds || 0;
          if (!(t > 0)) return "nothing unusual";
          const short = (+r.memory_budget_deficit_gb_seconds || 0) / t;
          const wait = p.waits[0], enough = (cost) => cost >= 2 && cost >= 0.2 * t;
          if (short >= 1 && enough(wait ? wait[1] : 0)) return "slower than usual: macOS took back about " + short.toFixed(1) + " GB of Origami's memory during this reply, so more of the model had to be read from the drive";
          const reread = p.lost >= 1000 && p.fresh > 0 ? p.read * Math.min(1, p.lost / p.fresh) : 0;
          if (enough(reread) && reread >= (wait ? wait[1] : 0)) return "slower than usual: " + fmt.format(p.lost) + " tokens of the prompt had to be read again" + (p.why ? " because " + restoreWhy(p.why) : "");
          if (wait && enough(wait[1])) {
            const backlog = (((s || {}).experts_from || {}).sources || []).filter((x) => x.role === "hot").reduce((n, x) => n + (x.backlog_records || 0), 0);
            const drive = /^copy /.test(wait[0]) ? "the drive of " + wait[0] : wait[0] === "the hot copy" ? "the hot copy's drive" : wait[0];
            return "slower than usual: the reply waited " + Math.round(wait[1]) + " s for " + drive + " to read the parts of the model it needed" +
              (wait[0] === "the model's drive" && backlog > 0 ? ", and the hot copy still has " + fmt.format(backlog) + " of them waiting to be added" : "");
          }
          return "nothing unusual";
        }
        const MEMORY_ASK = "Find the fastest memory limit? Origami reloads the model at a few limits and times each: about 10 to 20 minutes, and requests wait meanwhile. Your setting is not changed.";
        // The memory line in Settings: how much Origami uses and may use, who decided that, and what to do about it if anything.
        function showHealth(s) {
          const m = s && s.status === "ready" && s.memory;
          if (!m || !m.cap_bytes) { swap("health", ""); return; }
          const w = memoryWords(s), act = (name, label, extra = "") => '<button type="button" class="link sm" data-key="' + name + '" data-hact="' + name + '"' + extra + ">" + label + "</button>";
          swap("health", "<p>" + w.title + "</p><details" + (w.use ? ' open=""' : "") + "><summary data-key=\"about-memory\">Why this much</summary><p>" + w.lines.map(esc).join(" ") + "</p></details>" +
            (w.use ? act("use-limit", "Use " + gb(w.use), ' data-value="' + (w.use / 1e9).toFixed(1) + 'GB" title="Sets the limit to ' + gb(w.use) + ' and reloads the model"') : "") +
            act("tune-memory", w.measure ? w.measure + "…" : "Find the best amount…", ' title="Origami reloads the model at a few limits and keeps the highest one macOS does not take memory back from. Requests wait meanwhile."'));
        }
        async function useLimit(value, button) {
          if (!(await ask("Set the memory limit to " + memoryText(value) + " and reload the model? Requests wait while it reloads.", "Set and reload"))) return;
          const note = $("health-note");
          applying = "use-limit"; gate(); note.textContent = "Saving… If macOS asks, approve the administrator dialog on this Mac.";
          let ok = false;
          try {
            const saved = await post("v1/memory/wired", { memory_limit: value }), result = await saved.json();
            if (!saved.ok) { if (saved.status === 409) conflict = true; throw Error(result.error && result.error.message || "Not saved"); }
            revision = result.revision || revision; syncedRevision = null;
            if (!(await post("v1/reload", {})).ok) throw Error("Saved. Reload when the current operation finishes.");
            reloadStarted("apply"); base = lastPlan = null; ready = false; ok = true; note.textContent = "Saved. Loading with a limit of " + memoryText(value) + "…";
            auxAt = 0; await refresh();
          } catch (error) { note.textContent = error.message || "Could not save"; }
          finally { applying = null; failed(button, !ok); gate(); }
        }
        async function healthClick(event) {
          const b = event.target.closest && event.target.closest("button");
          if (!b || b.disabled) return;
          $("health-note").textContent = "";
          if (b.dataset.hact === "use-limit") return useLimit(b.dataset.value, b);
          if (b.dataset.hact === "tune-memory" && await ask(MEMORY_ASK, "Find the limit")) { tuneBy = "st-go"; startJob({ kind: "tune", mode: "memory" }, b, $("health-note")); }
        }
        $("health").addEventListener("click", healthClick);
        // Models: a sheet of paper per drive, cut to true size, and a row per model that says what takes the room and what can be
        // done with it. `openRow`: the row unfolded ("m:<id>", "prompts", "files", "add", "other"); `clearing`: What can I clear?
        const FILLS = [PAPER.pale, PAPER.mid, PAPER.deep, "#a9c9b9", "#839f92"];
        let openRow = null, clearing = false, sheetAt = 0, sheetFrame = 0;
        const fileBytes = (i) => (i.allocated_bytes == null ? i.bytes : i.allocated_bytes) || 0;
        const files = () => ((storageMap && storageMap.drives) || []).flatMap((d) => (d.items || []).map((i) => ({ ...i, drive: d.name })));
        const size = (bytes) => bytes < 1e8 ? small(bytes || 0) : amount(bytes / 1e9);
        const runs = (m) => !!(m.origami && m.origami.running) && !noModel && liveState !== "stopped";
        const loadedModel = () => models.find(runs) || null;
        function libraryRows() {
          const all = files(), ids = new Set(models.map((m) => m.id)), extra = (found && found.models) || [], rows = models.slice().sort((a, b) => runs(b) - runs(a)).map((m, n) => {
            const mine = all.filter((i) => i.model === m.id && i.role !== "prompts"), held = mine.reduce((sum, i) => sum + fileBytes(i), 0);
            return { key: "m:" + m.id, m, files: mine, bytes: held + (mine.some((i) => i.role === "model") ? 0 : (m.origami && m.origami.bytes) || 0), fill: FILLS[n % FILLS.length], ...nice(m.id) };
          });
          const chat = all.filter((i) => i.role === "prompts"), rest = all.filter((i) => i.role !== "prompts" && !ids.has(i.model));
          if (chat.length) rows.push({ key: "prompts", name: "Remembered prompts", short: "Prompts", note: "So long chats start at once", files: chat, bytes: chat.reduce((n, i) => n + fileBytes(i), 0), fill: PAPER.dusk });
          if (rest.length) rows.push({ key: "files", name: "Other Origami files", short: "Other files", note: rest.every((i) => i.unused) ? "Nothing uses these" : "Of no added model", files: rest, bytes: rest.reduce((n, i) => n + fileBytes(i), 0), fill: "#5a7567" });
          if (extra.length) rows.push({ key: "add", name: extra.length === 1 ? "1 model not added" : extra.length + " models not added", short: "Not added", note: "Found on " + [...new Set(extra.map((f) => place(f.drive)))].join(", "), bytes: extra.reduce((n, f) => n + (f.bytes || 0), 0), fill: PAPER.shade });
          const other = sheetDrives(rows).reduce((n, d) => n + (d.items.find((i) => i.of === "other") || { gb: 0 }).gb, 0);
          if (other > 0) rows.push({ key: "other", name: "Not Origami", note: "Your other files", bytes: other * 1e9, fill: "#161e1a" });
          return rows;
        }
        // Each drive's pieces. What is too small to see (under a third of a percent) is left out of the sheet; its row has it.
        function sheetDrives(rows) {
          const extra = (found && found.models) || [];
          return ((storageMap && storageMap.drives) || []).map((d) => {
            const total = (d.total_bytes || 0) / 1e9, free = (d.free_bytes || 0) / 1e9, pieces = new Map();
            const put = (of, kind, row, name, short, gb) => { const key = of + "|" + kind, p = pieces.get(key) || { key, of, kind, name, short, gb: 0, fill: row.fill, dark: of.startsWith("m:") }; p.gb += gb; pieces.set(key, p); };
            for (const row of rows) for (const i of row.files || []) {
              if (i.drive !== d.name) continue;
              const kind = row.key === "prompts" ? "chat" : i.role === "hot copy" ? "copy" : row.m && ["model", "pack"].includes(i.role) ? "model" : "add";
              put(row.key, kind, row, kind === "copy" ? row.name + ", hot copy" : row.name, row.short, fileBytes(i) / 1e9);
            }
            const add = rows.find((r) => r.key === "add"), more = extra.filter((f) => f.drive === d.name).reduce((n, f) => n + (f.bytes || 0), 0) / 1e9;
            if (add && more > 0) put("add", "add", add, "Models not added", "Not added", more);
            const ours = [...pieces.values()].reduce((n, p) => n + p.gb, 0), other = total - free - ours;
            const items = [...pieces.values()].concat(other > 0 ? [{ key: "other", of: "other", kind: "other", name: "Not Origami", gb: other, fill: "#161e1a" }] : []).filter((p) => p.gb > (total || ours) * 0.0035);
            return { name: d.name, total, free, items, away: !!d.not_connected || !total, why: d.not_connected ? "Unplugged" : d.permission || "Not readable yet" };
          }).filter((d) => d.total || d.items.length || d.away);
        }
        const canClear = (i) => (i.actions || []).some((a) => a === "delete" || a === "remove") && (i.role === "hot copy" && !i.in_use || i.role === "prompts" || !!i.unused);
        // The change being chosen, as the sheets preview it: a hot copy's new size or drive.
        function sheetPlan() {
          const row = xOpen && xPanel();
          if (!row || !xDirty()) return null;
          const to = ((row.choices || []).find((c) => c.path === xDrive) || {}).drive || row.drive, cap = xSize === "off" ? 0 : (xCap || 0) / 1e9;
          return { of: "m:" + xModel, home: row.drive, to, cap, old: (row.bytes || 0) / 1e9, off: xSize === "off" };
        }
        const planned = (f, plan) => plan && f.kind === "copy" && f.of === plan.of;
        function sheetPieces(d, W, plan) {
          let F = sheetOf(d.items.concat(d.free > 0 ? [{ key: "free", of: "free", kind: "free", name: "Free", gb: d.free, fill: "#060807" }] : []), W);
          if (!plan || plan.off) return F;
          const carve = (k, gb, make) => {
            const f = F[k], cut = f && gb > 0.5 && gb < f.gb && takeFrom(f.P, gb / f.gb);
            if (cut) F.splice(k, 1, make({ ...f, P: cut.a, gb }), { ...f, P: cut.b, gb: f.gb - gb });
            return cut;
          };
          const row = libraryRows().find((r) => r.key === plan.of), free = () => F.findIndex((f) => f.kind === "free");
          if (plan.to === plan.home && d.name === plan.home) {
            if (plan.cap > plan.old) carve(free(), plan.cap - plan.old, (f) => ({ ...f, kind: "new", of: plan.of, fill: PAPER.lit, dark: true, name: "Added", short: "Added" }));
            else { const k = F.findIndex((f) => planned(f, plan)); if (k >= 0 && carve(k, plan.old - plan.cap, (f) => ({ ...f, goes: true }))) F[k + 1].stays = true; }
            F = F.map((f) => planned(f, plan) && !f.goes ? { ...f, stays: true } : f);
          } else if (d.name === plan.to && plan.cap > 0) carve(free(), plan.cap, (f) => ({ ...f, kind: "new", of: plan.of, fill: row ? row.fill : PAPER.pale, dark: true, name: row ? row.short : "Hot copy", short: row ? row.short : "Hot copy" }));
          return F;
        }
        function sheetLook(plan) {
          const clear = new Set(files().filter(canClear).map((i) => (i.role === "prompts" ? "prompts|chat" : (models.some((m) => m.id === i.model) ? "m:" + i.model : "files") + "|" + (i.role === "hot copy" ? "copy" : "add"))));
          return (f) => f.kind === "new" ? "new" : plan ? (planned(f, plan) ? f.stays || plan.off ? "on" : "gone" : "off") : xOpen ? (f.of === "m:" + xModel && f.kind === "copy" ? "on" : "off")
            : clearing ? (clear.has(f.key) ? "on" : "off") : openRow ? (f.of === openRow ? "on" : "off") : "";
        }
        // The sheets fold open when the page shows, and a preview folds its piece in; otherwise they are drawn once per change.
        function unfoldSheets() { sheetAt = performance.now(); }
        function drawSheets() {
          cancelAnimationFrame(sheetFrame);
          if (workspace !== "library") return;
          const drives = sheetDrives(libraryRows()), most = Math.sqrt(Math.max(1, ...drives.map((d) => d.total))), plan = sheetPlan(), look = sheetLook(plan), T = performance.now() - sheetAt;
          swap("sheets", drives.map((d, i) => { const w = Math.sqrt(d.total || most * most / 3); return '<figure style="flex:' + w.toFixed(2) + " 1 0;--w:" + (100 * w / most).toFixed(1) + '%"><div class="sheet" data-drive="' + i + '">' +
            sheetBox(place(d.name) + ": " + (d.away ? d.why : d.items.map((p) => p.name + " " + amount(p.gb)).concat("free " + amount(d.free)).join(", ")), "hit") + "</div><figcaption><b>" + esc(place(d.name)) + "</b><span data-free></span></figcaption></figure>"; }).join(""));
          const figures = [...$("sheets").querySelectorAll("figure")], rows = [];
          let moving = false;
          figures.forEach((figure, i) => {
            const box = figure.querySelector(".sheet"), d = drives[i], F = sheetPieces(d, box.clientWidth || 300, plan);
            const drawnSheet = paintSheet(box, F, d.away ? () => "off" : look, (j, k) => reduced.matches ? (k === "gone" ? 0 : 1) : plan ? k === "gone" ? 1 - ease(Math.min(1, T / 420)) : k === "new" ? ease(Math.max(0, Math.min(1, (T - 260) / 460))) : 1 : ease(Math.max(0, Math.min(1, (T - j * 70) / 520))));
            if (drawnSheet && drawnSheet.moving) moving = true;
            rows.push(drawnSheet ? drawnSheet.rows : 0);
            const add = plan && !plan.off ? F.reduce((n, f) => n + (look(f) === "gone" ? f.gb : f.kind === "new" ? -f.gb : 0), 0) : 0;
            figure.querySelector("[data-free]").innerHTML = d.away ? '<span class="away">' + esc(d.why) + "</span>" : (add ? "then " : "") + amount(d.free + add) + " free of " + amount(d.total);
          });
          const phone = window.innerWidth <= 700, deep = Math.max(0, ...rows);
          figures.forEach((figure, i) => { const n = phone ? rows[i] : deep; figure.querySelector(".sheet").style.paddingBottom = n ? n * 20 + 16 + "px" : ""; });
          if ((moving || T < 900) && !reduced.matches) sheetFrame = requestAnimationFrame(drawSheets);
        }
        $("sheets").addEventListener("click", (event) => {
          const box = event.target.closest && event.target.closest(".sheet"), at = box && box.querySelector("canvas").getBoundingClientRect(), d = box && sheetDrives(libraryRows())[+box.dataset.drive];
          if (!d) return;
          const hit = sheetPieces(d, box.clientWidth, null).find((f) => inside((event.clientX - at.left) / at.width * 100, (event.clientY - at.top) / at.height * 100, f.P));
          openPiece(!hit || hit.of === "free" ? null : hit.of);
        });
        function openPiece(key) {
          openRow = openRow === key ? null : key; clearing = false; closeCopy(); showLibrary();
          const row = openRow && $("model-list").querySelector('[data-row="' + CSS.escape(openRow) + '"]');
          if (row && row.scrollIntoView) row.scrollIntoView({ block: "nearest", behavior: reduced.matches ? "auto" : "smooth" });
        }
        $("library-clear").addEventListener("click", () => { clearing = !clearing; openRow = null; closeCopy(); showLibrary(); });
        // What a file is called, and what deleting it loses.
        const roleNames = { model: "Model", pack: "All experts, converted", "hot copy": "Hot copy", prompts: "Remembered prompts", support: "Tokenizer and template", download: "Download",
          conversion: "Unfinished conversion", staging: "Left over from a copy" };
        const roleName = (i) => { const bits = i.role === "pack" && /(?:q|\b)(\d)(?:_|-?bit)/i.exec(i.name + " " + (i.note || "")); return bits ? "All experts, " + bits[1] + "-bit" : roleNames[i.role] || i.role; };
        const LOSES = { "hot copy": "Nothing is lost: a model that needs one makes it again while it answers.", pack: "Nothing is lost: no model reads these.", prompts: "What Origami has read is lost: long chats are read again once.",
          support: "Nothing is lost: it is made again if its model is added.", download: "It would have to be downloaded again.", conversion: "The conversion so far is lost.", staging: "Nothing is lost: it is an unfinished copy." };
        const fileAct = (act, i, label, cls = "link sm") => '<button type="button" class="' + cls + '" data-sact="' + act + '" data-path="' + esc(i.path) + '" data-key="' + act + ":" + esc(i.path) + '" aria-label="' + esc(label.replace("…", "") + " " + (i.model ? nice(i.model).name + ", " : "") + roleName(i).toLowerCase()) + '">' + label + "</button>";
        const has = (i, act) => (i.actions || []).includes(act), gone = (i) => has(i, "delete") ? "delete" : has(i, "remove") ? "remove" : null;
        // What was read from the loaded model's files since they were last written (`since_rewrite`), a line with the files; a
        // drive that is due for a refresh says so in the open (`sourceLine`).
        const wearOf = (s) => ((s && s.experts_from || {}).sources || []).filter((x) => x.role !== "more" && x.since_rewrite && x.since_rewrite.text)
          .map((x) => "<p><b>" + (x.role === "hot" ? "Hot copy" : "Model") + "</b> " + withCode(x.since_rewrite.text) + "</p>").join("");
        const pathsOf = (list, key, acts = "") => '<details class="paths" data-k="paths:' + esc(key) + '"><summary>Where the files are</summary>' + list.map((i) => "<p><b>" + esc(roleName(i)) + "</b> " + wpath(i.path) + (i.experts_from ? "<br>Experts read from " + i.experts_from.map(wpath).join(", ") : "") + (i.blocked ? "<br>" + esc(i.blocked) : "") + "</p>").join("") + acts + "</details>";
        function modelDetail(r) {
          const o = r.m.origami || {}, live = runs(r.m), main = r.files.find((i) => i.role === "model"), copies = r.files.filter((i) => i.role === "hot copy"), setting = o.setting || r.m.id;
          const state = stateText(o.availability, o.drive), away = !!state && !pending(o.availability), hot = live ? xHot : null, hotRow = !live || hot && (hot.choices || []).length;
          const adjust = (label) => hotRow ? '<button type="button" class="link sm" data-xopen="' + esc(r.m.id) + '" data-key="xopen:' + esc(r.m.id) + '" aria-expanded="' + (!!xOpen && xModel === r.m.id) + '" aria-controls="x-change">' + label + "</button>" : "";
          const pair = (what, bytes, acts) => "<span>" + what + "</span><b>" + (bytes ? size(bytes) : "") + "</b><span>" + acts + "</span>";
          const big = r.files.filter((i) => !["model", "hot copy", "support"].includes(i.role));
          const lines = [main ? pair("Model, on " + esc(place(main.drive)), fileBytes(main), has(main, "move") ? fileAct("move", main, "Move…") : "") : o.drive || o.bytes ? pair("Model" + (o.drive ? ", on " + esc(place(o.drive)) : ""), o.bytes, "") : ""]
            .concat(big.map((i) => pair(esc(roleName(i)) + ", on " + esc(place(i.drive)), fileBytes(i), has(i, "move") ? fileAct("move", i, "Move…") : gone(i) ? fileAct(gone(i), i, "Delete…") : "")),
              copies.length ? copies.map((i, n) => pair("Hot copy, on " + esc(place(i.drive)) + (i.unused ? ", not used" : ""), fileBytes(i), n || i.unused ? gone(i) ? fileAct(gone(i), i, "Delete…") : "" : adjust("Move or resize…"))) : hotRow && !o.variant_of ? [pair("Hot copy, " + (hot && hot.state === "off" ? "off" : "none yet"), 0, adjust("Choose its place and size…"))] : []);
          // How a copy of a model that is not loaded shares its drive with the loaded one's.
          const held = ((status && status.disk_budget) || []).flatMap((v) => v.holders || []).find((h) => h.model === r.m.id && !h.loaded), gave = held ? (held.gave || []).reduce((n, g) => n + (g.bytes || 0), 0) : 0;
          const shares = !held ? "" : (gave ? "It gave " + size(gave) + " to the loaded model's copy. " : "") + (held.keep_when_idle ? "It keeps its size while another model is loaded." : held.floor_bytes < held.bytes ? "While another model is loaded, it may give room down to " + size(held.floor_bytes) + "." : "");
          const clear = copies.find((i) => gone(i) && !i.unused);
          return '<div class="pair">' + lines.join("") + "</div>" + (copies.length ? "<p>The hot copy holds the parts this model uses most, so Origami reads from two drives at once. It can be made again at any time." + (shares ? " " + shares : "") + "</p>" : "") +
            (o.variant_of ? "<p>Its experts are smaller ones on " + esc(nice(o.variant_of).name) + ": its replies differ from the exact model's.</p>" : "") + (live && xFrom || xOpen && xModel === r.m.id ? '<div data-dock="1"></div>' : "") +
            (xOpen && xModel === r.m.id ? "" : '<div class="acts2">' + (setting !== modelInitial || !live && liveState !== "stopped" && noModel ? '<button type="button" class="btn main sm" data-key="load:' + esc(setting) + '" data-mload="' + esc(setting) + '"' + (away ? ' data-blocked data-why="' + esc("It is " + state) + '"' : "") + ">Load</button>" : "") +
            (clear ? fileAct(gone(clear), clear, "Clear hot copy…", "btn sm") : "") + (main && away && has(main, "relink") ? fileAct("relink", main, "Locate…") : "") + (main && gone(main) ? fileAct(gone(main), main, "Delete…") : "") + "</div>") +
            (r.files.length ? pathsOf(r.files, r.key, (live ? wearOf(status) : "") + (main && (has(main, "relink") || has(main, "forget")) ? '<div class="acts2">' + (has(main, "relink") && !away ? fileAct("relink", main, "Use files elsewhere…") : "") + (has(main, "forget") ? fileAct("forget", main, "Take off the list, keep the files…") : "") + "</div>" : "")) : "") + '<p class="raw">' + esc([r.id, o.alias ? "also called " + o.alias : "", o.quantization && o.quantization !== "unknown" ? o.quantization : ""].filter(Boolean).join(", ")) + "</p>";
        }
        function rowDetail(r) {
          if (r.m) return modelDetail(r);
          if (r.key === "prompts") return "<p>What Origami has already read, so it need not read it again. Your chats themselves stay in your apps.</p>" + '<div class="acts2"><button type="button" class="btn sm" data-go="saved">See them in Saved</button>' + r.files.map((i) => (has(i, "move") ? fileAct("move", i, "Move…") : "") + (gone(i) ? fileAct(gone(i), i, "Delete all…") : "")).join("") + "</div>" + pathsOf(r.files, r.key);
          if (r.key === "files") return r.files.map((i) => '<div class="pair"><span>' + esc(roleName(i) + (i.model || i.owner ? ", " + (i.model || i.owner) : "")) + "</span><b>" + size(fileBytes(i)) + "</b><span>" + (has(i, "move") ? fileAct("move", i, "Move…") : "") + (gone(i) ? fileAct(gone(i), i, "Delete…") : "") + "</span></div><p class=\"fine\">" +
            [i.note ? esc(i.note.replace(/^./, (c) => c.toUpperCase())) + "." : "", i.unused ? LOSES[i.role] || "" : ""].filter(Boolean).join(" ") + "</p>").join("") + pathsOf(r.files, r.key);
          if (r.key === "add") return ((found && found.models) || []).map((f) => '<div class="pair"><span>' + esc(f.name) + "<small>" + [esc(place(f.drive)), stateText(f.state, f.drive), f.verdict === "converts" ? "converted once first" : ""].filter(Boolean).join(", ") + "</small></span><b>" + size(f.bytes) +
            '</b><span><button type="button" class="link sm" data-key="add:' + esc(f.path) + '" data-madd="' + esc(f.path) + '" aria-label="' + esc("Add " + f.name) + '">Add</button></span></div>').join("") + "<p>Adding one leaves its files where they are.</p>";
          return "<p>" + sheetDrives(libraryRows()).map((d) => { const i = d.items.find((x) => x.of === "other"); return i ? amount(i.gb) + " on " + esc(place(d.name)) : ""; }).filter(Boolean).join(" and ") + ". Origami never touches these.</p>";
        }
        // The list beside the sheets. The open model's detail holds the hot copy's card (`#experts`), which waits in `#dock` while
        // the list is redrawn; nothing is redrawn under a slider being dragged.
        let dragging = false;
        $("experts").addEventListener("pointerdown", (event) => { if (event.target.type === "range") dragging = true; });
        ["pointerup", "pointercancel"].forEach((type) => document.addEventListener(type, () => { if (dragging) { dragging = false; modelList(); } }));
        function modelList() {
          if (dragging) return;
          const word = (m) => { const o = m.origami || {}, state = stateText(o.availability, o.drive); return [runs(m) ? ["ready", "busy"].includes(liveState) ? "Loaded" : live.chip || "Loading" : state ? state.replace(/^./, (c) => c.toUpperCase()) : o.setting === modelInitial && liveState === "stopped" ? "Loads when you start Origami" : "Ready to load", o.variant_of ? "replies differ from exact" : ""].filter(Boolean).join(", "); };
          const rows = libraryRows(); let html;
          if (clearing) {
            const list = files().filter(canClear);
            html = list.map((i) => '<div class="clear"><span>' + esc((i.model ? nice(i.model).name + ", " : "") + roleName(i).toLowerCase()).replace(/^./, (c) => c.toUpperCase()) + "<small>" + esc((i.unused ? "Not used. " : "") + (LOSES[i.role] || "Nothing Origami reads is lost.")) + "</small></span><b>" + size(fileBytes(i)) + "</b>" + fileAct(gone(i), i, "Clear…", "btn sm") + "</div>").join("") || '<p class="empty">Nothing: every file here is in use.</p>';
          } else html = rows.map((r) => { const on = openRow === r.key; return '<button type="button" class="row" data-row="' + esc(r.key) + '" data-key="row:' + esc(r.key) + '" aria-expanded="' + on + '"><span class="sw" style="background:' + (on ? PAPER.lit : r.fill) + '"></span><span>' + esc(r.name) + "<small>" + esc(r.m ? word(r.m) : r.note) + '</small></span><span class="gb">' + (r.bytes ? size(r.bytes) : "") + "</span></button>" + (on ? '<div class="more">' + rowDetail(r) + "</div>" : ""); }).join("") +
            (models.length ? "" : '<p class="empty">No model added yet: a folder, a .gguf file, or a Hugging Face name to download.</p>') + (found && found.searching && !(found.models || []).length ? '<p class="fine">Looking for models on this Mac…</p>' : "");
          if (drawn["model-list"] !== html) {
            const card = $("experts"), focus = document.activeElement, inside = focus && card.contains && card.contains(focus) ? focus : null;
            $("dock").appendChild(card); swap("model-list", html);
            const slot = $("model-list").querySelector("[data-dock]"); if (slot) { slot.appendChild(card); trim(card); }
            if (inside) inside.focus({ preventScroll: true });
          }
          // The card's readings are the loaded model's: beside another model only the chooser stands.
          $("x-now").hidden = !xFrom || xOpen && xModel !== xLoaded();
        }
        function showLibrary() {
          const all = files(), free = ((storageMap && storageMap.drives) || []).reduce((n, d) => n + (d.free_bytes || 0), 0), clear = all.filter(canClear).reduce((n, i) => n + fileBytes(i), 0);
          $("storage-total").textContent = !storageMap ? "Models" : clearing ? size(clear) + " can go without losing a model" : "Origami uses " + size(all.reduce((n, i) => n + fileBytes(i), 0)) + ", and " + size(free) + " is free";
          $("library-sub").textContent = !storageMap ? "" : clearing ? "Your chats stay in your apps, and Origami asks before each." : "Each square is a drive, cut to true size. Touch a piece to see what it is.";
          $("library-clear").textContent = clearing ? "Back" : "What can I clear?"; $("library-clear").setAttribute("aria-pressed", String(clearing));
          modelList(); drawSheets(); gate();
        }
        // A found model that runs as it is is added at once; one that converts first shows what that writes.
        function addFound(path, button) {
          const f = ((found && found.models) || []).find((x) => x.path === path);
          if (f && f.verdict === "converts") return openAdd(path);
          startJob({ kind: "add", source: path }, button);
        }
        const loadChosen = async (setting) => { if (await chooseModel(setting)) { $("model").value = modelChoice; await apply(true, false, true); } };
        $("model-list").addEventListener("click", (event) => {
          const b = event.target.closest && event.target.closest("button"), d = b && b.dataset;
          if (!b || b.disabled) return;
          if (d.row) return openPiece(d.row);
          if (d.sact) return storageAction(d.sact, d.path, b);
          if (d.xopen) return openCopy(d.xopen);
          if (d.go) return chooseWorkspace(d.go);
          if (d.madd) return addFound(d.madd, b);
          if (d.mload) loadChosen(d.mload);
        });
        // The one next action where no model runs (stopped has its own button): on a first run what Origami found, the setup
        // steps, or your own file; a model added but not loaded yet.
        function showFirst(s) {
          const none = noticeKind === "missing", list = (found && found.models) || [];
          const button = (attrs, label, primary) => '<button type="button" class="btn' + (primary ? " main" : "") + '" ' + attrs + ">" + label + "</button>";
          let html = "";
          const there = models.filter((m) => !(m.origami && m.origami.availability === "missing"));
          // The newcomer's path, the step at hand lit and the ones after it dim with what they wait for.
          const path = (at) => '<ol class="path">' + [["Add a model", "on this Mac or downloaded"], ["Load it", "after it is added"], ["Connect an app", "once it runs"]].map((step, i) =>
            "<li" + (i < at ? ' data-done=""' : i === at ? ' data-on=""' : "") + "><b>" + step[0] + "</b><span>" + (i < at ? "done" : i === at ? "now" : step[1]) + "</span></li>").join("") + "</ol>";
          if (s.status === "stopped") html = "";
          else if (none && reloading) html = "";
          else if (none && there.length) html = path(1) + "<p>No model is loaded.</p>" + '<div class="acts">' + there.slice(0, 3).map((m, i) => button('data-key="load:' + esc(m.origami ? m.origami.setting : m.id) +
            '" data-mload="' + esc(m.origami ? m.origami.setting : m.id) + '"', "Load " + esc(nice(m.id).name), !i)).join("") + "</div>";
          else if (none) html = path(0) + "<p>" + (list.length ? "No model added yet. Origami found " + (list.length === 1 ? "one" : list.length) + " on this Mac." : found && found.searching ? "No model yet. Looking on this Mac…"
            : "No model yet. Set up this Mac, or choose your own.") + '</p><div class="acts">' +
            list.slice(0, 3).map((f, i) => button('data-key="add:' + esc(f.path) + '" data-madd="' + esc(f.path) + '"', "Add " + esc(f.name) + ", " + Math.round(f.bytes / 1e9) + " GB", !i)).join("") +
            button('data-key="wizard" data-first="wizard"', "Set up this Mac…", !list.length) +
            button('data-key="own" data-first="own"', "Choose a file or folder…") + "</div>";
          $("first").hidden = !html; swap("first", html);
        }
        $("first").addEventListener("click", (event) => {
          const b = event.target.closest && event.target.closest("button");
          if (!b || b.disabled) return;
          if (b.dataset.first === "own") return openAdd("");
          if (b.dataset.first === "wizard") return openWizard();
          if (b.dataset.madd) return addFound(b.dataset.madd, b);
          if (b.dataset.mload) loadChosen(b.dataset.mload);
        });
        // The first-time setup: the steps `origami setup` asks, from the same description (`GET v1/setup`), each with this
        // Mac's default chosen; Set up runs the choices as a job (`origami setup --answer …`). Starting at login and the test
        // request are Terminal's: the dashboard's own server already runs.
        let wizardPlan = null;
        async function openWizard() {
          const box = $("wizard"); box.hidden = false; swap("wizard", "<p>Looking at this Mac…</p>");
          let plan = null;
          try { const r = await api("v1/setup"); if (r.ok) plan = await r.json(); } catch (error) {}
          if (!plan || !plan.steps) { swap("wizard", "<p>Could not read the setup steps.</p>"); return; }
          wizardPlan = plan;
          const note = (t) => '<span class="note">' + esc(t) + "</span>";
          swap("wizard", plan.steps.map((s, n) => '<fieldset data-step="' + esc(s.id) + '"><legend>' + (n + 1) + ". " + esc(s.title) + (s.now ? note("Now: " + s.now) : "") + "</legend>" +
            s.lines.map((l) => "<p>" + esc(l) + "</p>").join("") +
            (s.terminal_only ? "<p>In Terminal, <code>origami setup</code> asks this.</p>" : s.id === "mac" ? "" :
              s.choices.map((c) => '<label><input type="radio" name="w-' + esc(s.id) + '" value="' + esc(c.id) + '"' + (c.id === s.default ? " checked" : "") + "> " + esc(c.label) +
                (c.recommended ? ", recommended" : "") + (c.detail ? note(c.detail) : "") + "</label>").join("") +
              (s.custom ? '<input type="text" data-custom="' + esc(s.id) + '" placeholder="owner/name, a .gguf file or a model folder" aria-label="Another build of ' + esc(s.title) + '">' : "")) +
            "</fieldset>").join("") + '<div class="acts2"><button type="button" class="btn main sm" data-wizard="go">Set up</button><button type="button" class="link sm" data-wizard="close">Close</button></div><p class="note" id="wizard-note" role="status"></p>');
        }
        // The choice of each step the page asks (its default where none is picked); a custom build as `custom:<source>`.
        function wizardAnswers() {
          const answers = {}, box = $("wizard");
          for (const s of (wizardPlan && wizardPlan.steps) || []) {
            if (s.terminal_only || s.id === "mac") continue;
            const picked = box.querySelector('input[name="w-' + s.id + '"]:checked'), custom = box.querySelector('input[data-custom="' + s.id + '"]');
            answers[s.id] = picked ? picked.value : s.default;
            if (answers[s.id] === "custom") answers[s.id] = custom && custom.value.trim() ? "custom:" + custom.value.trim() : "skip";
          }
          return answers;
        }
        $("wizard").addEventListener("click", (event) => {
          const b = event.target.closest && event.target.closest("button");
          if (!b || b.disabled) return;
          if (b.dataset.wizard === "close") { $("wizard").hidden = true; return; }
          if (b.dataset.wizard === "go") startJob({ kind: "setup", answers: wizardAnswers() }, b, $("wizard-note"));
        });
        // A .gguf can be a model of its own or, read beside an exact model already added, that model's low-bit experts
        // (`origami model add <experts.gguf> --base <model>`): the choice shows for a .gguf once there is a model to base it on.
        function baseChoices(source) {
          const exact = models.filter((m) => m.origami && m.origami.setting && !m.origami.variant_of), offer = /\.gguf$/i.test(source) && exact.length > 0;
          $("add-base-row").hidden = !offer;
          if (!offer) { $("add-base").value = ""; return false; }
          const html = '<option value="">A model of its own</option>' + exact.map((m) => '<option value="' + esc(m.origami.setting) + '">Low-bit experts for ' + esc(named(m)) + "</option>").join("");
          if (baseChoices.html !== html) { const kept = $("add-base").value; $("add-base").innerHTML = baseChoices.html = html; $("add-base").value = kept; }
          return true;
        }
        function baseChosen() {
          const name = settingName($("add-base").value);
          $("add-source").setAttribute("aria-invalid", "false"); $("add-to").hidden = true; addFits = true;
          $("add-info").textContent = "Reads its experts from this file and everything else from " + name + ", after checking both are the same model. Nothing is copied or converted. Its replies differ from exact; " + name + " itself stays exact.";
          $("add-go").hidden = false; $("add-go").textContent = "Add the low-bit variant";
        }
        function events(s) {
          const list = (s.events || []).slice().reverse();
          swap("events", list.length ? '<div class="events">' + list.map((e) => '<div><time datetime="' + esc(e.time) + '">' + clock(e.time) + "</time><span>" + esc(e.text) + "</span></div>").join("") + "</div>" : '<p class="empty">Nothing yet.</p>');
        }

        // What the model that serves says is coming: a reload after the current reply (the page stays on that model, not a
        // loading screen, until it stops), and saved prompts paused for lack of disk.
        function banner(s) {
          const paused = s.prompt_cache && s.prompt_cache.saves_paused, lines = [];
          if (s.pending) lines.push("The model will " + s.pending + ". It keeps serving until then.");
          if (paused) lines.push(paused.charAt(0).toUpperCase() + paused.slice(1) + ".");
          $("banner").hidden = !lines.length; $("banner-text").textContent = lines.join(" ");
        }
        let setupFor = null;
        // The page's foot: the version and the machine it runs on.
        function foot(s) {
          const mac = s.mac;
          $("footer").textContent = ["Origami " + (s.version || ""), mac ? mac.gpu + ", " + Math.round(mac.memory_bytes / GIB) + " GB" : "", dashboard && dashboard.host ? dashboard.host : ""].filter(Boolean).join(", ");
          versionSeen(s.version);
        }
        function render(s) {
          banner(s);
          // A stopped answer from before this page's Start is not the news (the next one says loading).
          if ((s.status === "stopped" || s.status === "stopping") && reloading && reloadBy === "power" && Date.now() - reloadAt < 5000) return;
          notice(s);
          if (s.status === "unavailable") {
            status = s; live(s); showNow(s); $("basis").textContent = "The model is not answering."; showHealth(s); gate(); return;
          }
          // Stopped or stopping: the front answers; the setup greys out (`gate`), and once stopped the memory strip shows what came back.
          if (s.status === "stopped" || s.status === "stopping") {
            if (reloading) { reloading = false; $("model-note").textContent = ""; }
            $("apply-note").textContent = ""; if ($("sm-note").textContent !== SM_HELD) $("sm-note").textContent = "";
            status = s; live(s); expertsCard(null); showNow(s); showHealth(s); foot(s);
            if (s.status === "stopped" && setupFor !== "stopped") {
              // Dials this page never drew (it opened on a stopped Origami) stay out of sight until Start.
              const drawn = !!initial;
              setupFor = "stopped"; setupUnavailable("Stopped: Start loads the model again."); loadModels();
              if (dashboard && dashboard.saved_settings) {
                familySetup({ settings: dashboard.saved_settings }); syncedRevision = null; syncSaved();
                $("tune").hidden = false;
              } else if (!drawn) $("tune").hidden = true;
            }
            return;
          }
          // No model runs (none yet, or one that did not start, answered by the front or by a Qwen child that failed while it
          // loaded): the menu and Apply still work, through the front.
          if (s.status === "failed") {
            // The reload ends here when it failed (a failed answer from before it, within a few seconds, does not count).
            // A Start that failed says so in the notice; the header's button is then Stop again, without a mark.
            if (reloading && (reloadSeen || Date.now() - reloadAt > 5000)) { reloading = false; if (reloadBy !== "power") failed($(reloadBy), true); $("model-note").textContent = ""; $("apply-note").textContent = ""; $("health-note").textContent = ""; }
            status = s; live(s); expertsCard(null); showNow(s); showHealth(s);
            if (setupFor !== "failed") {
              setupFor = "failed"; setupUnavailable("The dials show once a model runs."); setNoModel(true); loadModels();
              if (dashboard && dashboard.saved_settings && dashboard.configured_model) {
                familySetup({ settings: dashboard.saved_settings }); syncedRevision = null; syncSaved();
                $("tune").hidden = false; $("setup-empty").hidden = true;
              }
            }
            foot(s);
            return;
          }
          // Between two model processes the front answers alone: only the live strip changes.
          if (s.status !== "ready" && (!s.model || typeof s.model !== "object")) { live(s); return; }
          foot(s);
          status = s;
          live(s); prompts(s); expertsCard(s); events(s); showSampling(s); showSelfTune(s); showNow(s); showHealth(s);
          if (ready) { showSpeed(); showEffects(); }
          // The setup loads once per model start (a reload starts a new one).
          const settled = !reloading || reloadSeen || !s.pending && Date.now() - reloadAt > 20000;
          const started = s.status === "ready" && settled ? (generation || (s.model ? s.model.fingerprint || s.model.name : "ready")) : null;
          // The chip follows at once when the setup ends a reload.
          if (started && started !== setupFor) { setupFor = started; setNoModel(false); loadModels().then(() => { if (!conflict) return loadSetup(s); }).then(() => live(status)); }
        }

        // "Connect an app": the base URL, the model apps send, and Pi's models.json block, from the listing apps read
        // (`v1/models`: its first entry is the name requests reach, with the levels it tells apart).
        async function loadConnect() {
          let m = null;
          try { const response = await api("v1/models"); if (response.ok) m = ((await response.json()).data || [])[0] || null; } catch (error) {}
          const can = (m && m.capabilities) || ["thinking"], id = m ? m.id : "origami", context = (m && m.context_length) || 8192, thinks = can.includes("thinking");
          const efforts = (m && m.reasoning_efforts) || ["none", "low", "medium", "high", "max"];
          setEfforts(efforts);
          // Pi offers the model's distinct levels, each once (Origami still takes every name).
          const levels = Object.fromEntries([["off", "none"], ...efforts.filter((n) => n !== "none").map((n) => [n, n])]);
          const model = { id, name: "Origami", reasoning: thinks, ...(thinks ? { thinkingLevelMap: levels } : {}),
            input: can.includes("vision") ? ["text", "image"] : ["text"], contextWindow: context, maxTokens: Math.floor(context / 2) };
          // A server with a key: Pi reads it from the environment, so the page never prints it.
          const pi = { providers: { origami: { baseUrl: v1Base(), api: "openai-completions", apiKey: apiKey ? "$ORIGAMI_API_KEY" : "origami",
            compat: { supportsReasoningEffort: true, thinkingFormat: "openai", maxTokensField: "max_tokens" }, models: [model] } } };
          $("c-url").textContent = v1Base(); $("c-model").textContent = id; $("c-pi").textContent = JSON.stringify(pi, null, 2);
          $("c-key").textContent = apiKey ? "this server's key" : "anything";
        }
        $("connect").addEventListener("click", async (event) => {
          const button = event.target.closest && event.target.closest("[data-copy]");
          if (!button) return;
          copy($(button.dataset.copy), $("connect-note"));
        });
        // The clipboard needs a secure page (this Mac's own address); elsewhere the text is selected to copy by hand.
        async function copy(node, note) {
          try { await navigator.clipboard.writeText(node.textContent); note.textContent = "Copied."; }
          catch (error) { getSelection().selectAllChildren(node); note.textContent = local() ? "Selected: press ⌘C to copy." : "Selected: copy it from the menu."; }
        }

        // The key asked for: kept in this browser, tried at once.
        let keyUsing = false;
        async function useKey() {
          const key = $("keyask-input").value.trim();
          if (!key) { $("keyask-note").textContent = "Paste the key first."; $("keyask-input").focus(); return; }
          apiKey = keyStore(key); keyUsing = true; hold($("keyask-use"), true, true);
          await refresh();
          keyUsing = false; hold($("keyask-use"), false);
          if (!$("keyask").hidden) refresh();
        }
        $("keyask-use").addEventListener("click", useKey);
        $("keyask-input").addEventListener("keydown", (event) => { if (event.key === "Enter") useKey(); });

        // Access: who reaches Origami (`listen`, applied when Origami restarts, which a launchd service does from here) and,
        // on this network, the address other devices open; this Mac alone is sent the key and the QR code with it.
        async function loadAccess() {
          const expected = revision;
          try {
            const response = await api("v1/lan"), fresh = await response.json();
            if (!response.ok || expected !== revision) return;
            const editing = Object.keys(accessChanges()).length > 0, previous = access;
            access = editing ? { ...fresh, listen: previous.listen, key_required: previous.key_required } : fresh;
            showAccess(editing);
            if ($("c-url").textContent && $("c-url").textContent !== v1Base()) loadConnect();
          } catch (error) {}
        }
        const listenChoice = () => $("acc-lan").checked ? "lan" : "local";
        const keyChoice = () => !access || access.key_setting === "api_key" ? null : $("acc-key").checked;
        function accessChanges() {
          if (!access) return {};
          const body = {}, listen = listenChoice(), key = keyChoice();
          if (listen !== access.listen) body.listen = listen;
          if (listen === "lan" && key !== null && key !== access.key_required) body.lan_key = key ? "on" : "off";
          return body;
        }
        function showAccess(keepChoice) {
          const a = access;
          if (!a) return;
          if (!keepChoice) { $("acc-" + a.listen).checked = true; $("acc-key").checked = a.key_required; }
          const lan = listenChoice() === "lan", apiKeySet = a.key_setting === "api_key";
          $("acc-key-row").hidden = !lan;
          $("acc-key").disabled = apiKeySet;
          $("acc-key-hint").textContent = apiKeySet ? "This server has an API key (api_key), which every app and device sends." : "Without it, anything on this network can use Origami and change its settings.";
          // Saved but not applied: the socket is opened once, when Origami starts.
          const pending = a.listen !== a.listening;
          if (restarting && (!pending || Date.now() - restartSince > 90000)) { restarting = false; $("acc-note").textContent = pending ? "Origami has not restarted yet; restart it to apply the change." : a.listening === "lan" ? "Origami is on this network now." : "Only this Mac reaches Origami now."; }
          $("acc-restart").hidden = !pending || !a.restart;
          if (pending && !restarting) $("acc-note").textContent = "Saved. " + (a.listen === "lan" ? "Other devices reach Origami" : "Only this Mac reaches Origami") + " once it restarts" +
            (a.restart ? ": Restart Origami now, or it applies at its next start." : ". Restart origami serve, or the app that runs it, to apply it.") + (a.listen === "local" && !local() ? " This device then loses its connection." : "");
          const open = a.listening === "lan" && (a.urls || []).length > 0, remote = !local();
          $("acc-local-hint").textContent = lan ? "Apps on this Mac, and your phone, tablet or other computers on the same network." : remote ? "Only apps on this Mac. This device then loses its connection." : "Only apps on this Mac. Nothing on the network reaches it.";
          $("acc-open-box").hidden = !open;
          if (open) {
            const url = a.urls[0] + (a.key ? "#key=" + encodeURIComponent(a.key) : "");
            // Another device that got in holds the key already: it may copy it for its home-screen app, which has its own storage.
            const key = a.key || (remote && a.key_required ? apiKey : "");
            $("acc-open-head").textContent = remote ? "This device" : "Open it on another device";
            $("acc-url").textContent = url;
            // 100.64.0.0/10 is the shared range Tailscale gives its devices.
            $("acc-more").textContent = a.urls.slice(1).map((u) => /^http:\/\/100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./.test(u) ? u + " (Tailscale or another VPN)" : u).join("\n");
            $("acc-more-row").hidden = a.urls.length < 2;
            $("acc-key-show").hidden = !key; $("acc-keytext").textContent = key;
            $("acc-qr").hidden = !a.qr; if (a.qr) { $("acc-qr").src = a.qr; $("acc-qr").alt = "QR code of " + url; }
            $("acc-open-hint").textContent = remote ? (key ? "Copy the key before Add to Home Screen: the home-screen app keeps its own storage and asks for the key once." : "Other devices open the same address.")
              : a.qr ? "Scan the code with the camera of an iPad or a phone on the same network, or type the address into its browser" +
              (a.key ? " and paste the key when it asks." : ".") : a.key_required ? "Open the address there and paste the key, which shows on the Mac itself." : "Open the address there.";
          }
          gate();
        }
        // Sampling: the defaults a request without its own values gets, per mode (`defaults.sampling` in v1/status), the model's
        // recommendation, and a custom set for every mode (`sampling custom` and its five values) with `sampling_override`.
        const SM_KEYS = ["temperature", "top_p", "top_k", "min_p", "presence_penalty"];
        const SM_MODES = ["thinking", "non_thinking", "tools"], SM_NAMES = ["Creativity", "Word pool", "Shortlist", "Minimum chance", "Repetition brake"];
        const smNumber = (v) => String(+(+v).toFixed(2));
        const smText = { temperature: smNumber, top_p: (v) => +v >= 1 ? "1, every word" : smNumber(v), top_k: (v) => +v ? fmt.format(v) + " words" : "No limit",
          min_p: (v) => +v ? smNumber(v) : "None", presence_penalty: (v) => +v ? smNumber(v) : "Off" };
        const SM_SOURCES = { "generation_config.json": "What its generation_config.json names, over Origami's general defaults for the rest.",
          "GGUF metadata": "What its GGUF file names, over Origami's general defaults for the rest." };
        const SM_HELD = "Set by the command that started Origami.";
        function showSampling(s) {
          const d = s && s.defaults, set = (s && s.settings) || {};
          if (!d || !d.sampling || !d.sampling_recommended) return;
          // The values are the running model's: another one picked in the menu gets its own once it runs.
          const name = s.model && typeof s.model === "object" && s.model.name;
          const custom = d.sampling.source === "custom";
          $("sm-hint").textContent = custom ? " Now your own values." : " Now as the model's makers advise.";
          const launched = ["sampling", "sampling_override"].concat(SM_KEYS).some((k) => set[k] && (set[k].source === "flag" || set[k].source === "env"));
          const seen = JSON.stringify([d.sampling, d.sampling_recommended, d.sampling_override, launched]);
          if (seen === smSeen || conflict || dashboard && smSaved && Object.keys(samplingChanges()).length) return;
          smSeen = seen;
          const rec = d.sampling_recommended;
          smSaved = { custom, override: !!d.sampling_override, launched, rec, values: Object.assign({}, (custom ? d.sampling : rec).non_thinking) };
          $("sm-source").textContent = SM_SOURCES[rec.source] || "Its files name none; these are Origami's general defaults.";
          // In the dials' words; the word pool as a bare number, which fits a phone's column.
          $("sm-table").innerHTML = SM_KEYS.map((k, i) => "<tr><td>" + SM_NAMES[i] + "</td>" + SM_MODES.map((mode) => '<td class="r">' + esc((k === "top_p" ? smNumber : smText[k])(rec[mode][k])) + "</td>").join("") + "</tr>").join("");
          $("sm-custom").checked = custom; $("sm-recommended").checked = !custom; $("sm-override").checked = smSaved.override;
          smShow(smSaved.values);
          if (launched) $("sm-note").textContent = SM_HELD; else if ($("sm-note").textContent === SM_HELD) $("sm-note").textContent = "";
        }
        function smShow(values) {
          smValues = Object.assign({}, values);
          for (const k of SM_KEYS) { const input = $("sm-" + k); input.value = String(smValues[k]); smDraw(k); }
          gate();
        }
        function smDraw(k) {
          const input = $("sm-" + k), min = +input.min, max = +input.max;
          $("o-sm-" + k).textContent = smText[k](smValues[k]);
          const at = (v) => (100 * (Math.min(max, Math.max(min, +v)) - min) / (max - min));
          input.style.setProperty("--fill", at(smValues[k]) + "%");
          // Custom: where the model's own value (the Not thinking column) sits on the slider.
          const mark = $("m-sm-" + k), rec = smSaved && $("sm-custom").checked ? smSaved.rec.non_thinking[k] : null;
          mark.hidden = rec == null;
          if (rec == null) return;
          const left = at(rec);
          // The arrow sits on the value: the words run right of it on the slider's left half, left of it on the right half.
          mark.textContent = left < 50 ? "↑ the model's " + smText[k](rec) : "the model's " + smText[k](rec) + " ↑";
          mark.style.marginLeft = left + "%"; mark.style.transform = left < 50 ? "none" : "translateX(-100%)";
        }
        // What Apply saves: the choice, all five values with Custom (one set for every mode), and the override.
        function samplingChanges() {
          if (!smSaved) return {};
          const out = {}, custom = $("sm-custom").checked, override = $("sm-override").checked;
          if (custom !== smSaved.custom) out.sampling = custom ? "custom" : "recommended";
          if (custom) for (const k of SM_KEYS) if (!smSaved.custom || +smValues[k] !== +smSaved.values[k]) out[k] = smNumber(smValues[k]);
          // Back to the recommendation: the custom values go too.
          if (!custom && smSaved.custom) for (const k of SM_KEYS) out[k] = "";
          if (override !== smSaved.override) out.sampling_override = String(override);
          return out;
        }
        SM_KEYS.forEach((k) => $("sm-" + k).addEventListener("input", () => { smValues[k] = +$("sm-" + k).value; smDraw(k); gate(); }));
        $("sm-choice").addEventListener("change", () => {
          // Custom starts from what the dials show; the recommendation shows its values again.
          if (smSaved && !$("sm-custom").checked) smShow(smSaved.rec.non_thinking); else { SM_KEYS.forEach(smDraw); gate(); }
        });
        $("sm-override").addEventListener("change", () => gate());
        $("sm-reset").addEventListener("click", () => { $("sm-recommended").checked = true; $("sm-custom").checked = false; if (smSaved) smShow(smSaved.rec.non_thinking); $("sm-note").textContent = ""; });
        $("acc-listen").addEventListener("change", () => showAccess(true));
        $("acc-key").addEventListener("change", () => gate());
        $("acc-save").addEventListener("click", async () => {
          const body = accessChanges();
          if (!Object.keys(body).length) return;
          applying = "acc-save"; gate();
          let ok = false;
          try {
            const response = await post("v1/config", body), result = await response.json();
            ok = response.ok;
            if (ok) {
              access = { ...access, listen: body.listen || access.listen, key_required: body.lan_key ? body.lan_key !== "off" : access.key_required };
              if (result.revision) revision = result.revision;
            }
            $("acc-note").textContent = ok ? "Saved." : (result.error && result.error.message) || "Not saved.";
          } catch (error) { $("acc-note").textContent = "Could not reach Origami."; }
          applying = null; failed($("acc-save"), !ok); gate();
          if (ok) await loadAccess();
        });
        $("acc-restart").addEventListener("click", async () => {
          applying = "acc-restart"; gate();
          let ok = false;
          try {
            const response = await post("v1/restart", {});
            ok = response.ok;
            if (ok) { restarting = true; restartSince = Date.now(); $("acc-note").textContent = "Restarting; this page reconnects in a moment" + (access.listen === "lan" || local() ? "." : ", from this Mac only."); }
            else { const result = await response.json(); $("acc-note").textContent = (result.error && result.error.message) || "Origami did not restart."; }
          } catch (error) { $("acc-note").textContent = "Could not reach Origami."; }
          applying = null; failed($("acc-restart"), !ok); gate();
        });
        $("acc-open-box").addEventListener("click", (event) => {
          const button = event.target.closest && event.target.closest("[data-copy]");
          if (button) copy($(button.dataset.copy), $("acc-copy-note"));
        });

        let failures = 0, timer = null, last = null;
        async function refresh() {
          if (pollBusy) return;
          pollBusy = true;
          const seq = ++pollSeq;
          try {
            let response = await api("v1/dashboard");
            if (response.status === 404) response = await api("v1/status");
            if (response.status === 409) return;
            offline = response.status === 401;
            if (response.status === 401) {
              $("chip").dataset.state = "down"; $("chip-text").textContent = "Needs its key";
              $("page").hidden = true;
              if ($("keyask").hidden) { $("keyask").hidden = false; if (!apiKey) $("keyask-input").focus(); }
              const tried = !!apiKey && !keyUsing;
              $("keyask-input").setAttribute("aria-invalid", String(tried));
              $("keyask-note").textContent = tried ? "That key was not accepted. Paste the one the Mac shows now." : "";
              gate();
            // A 503 means every connection is in use (a busy 256K server) or the model is starting: keep the last view and ask again.
            } else if (response.status === 503) {
              const body = await response.json().catch(() => ({}));
              if (["failed", "stopped", "stopping"].includes(body.status)) render(body);
              else if (body.status) { setupFor = null; live(body); }
            } else {
              if (!response.ok) throw Error("No current state");
              last = await response.json(); failures = 0; observed = Date.now();
              if (last.dashboard) acceptSnapshot(last.dashboard);
              if (["loading", "stopping", "unavailable"].includes(last.status)) setupFor = null;
              // A model busy reading a long prompt can miss one status read: the page says so only when the next one fails too.
              unanswered = last.status === "unavailable" ? unanswered + 1 : 0;
              if (unanswered === 1 && status && status.status === "ready") return;
              // The first status asked for after the drives were saved: their list is rebuilt from it.
              if (xSavedAt != null && seq > xSavedAt) { xSavedAt = null; xPlaces = null; }
              render(last);
              if (last.dashboard) { front = true; showJob(last.dashboard.job); }
              if (Date.now() - auxAt > 60000) { auxAt = Date.now(); loadModels(); loadFolders(); loadAccess(); loadConnect(); }
              // A scan reads every drive: only for the view that shows it, after a change (`storageAt = 0`) or a failed one.
              if ((workspace === "library" || workspace === "saved") && (!storageAt || !storageMap && Date.now() - storageAt > 20000)) { storageAt = Date.now(); loadStorage(); }
              syncSaved(); gate();
            }
            // A key that was missing or wrong now works: what the first loads could not read comes in.
            if (response.status !== 401 && !$("keyask").hidden) { $("keyask").hidden = true; $("page").hidden = false; $("keyask-note").textContent = ""; loadFolders(); loadStorage(); }
            if (restarting) loadAccess();
            if (!dashboard) {
              const jobs = await api("v1/jobs"); front = jobs.ok;
              if (jobs.ok) showJob((await jobs.json()).job);
            }
          } catch (error) {
            failures += 1; offline = true;
            $("chip").dataset.state = "down"; $("chip-text").textContent = "Not reachable";
            $("basis").textContent = "No current measurement."; stage(); gate();
          }
          finally {
            pollBusy = false; clearTimeout(timer);
            if (!document.hidden) timer = setTimeout(refresh, failures ? Math.min(10000, 2000 * failures) : reloading ? 1000 : quiet() ? 5000 : 2000);
          }
        }
        // Nothing moves on the page: the model is ready, with no request, reload or job.
        const quiet = () => liveState === "ready" && !!last && !(last.requests && last.requests.current) && !(last.queue && last.queue.queued) && !last.pending && !running();
        document.addEventListener("visibilitychange", () => { if (!document.hidden) { if (workspace === "library" || workspace === "saved") storageAt = 0; refresh(); } });
        window.addEventListener("resize", () => { clearTimeout(redraw.t); redraw.t = setTimeout(redraw, 120); });
        ["context", "quality", "reasoning"].forEach((id) => $(id).addEventListener("input", () => dialMoved(id)));
        $("memory").addEventListener("input", () => { autoMemory = false; dialMoved("memory"); });
        // Automatic is where the control returns to in one press; only moving the slider sets a limit.
        $("auto").addEventListener("click", () => { if (autoMemory) return; autoMemory = true; if (base) { const at = Math.round(base.memory.cap_bytes / GB); $("memory").value = String(Math.max(0, memoryStops.findIndex((g) => g >= at))); } dialMoved("memory"); });
        // Add a model…: the panel in the Models view, with a source to check or empty to type one.
        function openAdd(source) {
          chooseWorkspace("library");
          $("add").hidden = false; $("add-row").hidden = false; $("add-open").setAttribute("aria-expanded", "true"); addSource = ""; $("add-info").textContent = ""; $("add-go").hidden = true;
          // Opened empty, it is empty: not the source an earlier press left in it.
          $("add-source").value = source || "";
          if (source) checkSource(source);
          $("add-source").focus();
        }
        // Whether the choice was taken (a found model or Add a model… opens the add panel instead).
        async function chooseModel(value) {
          $("model-note").textContent = "";
          if (value === "add") { openAdd(""); return false; }
          if (value.startsWith("found:")) { chooseWorkspace("library"); $("add").hidden = false; $("add-row").hidden = true; checkSource(value.slice(6)); return false; }
          if (dirty() && value !== modelChoice && !(await ask("Discard unsaved settings before choosing another model?", "Discard them", { danger: true }))) { $("model").value = modelChoice; return false; }
          if (dirty()) { rebase(); syncedRevision = null; syncSaved(); }
          closeAdd(); modelChoice = value; modelByJob = false; redrawDials();
          return true;
        }
        $("model").addEventListener("change", (event) => { chooseModel(event.target.value); });
        $("add-check").addEventListener("click", () => checkSource($("add-source").value.trim()));
        $("add-source").addEventListener("keydown", (event) => { if (event.key === "Enter" && !checking) checkSource($("add-source").value.trim()); });
        // An edited source drops the check under way for the one before, so its answer cannot bring Add back for it.
        $("add-source").addEventListener("input", () => { addSource = ""; $("add-go").hidden = true; $("add-info").textContent = ""; });
        async function startJob(body, button, note = $("model-note")) {
          body = { ...body, ...(revision ? { revision } : {}) };
          jobPost = body.kind; gate();
          let ok = false, doubt = null;
          try {
            const response = await post("v1/jobs", body), result = await response.json();
            if (!response.ok) { note.textContent = (result.error && result.error.message) || "It did not start."; return; }
            // A low-bit experts file that cannot show it belongs with its base: nothing starts until the person says so.
            ok = true; if (result.confirm) doubt = result.confirm; else { jobLive = jobId(result.job); showJob(result.job); refresh(); }
          } catch (error) { note.textContent = "Could not reach Origami."; }
          finally { jobPost = null; failed(button, !ok); gate(); }
          if (doubt) { if (await ask(doubt + " Add it?", "Add it")) await startJob({ ...body, acknowledged: true }, button, note); else note.textContent = "Not added."; }
        }
        $("add-go").addEventListener("click", async () => { const base = !$("add-base-row").hidden && $("add-base").value;
          // A lossy conversion goes ahead only once agreed to here (`model add --lossy`).
          if (addLossy && !base && !(await ask(addLossy + " Convert it with this loss?", "Convert it"))) { $("add-info").textContent = "Not added."; return; }
          startJob({ kind: "add", source: addSource, ...(base ? { base } : addTo ? { to: addTo } : {}), ...(addLossy && !base ? { lossy: true } : {}) }, $("add-go"), $("add-info")); });
        $("add-base").addEventListener("change", () => checkSource(addSource));
        $("add-open").addEventListener("click", () => { if ($("add").hidden || $("add-row").hidden) openAdd(""); else { closeAdd(); fillPicker(); } });
        $("st-go").addEventListener("click", async () => {
          const mode = $("st-mode").value || "memory";
          if (mode === "memory" && !(await ask(MEMORY_ASK, "Find the limit"))) return;
          tuneBy = "st-go"; $("st-note").textContent = ""; startJob({ kind: "tune", mode, minutes: +$("st-budget").value || undefined, quality_floor: $("st-floor").value || undefined }, $("st-go"), $("st-note"));
        });
        $("add-browse").addEventListener("click", async () => {
          const chosen = await browse("Choose a model: a .gguf file or a model folder", { models: true });
          if (chosen) { $("add-source").value = chosen.path; checkSource(chosen.path); }
        });
        $("add-to").addEventListener("click", async () => {
          const chosen = await browse("Where the model is written", { start: addTo || addDestination });
          if (chosen) { addTo = chosen.path; checkSource(addSource); }
        });
        $("job-button").addEventListener("click", async () => {
          hold($("job-button"), true, true);
          let ok = false;
          try { const response = await api("v1/jobs", { method: "DELETE", headers: { "Content-Type": "application/json" }, body: "{}" }); if (response.ok) { ok = true; showJob((await response.json()).job); } } catch (error) {}
          hold($("job-button"), false); failed($("job-button"), !ok);
        });
        // Stop and unload: a running reply gets its time, then is cancelled (asked first); Start loads the model again.
        async function power(by) {
          const start = liveState === "stopped";
          if (!start && liveState === "busy" && !(await ask("A reply is being written. It gets up to 30 s to finish, then it is cancelled. Stop and unload anyway?", "Stop and unload", { danger: true }))) return;
          applying = by; gate();
          let ok = false;
          try {
            const response = await post(start ? "v1/start" : "v1/stop", {}), result = await response.json().catch(() => ({}));
            ok = response.ok;
            if (!ok) $("model-note").textContent = (result.error && result.error.message) || (start ? "Origami did not start." : "Origami did not stop.");
            else if (start) { reloadStarted("power"); setupFor = null; }
            else render(result);
          } catch (error) { $("model-note").textContent = "Could not reach Origami."; }
          applying = null; failed($(by), !ok); gate(); if (ok) refresh();
        }
        $("power").addEventListener("click", () => liveState === "failed" ? retryNotice() : power("power"));
        $("notice-setup").addEventListener("click", () => chooseWorkspace(noticeGone ? "library" : "settings"));
        async function retryNotice() {
          if (noticeKind === "stopped") return power("notice-retry");
          applying = "notice-retry"; gate();
          let ok = true;
          try {
            if (noticeKind === "found") await Promise.all([loadFound(true), loadModels()]);
            else { ok = (await post("v1/reload", {})).ok; if (ok) reloadStarted("notice-retry"); }
          } catch (error) { ok = false; }
          applying = null; failed($("notice-retry"), !ok); gate(); refresh();
        }
        $("notice-retry").addEventListener("click", retryNotice);
        $("apply").addEventListener("click", () => apply(true));
        $("use-model").addEventListener("click", () => apply(true));
        $("measure").addEventListener("click", async () => {
          measuring = true; gate(); $("basis").textContent = "Timing a short reply…";
          let ok = false;
          try {
            ok = (await post("v1/chat/completions", { model: "origami", stream: false, max_tokens: 96, temperature: 0, reasoning_effort: "none",
              messages: [{ role: "user", content: "In four short steps, explain how a paper crane is folded." }] })).ok;
          } catch (error) { $("basis").textContent = "Could not reach Origami."; }
          measuring = false; gate(); failed($("measure"), !ok); refresh();
        });
        // A saved prompt opened from the list: its text read-only, rename, keep, a system prompt's text edited into a new one
        // (read as `origami save` reads it, the old one removed once it is saved), and delete after a confirmation here.
        let pvEntry = null, pvOpened = null, pvEditing = false;
        $("prompts").addEventListener("click", (event) => {
          const b = event.target.closest && event.target.closest("button"), d = b && b.dataset, entry = (id) => ((status && status.prompt_cache && status.prompt_cache.entries) || []).find((e) => e.id === id) || {};
          if (!b || b.disabled) return;
          if (d.open) return pvOpen(d.open);
          if (d.savedAll) { savedAll = !savedAll; return prompts(status); }
          if (d.sact) return storageAction(d.sact, d.path, b);
          if (d.mload) return loadChosen(d.mload);
          if (d.keep) { const e = entry(d.keep); return promptChange("PATCH", d.keep, { keep: !e.pinned }, e.pinned ? "No longer kept: it makes room for newer ones when needed." : "Kept: it stays until you forget it."); }
          if (d.forget) ask("Forget " + promptName(entry(d.forget)) + "? Its files are deleted; the next message like it is read again.", "Forget it", { danger: true }).then((yes) => { if (yes) promptChange("DELETE", d.forget, null, "Forgotten."); });
        });
        async function pvOpen(id) {
          pvOpened = id; pvEntry = null; pvEdit(false);
          $("pv-confirm").hidden = true; $("pv-actions").hidden = false; $("pv-edit-start").hidden = true;
          $("pv-title").textContent = "Saved prompt"; $("pv-meta").textContent = ""; $("pv-text").textContent = "Reading…"; $("pv-note").textContent = ""; $("pv-name").value = "";
          if (!$("pv").open) $("pv").showModal();
          $("pv-text").setAttribute("aria-busy", "true");
          const e = await pvCall("GET", "v1/prompts/" + encodeURIComponent(id));
          if (pvOpened !== id) return;
          $("pv-text").setAttribute("aria-busy", "false");
          if (e) pvShow(e); else $("pv-text").textContent = "";
          pvLock(!e);
        }
        // While a saved prompt is read or changed, its other actions wait.
        const pvLock = (on) => ["pv-rename", "pv-keep", "pv-edit-start", "pv-delete", "pv-delete-yes", "pv-delete-no"].forEach((id) => { $(id).disabled = on; });
        function pvShow(e) {
          pvEntry = Object.assign(pvEntry || {}, e);
          $("pv-title").textContent = e.name || "Unnamed";
          $("pv-meta").textContent = [e.kind === "system" ? "System prompt" : "Prompt or conversation", fmt.format(e.tokens) + " tokens", disk(e.bytes) + " on disk",
            "used " + ago(e.last_used), e.restores ? "restored " + fmt.format(e.restores) + "×" : "", e.pinned ? "kept" : "", pvEntry.system_whole === false ? "the start of a longer system prompt" : ""].filter(Boolean).join(" · ");
          if (pvEntry.text != null && !pvEditing) $("pv-text").textContent = pvEntry.text;
          $("pv-name").value = e.name || "";
          $("pv-keep").setAttribute("aria-pressed", String(!!e.pinned));
          $("pv-edit-start").hidden = pvEntry.system_text == null;
        }
        function pvEdit(on) {
          pvEditing = on; $("pv-edit").hidden = !on; $("pv-text").hidden = on;
          $("pv-edit-start").textContent = on ? "Save as new" : "Edit text";
          if (!on) return;
          $("pv-edit").value = pvEntry.system_text;
          // A save that stops before the prompt ends (Qwen saves at 256-token steps) shows only its start: say so, or its tail is lost unseen.
          $("pv-note").textContent = (pvEntry.system_whole === false ? "This save holds only the start of the system prompt: the text ends early. " : "")
            + "Saving reads the edited text as a new system prompt, under the name above, and removes this one.";
          $("pv-edit").focus();
        }
        // One request, from `button` (which turns meanwhile, and is marked if it fails); its refusal shows in the dialog. The
        // answer, or null.
        async function pvCall(method, path, body, button) {
          pvLock(true); if (button) button.setAttribute("aria-busy", "true");
          let reply = null;
          try {
            const response = await api(path, body ? { method, headers: { "Content-Type": "application/json", ...(revision && ["v1/config", "v1/hot-copy"].includes(path) ? { "If-Match": revision } : {}) }, body: JSON.stringify(body) } : { method });
            const answer = await response.json();
            if (response.ok) reply = answer; else $("pv-note").textContent = (answer.error && answer.error.message) || "Not done.";
          } catch (error) { $("pv-note").textContent = "Could not reach Origami."; }
          pvLock(false);
          if (button) { button.setAttribute("aria-busy", "false"); failed(button, !reply); }
          return reply;
        }
        const pvPath = () => "v1/prompts/" + encodeURIComponent(pvEntry.id);
        $("pv-rename").addEventListener("click", async () => {
          const name = $("pv-name").value.trim();
          if (!pvEntry || !name || name === pvEntry.name) return;
          const e = await pvCall("PATCH", pvPath(), { name }, $("pv-rename"));
          if (e) { pvShow(e); $("pv-note").textContent = "Renamed."; refresh(); }
        });
        $("pv-name").addEventListener("keydown", (event) => { if (event.key === "Enter" && !pvEditing) $("pv-rename").click(); });
        $("pv-keep").addEventListener("click", async () => {
          if (!pvEntry) return;
          const e = await pvCall("PATCH", pvPath(), { keep: !pvEntry.pinned }, $("pv-keep"));
          if (e) { pvShow(e); $("pv-note").textContent = e.pinned ? "Kept: it is not removed to make room." : "Released: it may be removed to make room."; refresh(); }
        });
        $("pv-edit-start").addEventListener("click", async () => {
          if (!pvEntry) return;
          if (!pvEditing) return pvEdit(true);
          const text = $("pv-edit").value, name = $("pv-name").value.trim();
          if (text === pvEntry.system_text) { $("pv-note").textContent = "The text is unchanged."; return; }
          if (!name) { $("pv-note").textContent = "Give it a name first."; $("pv-name").focus(); return; }
          $("pv-note").textContent = "Reading the new system prompt…";
          const reply = await pvCall("POST", "v1/prompts", { text, name, replace: pvEntry.id }, $("pv-edit-start"));
          if (!reply) return;
          refresh(); await pvOpen(reply.id); $("pv-note").textContent = reply.message;
        });
        $("pv-delete").addEventListener("click", () => { $("pv-actions").hidden = true; $("pv-confirm").hidden = false; $("pv-delete-no").focus(); });
        $("pv-delete-no").addEventListener("click", () => { $("pv-confirm").hidden = true; $("pv-actions").hidden = false; $("pv-delete").focus(); });
        $("pv-delete-yes").addEventListener("click", async () => {
          if (!pvEntry) return;
          const name = pvEntry.name;
          if (!(await pvCall("DELETE", pvPath(), null, $("pv-delete-yes")))) return;
          $("pv").close(); $("prompt-note").textContent = "Deleted " + (name || "the saved prompt") + "."; refresh();
        });
        $("pv-close").addEventListener("click", () => $("pv").close());
        // Escape closes it too; focus goes back to the entry's Open button when the list still has it.
        $("pv").addEventListener("close", () => {
          const back = pvOpened && $("prompts").querySelector('button[data-open="' + CSS.escape(pvOpened) + '"]');
          pvEntry = null; pvOpened = null;
          if (back) back.focus();
        });
        // The folder browser: one dialog for every path the page takes. It resolves with the chosen folder's listing (its path,
        // drive and free space), with `models` a model's {path} (a .gguf file or a checkpoint folder), or null when closed.
        let fsState = null, fsHome = null;
        const local = () => ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
        function browse(title, opts = {}) {
          return new Promise((resolve) => {
            if (fsState) fsDone(null);
            fsState = { resolve, models: !!opts.models, listing: null, from: document.activeElement };
            $("fs-search").value = ""; $("fs-path").value = opts.start || "";
            $("fs-host").textContent = "Folders on " + (dashboard && dashboard.host || "the Origami server");
            fsHome = null;
            $("fs-title").textContent = title; $("fs-new").hidden = true; $("fs-note").textContent = ""; $("fs-list").innerHTML = ""; $("fs-crumbs").innerHTML = "";
            hold($("fs-choose"), true, false, "The folder is still loading"); $("fs-choose").textContent = fsState.models ? "Choose this model" : "Choose this folder"; $("fs-mkdir").hidden = fsState.models;
            $("fs").showModal(); $("fs").setAttribute("aria-busy", "true");
            fsStart(opts.start);
          });
        }
        async function fsStart(start) {
          const opened = fsState;
          try {
            const response = await api("v1/fs"), places = await response.json();
            if (opened !== fsState) return;
            if (response.ok) {
              const roots = places.roots || [], home = roots.find((r) => r.name === "Home");
              fsHome = home ? home.path : roots.length ? roots[0].path : null;
              $("fs-roots").innerHTML = roots.map((r) => '<li><button type="button" data-path="' + esc(r.path) + '">' + esc(r.name) + '<span class="sub">' +
                (r.free_bytes != null ? disk(r.free_bytes) + " free" : "not readable yet") + "</span></button></li>").join("");
            }
          } catch (error) {}
          // The folder asked for, else the nearest one above it that exists (a store not made yet), else the home folder.
          if (opened !== fsState) return;
          for (let at = start || ""; at && at !== "/" && opened === fsState; at = at.replace(/\/[^\/]*\/?$/, "")) if (await fsOpen(at, true)) return;
          if (opened !== fsState) return;
          if (fsHome) await fsOpen(fsHome);
          else { $("fs-note").textContent = "Could not reach Origami."; $("fs").setAttribute("aria-busy", "false"); }
        }
        // While a folder opens, the list turns and Choose waits for it (the folder shown until then is not the one asked for).
        async function fsOpen(path, quiet, offset = 0) {
          if (!fsState) return false;
          const opened = fsState, seq = fsOpen.seq = (fsOpen.seq || 0) + 1;
          $("fs").setAttribute("aria-busy", "true"); hold($("fs-choose"), true, false, "The folder is still loading");
          let shown = false;
          try {
            const response = await api("v1/fs?" + new URLSearchParams({ path, search: $("fs-search").value || "", offset, ...(fsState.models ? { models: "" } : {}) })), listing = await response.json();
            if (seq !== fsOpen.seq || opened !== fsState) return false;
            if (!response.ok) { if (!quiet) $("fs-note").textContent = (listing.error && listing.error.message) || "Origami cannot open it."; return false; }
            if (fsState) { fsShow(listing); shown = true; }
            return true;
          } catch (error) { if (!quiet && seq === fsOpen.seq) $("fs-note").textContent = "Could not reach Origami."; return false; }
          finally { if (seq === fsOpen.seq) { $("fs").setAttribute("aria-busy", "false"); if (!shown && fsState) { fsState.listing = null; hold($("fs-choose"), true, false, "The folder could not be read"); hold($("fs-mkdir"), true, false, "The folder could not be read"); } } }
        }
        const fsChoosable = (l) => !!l && !!fsState && !l.permission && (fsState.models ? !!l.model : l.writable !== false);
        function fsShow(l) {
          fsState.listing = l; $("fs-path").value = l.path; $("fs-more").hidden = l.next_offset == null;
          $("fs-crumbs").innerHTML = l.crumbs.map((c, i) => '<li><button type="button" data-path="' + esc(c.path) + '"' + (i === l.crumbs.length - 1 ? ' aria-current="location"' : "") + ">" + esc(c.name) + "</button></li>").join("");
          $("fs-here").textContent = l.drive ? driveLabel(l.drive) + (l.free_bytes != null ? " · " + disk(l.free_bytes) + " free" : "") : "Folders";
          const up = l.parent ? [[l.parent, "folder", "..", "the folder above"]] : [];
          const items = up.concat(l.folders.map((f) => [f.path, f.model ? "model" : "folder", f.name, f.model ? "model folder" : ""]),
            l.models.map((m) => [m.path, "model", m.name, "GGUF · " + disk(m.bytes)]));
          $("fs-list").innerHTML = items.map(([path, kind, name, sub]) => '<li><button type="button" data-path="' + esc(path) + '" data-kind="' + kind + '">' +
            (kind === "folder" ? '<i aria-hidden="true">/</i>' : "") + esc(name) + (sub ? '<span class="sub">' + esc(sub) + "</span>" : "") + "</button></li>").join("") +
            (l.folders.length || l.models.length || l.permission ? "" : '<li class="empty">' + (fsState.models ? "No folders or models here." : "No folders here.") + "</li>");
          $("fs-note").textContent = l.permission ? l.permission + "." : l.next_offset != null ? "More entries available. Filter or open the next page." : l.writable === false && !fsState.models ? "Read-only folder" : "";
          $("fs-settings").hidden = !l.permission || !local();
          hold($("fs-choose"), !fsChoosable(l), false, l.permission ? "macOS has not let Origami read this folder" : fsState.models ? "Choose a model in the list" : "Origami cannot write in this folder");
          hold($("fs-mkdir"), !!l.permission || l.writable === false, false, l.permission ? "macOS has not let Origami read this folder" : "Origami cannot write in this folder");
          const first = $("fs-list").querySelector("button");
          if (first) first.focus();
        }
        function fsDone(result) {
          const state = fsState;
          if (!state) return;
          fsState = null; fsOpen.seq = (fsOpen.seq || 0) + 1; $("fs").close();
          if (state.from && state.from.focus) state.from.focus();
          state.resolve(result);
        }
        async function fsMake() {
          const name = $("fs-name").value.trim();
          if (!name || !fsState || !fsState.listing || $("fs-make").disabled) return;
          hold($("fs-make"), true, true);
          let ok = false; const opened = fsState;
          try {
            const response = await post("v1/fs/mkdir", { path: fsState.listing.path.replace(/\/$/, "") + "/" + name }), listing = await response.json();
            if (!response.ok) { $("fs-note").textContent = (listing.error && listing.error.message) || "Not made."; return; }
            if (opened !== fsState) return;
            ok = true; $("fs-new").hidden = true; if (fsState) fsShow(listing);
          } catch (error) { $("fs-note").textContent = "Could not reach Origami."; }
          finally { hold($("fs-make"), false); failed($("fs-make"), !ok); }
        }
        $("fs").addEventListener("click", (event) => {
          const button = event.target.closest && event.target.closest("button[data-path]");
          if (!button) return;
          if (button.dataset.kind === "model") fsDone({ path: button.dataset.path }); else fsOpen(button.dataset.path);
        });
        // Escape, or the browser closing the dialog, chooses nothing.
        $("fs").addEventListener("close", () => fsDone(null));
        $("fs-close").addEventListener("click", () => fsDone(null));
        $("fs-choose").addEventListener("click", () => { if (fsState && fsState.listing) fsDone(fsState.listing); });
        $("fs-mkdir").addEventListener("click", () => { $("fs-new").hidden = false; $("fs-name").value = ""; $("fs-name").focus(); });
        $("fs-make").addEventListener("click", fsMake);
        $("fs-name").addEventListener("keydown", (event) => { if (event.key === "Enter") fsMake(); });

        // Where Origami keeps things, each set with the browser: the saved prompts' and long contexts' folder, and more folders
        // the model search looks in. The hot copy is the Experts card's.
        let folderSettings = null;
        async function loadFolders() {
          const expected = revision, request = loadFolders.request = (loadFolders.request || 0) + 1;
          try {
            const response = await api("v1/fs"), result = response.ok ? await response.json() : null;
            if (expected === revision && request === loadFolders.request && result) { folderSettings = result.settings; showFolders(); }
          } catch (error) {}
        }
        function showFolders() {
          const f = folderSettings;
          if (!f) return;
          const place = (p) => wpath(p.path) + '<span class="sub">' + esc(p.free_bytes != null ? driveLabel(p.drive) + " · " + disk(p.free_bytes) + " free" : p.permission || "") + "</span>";
          const row = (p, act, label) => '<div class="frow"><div>' + place(p) + "</div>" + (act ? '<button type="button" data-act="' + act + '" data-path="' + esc(p.path) + '" aria-label="' + esc(label + " " + p.path) + '">' + label + "</button>" : "") + "</div>";
          const group = (title, hint, rows, add) => '<div class="fgroup"><h3>' + title + '</h3><p class="fhint">' + hint + "</p>" + rows + add + "</div>";
          $("folders").innerHTML =
            group("Saved prompts and long contexts", "The fastest drive with room is best.", row(f.context_dir), '<button type="button" data-act="context-choose">Choose…</button>' +
              (f.prompt_cache_entries ? '<label class="fentries">Conversations kept <select data-act="entries" data-key="entries">' + [3, 4, 5, 6, 7, 8].map((n) => "<option" + (n === f.prompt_cache_entries ? " selected" : "") + ">" + n + "</option>").join("") +
                '</select><span class="sub">above an 8K context (8K keeps 8); a supervisor with sub-agents needs more</span></label>' : "")) +
            group("Model search", "The Model menu also lists the models found in these folders.", f.models_dirs.map((x) => row(x, "search-remove", "Remove")).join(""),
              '<button type="button" data-act="search-add">Add a folder…</button>');
          gate();
        }
        async function folderAction(act, path, button, start, note = $("folders-note")) {
          const f = folderSettings, paths = (list) => list.map((x) => x.path);
          if (!f) return;
          if (act === "search-remove") return saveFolder({ models_dirs: JSON.stringify(paths(f.models_dirs).filter((p) => p !== path)) }, button, "Removed.");
          const titles = { "context-choose": "The folder for saved prompts and long contexts", "search-add": "Add a folder to the model search" };
          const chosen = await browse(titles[act], { start: start || (act === "context-choose" ? f.context_dir.path : null) });
          if (!chosen) return;
          saveFolder(act === "search-add" ? { models_dirs: JSON.stringify(paths(f.models_dirs).concat(chosen.path)) }
            : { context_dir: chosen.path }, button, null, note);
        }
        async function saveFolder(body, button, said, note = $("folders-note")) {
          if (button) hold(button, true, true);
          note.textContent = "Saving…";
          try {
            const response = await post("v1/config", body), result = await response.json();
            if (!response.ok) { note.textContent = (result.error && result.error.message) || "Not saved."; if (button) failed(button, true); return; }
            const kept = result.overridden && result.overridden.length ? " " + result.overridden.join(", ").replace(/_/g, " ") + " stay as this server's command line sets them." : "";
            // The model search reads the folders at once; the others are read when the model starts.
            const search = "models_dirs" in body;
            note.textContent = (said || "Saved.") + (search ? " The Model menu looks there now." : " Origami uses it once it reloads" + (note === $("folders-note") ? "." : " (Reload now, under Folders).")) + kept;
            $("folders-reload").hidden = search;
            if (search) loadFound(true);
            await loadFolders(); loadStorage();
          } catch (error) { note.textContent = "Could not reach Origami."; if (button) failed(button, true); }
          finally { if (button) hold(button, false); }
        }
        $("folders").addEventListener("change", (event) => {
          const select = event.target;
          if (select && select.dataset && select.dataset.act === "entries") saveFolder({ prompt_cache_entries: select.value }, null, "Keeps " + select.value + " conversations.");
        });
        $("folders").addEventListener("click", (event) => {
          const button = event.target.closest && event.target.closest("button[data-act]");
          if (button) folderAction(button.dataset.act, button.dataset.path, button);
        });
        $("folders-reload").addEventListener("click", async () => {
          applying = "folders-reload"; gate();
          let ok = false;
          try { const response = await post("v1/reload", {}); if (response.ok) { ok = true; reloadStarted("folders-reload"); $("folders-reload").hidden = true; $("folders-note").textContent = "Reloading; requests wait until it is back."; } }
          catch (error) { $("folders-note").textContent = "Could not reach Origami."; }
          applying = null; failed($("folders-reload"), !ok); gate(); refresh();
        });
        // Storage: the drives Origami's files are on (`v1/storage`), read when Models or Saved shows and after a change. The read
        // has its own status line: notes others wrote stay.
        async function loadStorage() {
          if (storageLoading) { storageAt = 0; return; }  // what changed during a scan is read by the next poll's
          storageLoading = true; gate();
          const expected = revision;
          $("storage-read").setAttribute("aria-busy", "true"); if (!storageMap) $("storage-read").textContent = "Looking at the drives…";
          try {
            const response = await api("v1/storage"), map = await response.json();
            if (!response.ok) throw Error(map.error && map.error.message || "Storage unavailable");
            if (expected !== revision || map.revision && revision && map.revision !== revision) { storageAt = 0; return; }
            storageMap = map; $("storage-read").textContent = ""; showStorage();
          } catch (error) {
            storageMap = null; showLibrary();
            $("storage-read").textContent = error.message || "Storage unavailable";
          } finally { storageLoading = false; $("storage-read").setAttribute("aria-busy", "false"); gate(); }
        }
        function showStorage() {
          const m = storageMap; if (!m) return;
          swap("disk-budget", diskBudget(status));
          showLibrary(); prompts(status);
          $("storage-recovery").innerHTML = (m.operations || []).map(o => '<p>A move was interrupted: ' + esc(o.name) + '. <button type="button" class="btn sm" data-recover="' + esc(o.id) + '">Recover…</button></p>').join('') +
            (m.relinks || []).map(r => '<p>A drive was renamed: ' + esc(r.setting) + ', ' + wpath(r.from) + ', is now at ' + wpath(r.to) + ' (' + esc(r.how) + '). Quit the server and run <code>origami relink</code> to use it there.</p>').join('');
          gate();
        }
        // Remove unusable…: the server lists what goes; a folder with pinned or named conversations goes only when ticked.
        async function pruneAction(button) {
          const note = $("storage-note");
          if (running()) return;
          try {
            const response = await post("v1/storage/plan", { kind: "prune" }), plan = await response.json();
            if (!response.ok) throw Error(plan.error && plan.error.message || "Storage changed; refresh and try again.");
            if (!await confirmStorage(plan)) return;
            if (plan.revision && plan.revision !== revision) throw Error("Settings changed. Review the operation again.");
            const yes = [...$("storage-confirm-body").querySelectorAll("input[data-yes]:checked")].map(i => i.dataset.yes);
            storagePath = ""; await startJob({ kind: "prune", yes, revision: plan.revision }, button, note); storageAt = 0;
          } catch (error) { note.textContent = error.message || "Could not start"; }
        }
        let storageConfirmResolve = null;
        function confirmStorage(plan) {
          return new Promise(resolve => {
            storageConfirmResolve = resolve;
            const action = { move: "Move", delete: "Delete", remove: "Delete", forget: "Remove from library", relink: "Use the new location", prune: "Remove" }[plan.kind];
            $("storage-confirm-title").textContent = action + " · " + plan.name;
            $("storage-accept").textContent = action;
            const moving = plan.kind === "move", deleting = ["delete","remove"].includes(plan.kind);
            const kept = (b) => [b.kept.length ? "it holds " + b.kept.join(", ") : "", b.unreadable ? "its index could not be read, so it may hold named or pinned prompts" : ""].filter(Boolean).join("; ");
            $("storage-confirm-body").innerHTML = plan.kind === "prune" ? '<p>Delete ' + disk(plan.bytes) + ' permanently: saved prompts no build can read. A running server keeps the ones it holds.</p>' +
              plan.folders.map(b => kept(b) ? '<p><label><input type="checkbox" data-yes="' + esc(b.path) + '"> Also remove ' + esc(b.label) + ' · ' + disk(b.bytes) + ': ' + esc(kept(b)) + '</label></p>'
                : '<p>' + esc(b.label) + ' · ' + disk(b.bytes) + ' · ' + esc(b.reason) + '</p>').join('') :
              '<p>' + wpath(plan.path) + (plan.to ? '<br>→ ' + wpath(plan.to) : '') + '</p>' +
              (moving ? '<p>' + (plan.copy_bytes ? disk(plan.required_bytes) + ' required · ' + disk(plan.free_bytes) + ' free. Copy, verify, then remove the original.' : 'Same disk · no additional copy.') + '</p>' : '') +
              (deleting ? '<p>Delete ' + disk(plan.allocated_bytes || plan.bytes) + ' permanently.' + (plan.disables_cache ? ' Automatic hot copying will be turned off for this model.' : '')
                + (plan.role === "download" ? ' This is a whole downloaded model: to use it again, all ' + disk(plan.allocated_bytes || plan.bytes) + ' must be downloaded again.' : '') + '</p>' +
                // A model whose experts are read from a file elsewhere: each file that goes, and each that stays and why.
                ((plan.keeps || []).length || (plan.deletes || []).length > (plan.parts || []).length ? '<p>Deletes ' + plan.deletes.map(wpath).join(", ") + '</p>' +
                  (plan.keeps || []).map(k => '<p>Keeps ' + wpath(k.path) + ': ' + esc(k.why) + '</p>').join('') : '') : '') +
              (plan.kind === "forget" ? '<p>Files stay on disk.</p>' : '') +
              (plan.in_use ? '<p>' + (moving ? 'The model pauses during the move and loads from the destination.' : 'The loaded model must stop for this operation.') + '</p>' : '');
            $("storage-confirm").showModal();
          });
        }
        async function storageAction(act, path, button) {
          if (act === "prune") return pruneAction(button);
          const note = $("storage-note"), item = storageMap && storageMap.drives.flatMap(d => d.items || []).find(i => i.path === path);
          if (!item || running() || !item.actions.includes(act)) return;
          try {
            let to;
            if (["move", "relink"].includes(act)) {
              const chosen = await browse(act === "move" ? "Move " + item.name : "Locate " + item.name, { models: act === "relink" });
              if (!chosen) return; to = chosen.path;
            }
            const body = { kind: act, path, ...(to ? { to } : {}) };
            let plan;
            if (act === "relink") plan = { ...body, name: item.name, in_use: item.in_use, revision };
            else {
              const response = await post("v1/storage/plan", body); plan = await response.json();
              if (!response.ok) throw Error(plan.error && plan.error.message || "Storage changed; refresh and try again.");
            }
            if (!await confirmStorage(plan)) return;
            if (plan.revision && plan.revision !== revision) throw Error("Settings changed. Review the operation again.");
            storagePath = path; await startJob(body, button, note); storageAt = 0;
          } catch (error) { note.textContent = error.message || "Could not start"; }
        }

        $("storage-refresh").addEventListener("click", loadStorage);
        // All workspaces share one observed server state and one draft.
        function acceptSnapshot(next) {
          const revised = revision && revision !== next.revision;
          const restarted = generation && generation !== next.generation;
          // A draft based on older settings stays editable (the save names any key changed since); access edits and a
          // restarted server, which no longer knows the draft's base, still ask for a review.
          if ((restarted && dirty() || (revised || restarted) && Object.keys(accessChanges()).length > 0) && !applying && !reloading) conflict = true;
          if (restarted) {
            ++setupSeq; ++planSeq; base = lastPlan = null; setupFor = null; ready = false;
            smSeen = null; xFrom = xHot = null; xUsage = {}; pace = [];
          }
          if (revised || restarted) { syncedRevision = null; auxAt = storageAt = 0; }
          dashboard = next; revision = next.revision; generation = next.generation; if (workspace === "settings") advShow(false);
          showWiredMemory();
          $("restore").hidden = !next.can_restore;
          showPresets();
          showUpdate(next.update);
        }
        // A newer release (the server's update check): its line, its own words as plain text, and the commands to copy.
        function showUpdate(u) {
          $("update").hidden = !u;
          if (!u) return;
          $("update-title").textContent = u.version + " is available";
          $("update-summary").textContent = u.summary || ""; $("update-replies").textContent = u.replies || "";
          $("update-link").href = /^https:\/\/github\.com\/janji\/origami\/releases(\/|$)/.test(u.url || "") ? u.url : "https://github.com/janji/origami/releases";
          $("update-commands").textContent = (u.commands || []).join("\n"); $("update-restart").textContent = u.restart || "";
        }
        $("update").addEventListener("click", (event) => {
          const button = event.target.closest && event.target.closest("[data-copy]");
          if (button) copy($(button.dataset.copy), $("update-note"));
        });
        function syncSaved() {
          if (!dashboard || dashboard.revision !== revision || !initial || conflict || syncedRevision === revision || dirty()) return;
          const saved = dashboard.saved_settings || {}, value = k => saved[k] && saved[k].value;
          const context = value("context");
          if (context) { const n = parseFloat(context) * (/k$/i.test(context) ? 1024 : 1); $("context").value = String(Math.max(0, Math.min(+$("context").max, CONTEXTS.findIndex(x => x[0] >= n)))); }
          if (value("quality")) $("quality").value = String(levelAt(value("quality")));
          if (value("reasoning_effort")) $("reasoning").value = String(effortIndex(value("reasoning_effort")));
          const memory = value("memory_limit");
          if (memory) {
            autoMemory = memory === "auto" || memory.startsWith("(");
            if (!autoMemory && memoryStops.length) {
              storedMemory = parseFloat(memory) * (/tb$/i.test(memory) ? 1e12 : /mb$/i.test(memory) ? 1e6 : /gb$/i.test(memory) ? 1e9 : 1);
              const i = memoryStops.findIndex(x => x * GB >= storedMemory); $("memory").value = String(i < 0 ? memoryStops.length - 1 : i);
            }
          }
          modelInitial = dashboard.configured_model; modelChoice = modelInitial; fillPicker();
          rebase();
          if (smSaved) {
            const custom = value("sampling") === "custom", values = { ...smSaved.rec.non_thinking };
            if (custom) for (const k of SM_KEYS) { const n = Number(value(k)); if (value(k) && Number.isFinite(n)) values[k] = n; }
            smSaved = { ...smSaved, custom, override: value("sampling_override") === "true", values };
            $("sm-custom").checked = custom; $("sm-recommended").checked = !custom; $("sm-override").checked = smSaved.override;
            smShow(values);
          }
          syncedRevision = revision; drawDials(lastPlan); showEffects();
        }
        // Saved settings the loaded model does not run with yet, in the same words wherever it shows.
        function pendingText() {
          const lines = (dashboard && dashboard.pending_changes || []).map((c) => c.label + ": saved " + memoryText(c.saved) + ", running " + memoryText(c.running));
          return STATE.reload + ": saved settings differ from the running model" + (lines.length ? ". " + lines.join("; ") + "." : ".");
        }
        // Why tuning and measuring cannot start now ("" when they can); the server's refusal of a tune says the same.
        const RELOAD_FIRST = "Reload to apply saved settings first", FAILED_START = "The model failed to start: Try again first";
        function tuneBlock(edits, switching, needsReload) {
          return offline ? "Not connected to Origami" : running() || jobPost ? "Another job is running" + (job && job.title ? ": " + job.title : "")
            : liveState === "stopped" || liveState === "stopping" ? "No model is loaded: load one first" : liveState === "failed" ? FAILED_START : liveState === "down" ? "No model is running"
            : applying || reloading || ["loading", "reloading", "unavailable"].includes(liveState) ? "The model is loading"
            : conflict ? "Settings changed elsewhere: review them first" : edits || switching ? "Save or discard your changes first"
            // The server's reason (`DashboardState.tuneBlock`), the one its job start and `origami tune` refuse with.
            : dashboard && typeof dashboard.tune_block === "string" ? dashboard.tune_block
            : needsReload ? RELOAD_FIRST : liveState === "busy" || dashboard && !dashboard.can_tune ? "A request is running: this starts when the model is idle" : liveState !== "ready" ? "The model is not ready" : "";
        }
        async function reloadSaved(by) {
          applying = by; gate();
          try {
            const r = await post(liveState === "stopped" ? "v1/start" : "v1/reload", {}), result = await r.json();
            if (!r.ok) throw Error(result.error && result.error.message || "Reload failed");
            reloadStarted("reload-saved"); await refresh();
          } catch (error) { $("apply-note").textContent = error.message; }
          finally { applying = null; gate(); }
        }
        ["reload-saved", "st-reload", "health-reload"].forEach((id) => $(id).addEventListener("click", () => reloadSaved(id)));
        // Discard the saved change: the running values are saved again, so nothing waits for a reload.
        $("pending-discard").addEventListener("click", async () => {
          const body = dashboard && dashboard.pending_revert || {};
          if (!Object.keys(body).length) return;
          applying = "pending-discard"; gate();
          try {
            const r = await post("memory_limit" in body ? "v1/memory/wired" : "v1/config", body), result = await r.json();
            if (!r.ok) { if (r.status === 409) conflict = true; throw Error(result.error && result.error.message || "Not saved"); }
            revision = result.revision || revision; syncedRevision = null; await refresh();
          } catch (error) { $("apply-note").textContent = error.message; }
          finally { applying = null; gate(); }
        });
        function gate() {
          coreGate();
          craneState();
          const doing = id => applying === id || reloading && reloadBy === id;
          const busy = running() || !!jobPost || !!applying || reloading || ["loading", "stopping", "unavailable"].includes(liveState);
          if (noticeKind === "missing" || noticeKind === "degraded" && noticeMain) $("power").hidden = true;
          const switching = modelChoice !== modelInitial || dashboard && dashboard.active_model && dashboard.active_model !== settingName(modelInitial) && dashboard.reload_required;
          const edits = dirty(), canSave = !offline && !busy && !conflict && ready;
          // A tuning job runs the model at settings under test (the memory search, at each limit): no saved draft waits for a reload then.
          const needsReload = !!dashboard && !!dashboard.reload_required && !(running() && job.kind === "tune");
          $("dials").disabled = offline || busy || !!switching || conflict;
          $("sm-group").disabled = offline || busy || !!switching || conflict || !smSaved || smSaved.launched;
          // The dials say why they do not move, as the buttons do.
          const dialsWhy = waitReason() || (conflict ? "Settings changed elsewhere: review them first" : switching ? "Load the chosen model first" : "");
          $("dials").title = $("dials").disabled ? dialsWhy : "";
          $("sm-group").title = $("sm-group").disabled ? dialsWhy || (smSaved && smSaved.launched ? "Set by the command that started Origami" : "The model's word choice is not loaded yet") : "";
          hold($("model"), offline || busy);
          const saveWhy = busy || offline ? "" : conflict ? "Settings changed elsewhere: review them first" : !ready ? "The setup is still loading" : !edits ? "Nothing changed" : planRefused ? "These settings cannot run on this Mac" : "";
          hold($("apply"), !canSave || !edits || planRefused, doing("apply"), saveWhy);
          hold($("save"), !canSave || !edits || planRefused, doing("save"), saveWhy);
          hold($("discard"), offline || busy || !(edits || conflict), false, busy || offline ? "" : "Nothing to discard");
          if (planRefused && edits && !applying) $("apply-note").textContent = "These settings cannot run on this Mac.";
          const chosen = models.find(m => (m.origami ? m.origami.setting : m.id) === modelChoice);
          const missing = chosen && chosen.origami && ["not_connected", "no_permission", "missing", "checking", "slow"].includes(chosen.origami.availability);
          $("use-model").hidden = !modelChoice || modelChoice === modelInitial || noticeKind === "missing";
          $("use-model").textContent = modelChoice ? "Load " + nice(modelChoice).name : "Load it";
          const modelWhy = !modelInitial ? "Choose a model under Models first" : missing ? "The model's files are not found: see Models" : "";
          hold($("use-model"), !canSave || !!missing, doing("use-model"), busy || offline ? "" : conflict ? "Settings changed elsewhere: review them first" : !ready ? "The setup is still loading" : modelWhy);
          hold($("power"), offline || running() || !!jobPost || !!applying || liveState === "stopping" || reloading && reloadBy === "power" || liveState === "stopped" && (!modelInitial || !!missing), doing("power") || liveState === "stopping", busy || offline ? "" : modelWhy);
          if (noticeKind === "stopped") { $("notice").hidden = true; hold($("notice-retry"), offline || busy || !modelInitial || !!missing, doing("notice-retry"), busy || offline ? "" : modelWhy); }
          const idle = !offline && !busy && !edits && !conflict && !switching && (dashboard ? dashboard.can_tune && !dashboard.reload_required : liveState === "ready");
          // No silently disabled action: the reason stands next to tuning and the memory search, with Reload when that is it.
          const why = idle ? "" : tuneBlock(edits, switching, needsReload) || "Available when the loaded model is idle", reloadFirst = why === RELOAD_FIRST;
          ["st-go", "measure"].forEach(id => { hold($(id), !idle || measuring, id === "measure" ? measuring : running() && job.kind === "tune" && tuneBy === id); $(id).title = why; });
          $("st-why").textContent = why ? why + "." : ""; $("st-reload").hidden = !reloadFirst;
          $("pending-text").textContent = needsReload && !edits ? pendingText() : "";
          $("pending-discard").hidden = !needsReload || edits || !(dashboard && Object.keys(dashboard.pending_revert || {}).length);
          const draftWhy = busy || offline ? "" : conflict ? "Settings changed elsewhere: review them first" : edits ? "Save or discard your changes first" : "";
          ["pending-discard", "st-reload", "health-reload"].forEach(id => hold($(id), offline || busy || edits || conflict, doing(id), draftWhy));
          $("st-result").querySelectorAll("button[data-tune-apply]").forEach(b => hold(b, !idle || b.hasAttribute("data-blocked"), false, b.hasAttribute("data-blocked") ? "" : why));
          const staleMap = !!(storageMap && storageMap.revision && revision && storageMap.revision !== revision);
          $("model-list").querySelectorAll("button[data-sact]").forEach(b => hold(b, offline || busy || staleMap, false, busy || offline ? "" : "The list is out of date: it refreshes in a moment"));
          $("storage-recovery").querySelectorAll("button").forEach(b => hold(b, offline || busy || liveState !== "stopped", false, busy || offline ? "" : "Unload the model before recovering a move"));
          listWhy("storage-why", [...$("model-list").querySelectorAll("button[data-sact]"), ...$("storage-recovery").querySelectorAll("button")]);
          ["x-use", "restore", "acc-restart"].forEach(id => { if (offline || busy) hold($(id), true, $(id).getAttribute("aria-busy") === "true"); });
          $("x-acts").querySelectorAll("button").forEach(b => { if (offline || busy) hold(b, true); });
          listWhy("x-acts-why", $("x-acts").querySelectorAll("button"));
          hold($("restore"), offline || busy || edits, false, busy || offline ? "" : "Save or discard your changes first");
          // A preset keeps, and Use replaces, the saved settings: both wait for a draft to be saved or discarded.
          const presetWhy = busy || offline ? "" : conflict ? "Settings changed elsewhere: review them first" : edits ? "Save or discard your changes first" : "";
          hold($("preset-save"), offline || busy || edits || conflict, doing("preset-save"), presetWhy);
          $("presets").querySelectorAll("button[data-preset]").forEach(b => { const saves = ["use", "update"].includes(b.dataset.preset); hold(b, offline || busy || saves && (edits || conflict), false, saves ? presetWhy : ""); });
          listWhy("preset-why", [$("preset-save"), ...$("presets").querySelectorAll("button[data-preset]")]);
          const wired = wiredMemory();
          hold($("wired-restore"), offline || busy || edits || conflict || !wired || !wired.supported || !wired.requires_raise || launched.includes("memory"), doing("wired-restore"),
            busy || offline ? "" : draftWhy || (launched.includes("memory") ? "Set by the command that started Origami" : !wired || !wired.supported ? "macOS does not report its memory ceiling here" : "macOS already allows this limit"));
          if (conflict || busy) hold($("acc-save"), true, applying === "acc-save", busy ? "" : "Settings changed elsewhere: review them first");
          $("reload-saved").hidden = !needsReload;
          // A saved draft has one action, Reload: the three that edit give way until there is an edit again.
          ["discard", "save", "apply"].forEach(id => { $(id).hidden = needsReload && !edits && !conflict && !applying; });
          if ($("save").hidden) $("save-why").textContent = "";
          hold($("reload-saved"), offline || busy || edits || conflict, false, draftWhy);
          const message = offline ? "Disconnected · values may be out of date" : review ? "Changed elsewhere · keep yours or take theirs" : conflict ? "Changed elsewhere · discard to load current settings"
            : edits && draftBase && revision && draftBase !== revision ? "Not saved yet · based on older settings" : edits ? ((n) => n + (n === 1 ? " change" : " changes") + " not saved yet")(Object.keys(changes()).length + Object.keys(samplingChanges()).length) : needsReload ? STATE.reload + " · settings saved" : liveState === "stopped" ? STATE.stopped + " · settings saved" : "Settings saved";
          $("save-state").textContent = message; $("save-state").dataset.pending = String(edits || conflict || needsReload);
          $("apply").textContent = liveState === "stopped" ? "Save and load" : "Save and reload";
          $("st-floor-label").hidden = $("st-mode").value !== "tradeoffs"; $("st-budget-label").hidden = $("st-mode").value === "memory";
          // The save bar shows only while there is something to save, reload or review; a model chosen and nothing else
          // has its own one button, Load model.
          const drafted = edits && !(Object.keys(changes()).join() === "model" && !Object.keys(samplingChanges()).length);
          $("savebar").hidden = !(drafted || conflict || applying === "apply" || applying === "save" || needsReload || reloading && ["apply", "save", "reload-saved"].includes(reloadBy));
          $("setup-dot").hidden = !(drafted || conflict || dashboard && dashboard.update);
          $("review").hidden = !review;
          if (review) $("review-text").textContent = "Changed elsewhere since you started: " + review.changes.map(c => c.key.replace(/_/g, " ") + " " + memoryText(c.base) + " → " + memoryText(c.current)).join("; ") + ".";
          ["review-keep", "review-take"].forEach(id => hold($(id), offline || busy));
          $("model-list").querySelectorAll("button[data-mload], button[data-madd]").forEach(b => hold(b, offline || busy || b.hasAttribute("data-blocked")));
          listWhy("model-list-why", $("model-list").querySelectorAll("button[data-mload], button[data-madd]"));
          $("first").querySelectorAll("button").forEach(b => hold(b, offline || (b.dataset.first === "start" ? $("power").disabled : busy), false, b.dataset.first === "start" ? $("power").title : ""));
          let held = false;
          $("health").querySelectorAll("button[data-hact]").forEach(b => { hold(b, !idle, false, why); held = true; });
          $("health-why").textContent = held && why ? why + "." : ""; $("health-reload").hidden = !(held && reloadFirst);
        }
        // The four pages: Now, Models, Saved, Settings. What a page draws needs its width, so it is drawn when it shows.
        const VIEWS = ["run", "library", "saved", "settings"];
        function chooseWorkspace(view) {
          workspace = view; $("page").dataset.view = view;
          VIEWS.forEach(v => $("view-" + v).hidden = v !== view);
          document.querySelectorAll("button[data-view]").forEach(b => { if (b.dataset.view === view) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current"); });
          if (view === "library" || view === "saved") { storageAt = Date.now(); loadStorage(); }
          if (view === "library") unfoldSheets();
          if (view === "settings") { loadAccess(); loadConnect(); advShow(false); }
          redraw(); window.scrollTo(0, 0);
        }
        // Draws what the page in view measures or animates.
        function redraw() {
          if (workspace === "run") { craneTick(); showNow(status); dotsDraw(); }
          if (workspace === "library") { drawSheets(); if (xOpen) showChange(); }
          trim($("view-" + workspace));
        }
        document.querySelectorAll("button[data-view]").forEach(b => b.addEventListener("click", () => chooseWorkspace(b.dataset.view)));
        $("chip").addEventListener("click", () => chooseWorkspace("run"));
        document.querySelectorAll(".mark-crane").forEach(svg => { svg.innerHTML = craneMark(); });
        $("save").addEventListener("click", () => apply(false));
        $("wired-restore").addEventListener("click", () => apply(true, true));
        $("discard").addEventListener("click", async () => {
          conflict = false; review = null; syncedRevision = null; rebase(); modelChoice = modelInitial; access = null; loadAccess();
          if (smSaved) { $("sm-custom").checked = smSaved.custom; $("sm-recommended").checked = !smSaved.custom; $("sm-override").checked = smSaved.override; smShow(smSaved.values); }
          syncSaved(); $("apply-note").textContent = "";
          if (status && ["ready", "busy"].includes(status.status)) await loadSetup(status);
          gate();
        });
        // Keep mine: the draft is now based on the current settings, and saved again; Take theirs is Discard.
        $("review-keep").addEventListener("click", () => { const again = review.reload; review = null; conflict = false; draftBase = revision; apply(again); });
        $("review-take").addEventListener("click", () => $("discard").click());
        $("restore").addEventListener("click", async () => {
          applying = "restore"; gate();
          try {
            const r = await api("v1/config/restore", { method: "POST", headers: revision ? { "If-Match": revision } : {} }), result = await r.json();
            if (!r.ok) throw Error(result.error && result.error.message || "No saved working settings");
            $("restore-note").textContent = "Restored · reload to use these settings"; syncedRevision = null; await refresh();
          } catch (error) { $("restore-note").textContent = error.message; }
          finally { applying = null; gate(); }
        });
        // Advanced: every setting no other view shows, each explained, saved through `v1/config` (`config set`'s rules; an
        // empty field unsets the key, so its default applies). When a change takes effect mirrors `Settings.appliesNow` and
        // `Settings.appliesAtRestart`; every other key applies when the model next loads.
        const ADV_NOW = ["start_on_request", "idle_unload_minutes", "update_check"], ADV_RESTART = ["port", "trusted_proxy", "data_dir"];
        const ON_OFF = [["true", "On"], ["false", "Off"]];
        const ADV = [
          ["Requests and replies", [
            { key: "allow_fast", label: "Allow faster quality levels", kind: "choice", options: ON_OFF, def: "On",
              help: "Off: every request runs at exact, whatever it or Setup asks; the quality menu is locked." },
            { key: "commands", label: "Chat commands", kind: "choice", options: ON_OFF, def: "On",
              help: "A message such as “origami status” or “origami fast on” is answered by Origami instead of the model." },
            { key: "list_models", label: "List every model", kind: "choice", options: ON_OFF, def: "Off",
              help: "On: apps see each added model by name and switch between them by asking for it. Off: one model, called origami." },
            { key: "max_thinking_tokens", label: "Most thinking tokens", kind: "number", min: 1, def: "no limit",
              help: "Closes the think block after this many tokens when a request sets no budget of its own, so the answer still comes." },
            { key: "status_messages", label: "Progress while reading a prompt", kind: "choice", options: ON_OFF, def: "Off",
              help: "On: streamed replies show the progress of a long prompt as thinking lines before the answer." },
            { key: "start_on_request", label: "Start on a request", kind: "choice", options: ON_OFF, def: "Off",
              help: "On: after a stop or an idle unload, the next request starts the model instead of being refused." },
            { key: "idle_unload_minutes", label: "Unload when idle (minutes)", kind: "number", min: 1, def: "never",
              help: "Unloads the model after this many minutes without a request, freeing its memory, as Unload does." },
          ]],
          ["Memory and speed", [
            { key: "expert_memory", label: "Memory for cached experts", kind: "size", def: "what the memory limit leaves",
              help: "Caps the memory kept for experts. Less leaves more to other apps and makes replies slower." },
            { key: "gpu_keepalive", label: "Keep the GPU awake", kind: "choice", options: [["auto", "Automatic (on)"], ["true", "On"], ["false", "Off"]], def: "Automatic",
              help: "A tiny GPU task keeps the GPU clocked up while a reply is made, also while experts are read. Off saves a little power." },
            { key: "context_on_disk", label: "Context on disk", kind: "choice", options: [["auto", "Automatic"], ["true", "On disk"], ["false", "In memory"]], def: "Automatic",
              help: "Where GLM and DeepSeek keep a conversation's context: files on the context drive, or memory. Automatic uses disk when memory would not hold it." },
            { key: "state_precision", label: "Context precision (NemoChonk)", kind: "choice", options: [["f32", "Full (f32)"], ["f16", "Half (f16)"]], def: "Full",
              help: "Half keeps Mistral 5 Nano and Flash's attention keys and values in half precision: half the memory a token of context, so more experts stay cached on long chats. Replies differ slightly." },
            { key: "hot_copy_free", label: "Space a hot copy leaves free", kind: "size", def: "5% of the drive, 5 to 20 GB",
              help: "How much free space each hot copy leaves on its drive." },
            { key: "prompt_reader", label: "Small model for long texts", kind: "path", def: "off",
              help: "A Qwen3.5 GGUF (the 2B) that shortens long texts for requests that ask with origami_shorten: a sooner first word, but the model does not see what was left out. Empty: off." },
          ]],
          ["Records and updates", [
            { key: "request_log", label: "Request records folder", kind: "path", def: "off",
              help: "A folder for one line per request: timings, tokens and what slowed it. Empty: no records." },
            { key: "request_texts", label: "Keep request texts", kind: "choice", options: ON_OFF, def: "Off",
              help: "With request records: also keep each request's whole body, system prompt and tools (once each), so a reply can be replayed." },
            { key: "update_check", label: "Check for updates", kind: "choice", options: ON_OFF, def: "On",
              help: "Looks on GitHub for a newer release when Origami starts and at most once a day after, and says so here." },
          ]],
          ["Server (not in presets)", [
            { key: "port", label: "Port", kind: "number", min: 1, max: 65535, def: "11439",
              help: "The port apps and this page use. After a restart, open this page at the new port." },
            { key: "trusted_proxy", label: "Trusted proxy", kind: "choice", options: [["off", "Off"], ["loopback", "A proxy on this Mac"]], def: "Off",
              help: "A TLS proxy on this Mac forwards other devices' requests: their addresses are then read from X-Forwarded-For." },
            { key: "api_key", label: "API key", kind: "secret", def: "none",
              help: "A key every app must send. Typed here, it replaces the saved one; it is never shown." },
            { key: "data_dir", label: "Data folder", kind: "readonly",
              help: "Where Origami keeps its settings, copies and records. Changing it moves nothing: use origami config set data_dir, then move the files." },
          ]],
        ];
        const advFields = ADV.flatMap(([, fields]) => fields);
        let advInitial = {}, advRevision = null;
        // The saved value as a field's text: "" where the default applies.
        function advText(f, value) {
          const v = value == null ? "" : String(value);
          if (v.startsWith("(") || (f.kind === "path" || f.key === "idle_unload_minutes") && v === "off") return "";
          if (f.kind === "size") { const n = parseFloat(v); return isFinite(n) ? String(n) : ""; }
          return v;
        }
        function advWhen(key) { return ADV_NOW.includes(key) ? "A change applies now." : ADV_RESTART.includes(key) ? "A change applies when Origami restarts." : "A change applies when the model next loads."; }
        function advField(f, saved) {
          const id = "adv-" + f.key, s = saved[f.key] || {}, text = advText(f, s.value), from = s.source && s.source !== "default" ? "set" : "default";
          // A flag or environment variable that started Origami wins: its control stays locked.
          const locked = ["flag", "env"].includes(s.source);
          let control;
          if (f.kind === "choice") {
            const value = text || (f.options.find(([, label]) => label.startsWith(f.def)) || f.options[0])[0];
            control = '<select id="' + id + '" data-adv="' + f.key + '">' + f.options.map(([v, label]) => '<option value="' + esc(v) + '"' + (v === value ? " selected" : "") + ">" + esc(label) + "</option>").join("") + "</select>";
          } else if (f.kind === "secret") {
            control = '<input type="password" id="' + id + '" data-adv="' + f.key + '" autocomplete="new-password" placeholder="' + (s.value === "(set)" ? "set: type to replace" : "none") + '">'
              + (s.value === "(set)" ? '<label class="acc-check"><input type="checkbox" id="adv-api-clear"><span>Remove the key</span></label>' : "");
          } else if (f.kind === "readonly") {
            control = '<code id="' + id + '">' + esc(s.value || "") + "</code>";
          } else {
            const type = f.kind === "path" ? "text" : "number";
            control = '<input type="' + type + '" id="' + id + '" data-adv="' + f.key + '" value="' + esc(text) + '" placeholder="' + esc(f.kind === "size" ? "automatic" : f.def) + '"'
              + (type === "number" ? ' min="' + (f.min || 0) + '"' + (f.max ? ' max="' + f.max + '"' : "") + (f.kind === "size" ? ' step="0.5"' : "") : ' spellcheck="false" autocomplete="off"') + ">" + (f.kind === "size" ? "<span>GB</span>" : "");
          }
          if (locked) control = control.replace(/<(select|input)/g, "<$1 disabled");
          return '<div class="adv-row"><label for="' + id + '"><strong>' + esc(f.label) + '</strong> <code>' + esc(f.key) + '</code></label><div class="adv-control">' + control + "</div>"
            + '<p class="fhint" id="' + id + '-help">' + esc(f.help) + (f.def ? " Default: " + esc(f.def) + "." : "") + " <span class=\"adv-when\">"
            + (locked ? "Set by the command that started Origami. " : from === "set" ? "Changed from the default. " : "") + advWhen(f.key) + "</span></p></div>";
        }
        function advCurrent(f) {
          const el = $("adv-" + f.key);
          if (!el || f.kind === "readonly" || el.disabled) return null;
          if (f.kind === "secret") return $("adv-api-clear") && $("adv-api-clear").checked ? "" : el.value ? el.value : null;
          const v = String(el.value).trim();
          return f.kind === "size" && v ? v + "GB" : v;
        }
        function advChanges() {
          const out = {};
          for (const f of advFields) {
            const v = advCurrent(f);
            if (v == null) continue;
            if (f.kind === "secret" || v !== advInitial[f.key]) out[f.key] = v;
          }
          return out;
        }
        function advShow(force) {
          if (!dashboard || !dashboard.saved_settings) return;
          if (!force && (advRevision === revision || Object.keys(advChanges()).length)) return;
          const saved = dashboard.saved_settings;
          $("adv-groups").innerHTML = ADV.map(([title, fields]) => '<fieldset class="adv-group"><legend>' + esc(title) + "</legend>" + fields.map((f) => advField(f, saved)).join("") + "</fieldset>").join("");
          advInitial = {};
          for (const f of advFields) { const v = advCurrent(f); if (v != null) advInitial[f.key] = f.kind === "secret" ? "" : v; }
          advRevision = revision; advGate();
        }
        function advGate() {
          const n = Object.keys(advChanges()).length;
          hold($("adv-save"), !n || !!applying, applying === "adv-save", !n ? "Nothing changed" : "");
          hold($("adv-discard"), !n || !!applying);
          $("adv-why").textContent = n ? n + (n === 1 ? " change" : " changes") + " not saved." : "";
        }
        $("adv-groups").addEventListener("input", advGate);
        $("adv-groups").addEventListener("change", advGate);
        $("adv-discard").addEventListener("click", () => { $("adv-note").textContent = ""; advShow(true); });
        $("adv-save").addEventListener("click", async () => {
          const body = advChanges(), keys = Object.keys(body);
          if (!keys.length) return;
          applying = "adv-save"; advGate();
          let ok = false;
          try {
            const response = await post("v1/config", body), result = await response.json();
            if (!response.ok) throw Error(response.status === 409 ? "Settings changed elsewhere: Discard to see them, then save again" : (result.error && result.error.message) || "Not saved");
            ok = true;
            const restart = keys.some((k) => ADV_RESTART.includes(k)), reload = keys.some((k) => !ADV_NOW.includes(k) && !ADV_RESTART.includes(k));
            $("adv-restart").hidden = !restart;
            $("adv-note").textContent = "Saved" + (restart ? " · restart Origami to apply " + keys.filter((k) => ADV_RESTART.includes(k)).join(", ") : "")
              + (reload ? " · " + (liveState === "stopped" ? "the model uses it when it starts" : "reload the model to apply") : "") + ".";
            syncedRevision = null; await refresh();
          } catch (error) { $("adv-note").textContent = error.message; }
          finally { applying = null; failed($("adv-save"), !ok); if (ok) advShow(true); else advGate(); }
        });
        $("adv-restart").addEventListener("click", async () => {
          applying = "adv-restart"; advGate();
          try {
            const response = await post("v1/restart", {});
            if (!response.ok) { const result = await response.json(); throw Error((result.error && result.error.message) || "Origami did not restart"); }
            restarting = true; restartSince = Date.now(); $("adv-restart").hidden = true; $("adv-note").textContent = "Restarting; this page reconnects in a moment.";
          } catch (error) { $("adv-note").textContent = error.message; }
          finally { applying = null; advGate(); }
        });
        // Presets: the saved settings of a model under a name (`v1/presets`), each a folded note. Use saves a preset's values,
        // as Restore does; the bar's Reload then runs them.
        const stripes = (n, on) => '<div class="strip" aria-hidden="true">' + [...Array(n)].map((_, i) => "<i" + (i === on ? ' class="on"' : "") + "></i>").join("") + "</div>";
        function presetHtml(p) {
          const v = p.values || {}, saved = (dashboard && dashboard.saved_settings) || {}, effort = v.reasoning_effort || "none", memory = v.memory_limit || "auto", tokens = parseFloat(v.context) * (/k$/i.test(v.context || "") ? 1024 : 1);
          const on = Object.keys(v).length > 0 && Object.entries(v).every(([k, x]) => k === "model" ? x === modelInitial : saved[k] && String(saved[k].value) === String(x)), levels = Object.keys(LEVEL_LABELS), at = CONTEXTS.findIndex((c) => c[0] >= tokens);
          const button = (act, label, cls = "link sm") => '<button type="button" class="' + cls + '" data-preset="' + act + '" data-name="' + esc(p.name) + '" data-key="preset:' + act + ":" + esc(p.name) + '" aria-label="' + esc(label.replace("…", "") + " " + p.name) + '">' + label + "</button>";
          return '<article class="paper-note' + (on ? " on" : "") + '"><h3>' + esc(p.name) + "</h3><p>" + esc(v.model ? nice(v.model).name : "The automatic model") + (on ? ", in use" : "") + '</p><div class="finger">' +
            (v.context ? stripes(CONTEXTS.length, at) + "<span>" + esc(String(v.context).toUpperCase()) + " context</span>" : "") + (v.quality ? stripes(levels.length, levels.indexOf(v.quality)) + "<span>" + esc(LEVEL_LABELS[v.quality] || v.quality) + "</span>" : "") +
            stripes(EFFORT_INFO.length, EFFORT_INFO.findIndex((x) => x[0] === effort)) + "<span>" + (effort === "none" ? "No" : esc((EFFORT_INFO.find((x) => x[0] === effort) || [0, effort])[1])) + " thinking<br>" + (v.reasoning_override === "true" ? "whatever the app asks" : "unless the app asks") + "</span></div>" +
            "<p>" + (memory === "auto" ? "Automatic memory" : "At most " + esc(memoryText(memory)) + " of memory") + (v.sampling === "custom" ? ", own word choice" : "") + '</p><div class="acts2">' + (on ? "" : button("use", "Use", "btn sm")) + button("update", "Update") + button("rename", "Rename…") + button("delete", "Delete…") + "</div></article>";
        }
        function showPresets() {
          const list = (dashboard && dashboard.presets) || [];
          if (swap("presets", list.length ? list.map(presetHtml).join("") : '<p class="empty">No presets yet. With the settings as you like them, name them below to come back to them later.</p>')) gate();
        }
        async function presetCall(method, name, body, by) {
          applying = by; gate();
          let result = null;
          try {
            const response = await api(name == null ? "v1/presets" : "v1/presets/" + encodeURIComponent(name), { method,
              headers: { "Content-Type": "application/json", ...(revision ? { "If-Match": revision } : {}) }, body: JSON.stringify(body || {}) });
            const answer = await response.json();
            if (!response.ok) throw Error(answer.error && answer.error.message || "Not done");
            result = answer;
            if (dashboard && answer.presets) { dashboard.presets = answer.presets; showPresets(); }
          } catch (error) { $("preset-note").textContent = error.message; }
          finally { applying = null; gate(); }
          return result;
        }
        $("preset-save").addEventListener("click", async () => {
          const name = $("preset-name").value.trim();
          if (!name) { $("preset-note").textContent = "Name the preset first."; return; }
          if (await presetCall("POST", null, { name }, "preset-save")) { $("preset-name").value = ""; $("preset-note").textContent = "Saved " + name + "."; }
        });
        $("preset-name").addEventListener("keydown", (event) => { if (event.key === "Enter") $("preset-save").click(); });
        $("presets").addEventListener("click", async (event) => {
          const b = event.target.closest && event.target.closest("button[data-preset]");
          if (!b || b.disabled) return;
          const name = b.dataset.name, act = b.dataset.preset, note = $("preset-note");
          if (act === "use") {
            if (!(await presetCall("POST", name, null, "preset"))) return;
            note.textContent = "Using " + name + " · " + (liveState === "stopped" ? "Start loads it" : "reload to run with it"); syncedRevision = null; await refresh();
          } else if (act === "update") {
            if (await ask("Replace " + name + " with the settings saved now?", "Replace it") && await presetCall("POST", null, { name, replace: true }, "preset")) note.textContent = name + " holds the settings saved now.";
          } else if (act === "rename") {
            const to = String(await ask("A new name for " + name + "?", "Rename", { value: name }) || "").trim();
            if (to && to !== name && await presetCall("PATCH", name, { name: to }, "preset")) note.textContent = "Renamed " + name + " to " + to + ".";
          } else if (act === "delete") {
            if (await ask("Delete the preset " + name + "? The settings stay as they are.", "Delete", { danger: true }) && await presetCall("DELETE", name, null, "preset")) note.textContent = "Deleted " + name + ".";
          }
        });
        $("st-mode").addEventListener("change", () => {
          $("st-scope").textContent = $("st-mode").value === "tradeoffs" ? "Times each quality level. Speed only: answer quality is not scored. Nothing changes until you apply." : "Reloads the model at a few memory limits (10 to 20 minutes) and suggests the highest this Mac keeps without cutting or swapping. Your setting is not changed.";
          gate();
        });
        $("st-result").addEventListener("click", async event => {
          const button = event.target.closest && event.target.closest("button[data-tune-apply]"); if (!button || button.disabled) return;
          applying = "st-go"; gate();
          try {
            const r = await post("v1/tuning/apply", { quality: button.dataset.tuneApply }), result = await r.json();
            if (!r.ok) throw Error(result.error && result.error.message || "Could not apply result");
            reloadStarted("st-go"); $("st-result").innerHTML = ""; await refresh();
          } catch (error) { $("st-note").textContent = error.message; }
          finally { applying = null; gate(); }
        });
        function finishStorageConfirm(accepted) {
          if (!storageConfirmResolve) return;
          const resolve = storageConfirmResolve; storageConfirmResolve = null;
          $("storage-confirm").close(); if (resolve) resolve(accepted);
        }
        $("storage-cancel").addEventListener("click", () => finishStorageConfirm(false));
        $("storage-accept").addEventListener("click", () => finishStorageConfirm(true));
        $("storage-confirm").addEventListener("close", () => finishStorageConfirm(false));
        $("storage-recovery").addEventListener("click", async event => {
          const button = event.target.closest && event.target.closest("button[data-recover]");
          if (button && !button.disabled && await ask("Verify the interrupted move and restore a consistent location?", "Recover")) { await startJob({ kind: "recover", id: button.dataset.recover }, button, $("storage-note")); storageAt = 0; }
        });
        $("fs-go").addEventListener("click", () => { $("fs-search").value = ""; fsOpen($("fs-path").value.trim()); });
        $("fs-path").addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); $("fs-search").value = ""; fsOpen($("fs-path").value.trim()); } });
        let fsSearchTimer;
        $("fs-search").addEventListener("input", () => { clearTimeout(fsSearchTimer); fsSearchTimer = setTimeout(() => { if (fsState && fsState.listing) fsOpen(fsState.listing.path); }, 200); });
        $("fs-more").addEventListener("click", () => { if (fsState && fsState.listing) fsOpen(fsState.listing.path, false, fsState.listing.next_offset || 0); });
        setInterval(() => {
          if (observed && Date.now() - observed > 12000 && !document.hidden) {
            offline = true; stage(); gate();
          }
        }, 2000);
        window.addEventListener("beforeunload", event => { if (dirty()) { event.preventDefault(); event.returnValue = ""; } });

        stage(); refresh();
        """#
}
