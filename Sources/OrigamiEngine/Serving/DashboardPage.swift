import CryptoKit
import Foundation

/// The dashboard served at `/` (for browsers) and `/dashboard`, in four pages: Now (the state, the speed, the figures of one
/// reply, the day's replies and the one next action), Models (what takes the room on each drive; the models, their hot copies
/// and files), Saved (presets and remembered prompts) and Settings (how it answers, apps and devices, fine tuning). One
/// self-contained file, no external requests, relative URLs so it also works behind a proxy path. It reads `v1/status`,
/// `v1/dashboard`, `v1/replies` (a day's replies), `v1/plan`, `v1/models?all` (and `v1/models` for Connect an app),
/// `v1/models/found`, `v1/models/check`, `v1/hot-copy/usage` (a model's hot copy and what it uses most), `v1/fs` (its one
/// folder browser), `v1/storage` (where Origami's files are), `v1/setup`, `v1/prompts/<id>` (a saved prompt's text), `v1/lan`
/// (who can reach it) and `v1/jobs`, and writes `v1/config` then `v1/reload` (or `v1/restart` for access), `v1/start` and `v1/stop`,
/// `v1/hot-copy` (its place and size), `v1/fs/mkdir`, `v1/prompts` (rename, keep, delete, a system prompt edited into a new one),
/// `v1/presets`, `v1/memory/learned` (forgets the memory cuts recorded on this Mac), `v1/memory/wired` (saves the budget and
/// raises its macOS ceiling) and `v1/jobs` (adding a model or a low-bit variant, moving or removing a stored item, tuning).
public enum DashboardPage {
    /// The CSP `script-src` for the page's one inline script, by its SHA-256: a script injected into the page
    /// would not match and does not run.
    package static let scriptHash: String = {
        let start = html.range(of: "<script>")!
        let end = html.range(of: "</script>", range: start.upperBound..<html.endIndex)!
        return "'sha256-" + Data(SHA256.hash(data: Data(html[start.upperBound..<end.lowerBound].utf8))).base64EncodedString() + "'"
    }()
    /// The page's icon, a white paper crane on black, also served at `/favicon.svg` and `/favicon.ico` (browsers ask
    /// for the latter whatever the page says). A few flat facets in three tones, no lines, so it still reads at 16 px.
    public static let icon =
        ##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="7"/><path fill="#999" d="M13 19 19 3l3 16z"/><path fill="#fff" d="M15 20 27 5l-4 15z"/><path fill="#fff" d="M8 22 6 8l8 12z"/><path fill="#ccc" d="M6 8 2 14l6-1z"/><path fill="#ccc" d="M21 21 30 15l-8 1z"/><path fill="#fff" d="M7 22l9-4 9 4z"/><path fill="#aaa" d="M7 22h18l-9 5z"/></svg>"##
    public static let html = #"""
        <!doctype html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
        <meta name="color-scheme" content="dark">
        <meta name="apple-mobile-web-app-capable" content="yes">
        <meta name="mobile-web-app-capable" content="yes">
        <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
        <meta name="apple-mobile-web-app-title" content="Origami">
        <meta name="theme-color" content="#060a08">
        <title>Origami</title>
        <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,\#(icon.addingPercentEncoding(withAllowedCharacters: .alphanumerics)!)">
        <link rel="manifest" href="manifest.webmanifest">
        <link rel="apple-touch-icon" sizes="180x180" href="apple-touch-icon.png">
        <style>
        \#(DashboardStyles.css)
        </style>
        </head>
        <body>
        <main>
          <section class="keyask" id="keyask" hidden aria-labelledby="keyask-title">
            <h1 id="keyask-title">Origami needs its key here</h1>
            <p>Paste the key the Mac shows in Origami's dashboard, under Settings, or scan the code there. On the Mac itself, <code>origami dashboard</code> opens this page with its key.</p>
            <div class="add-row"><input type="text" id="keyask-input" aria-label="Key" placeholder="Paste the key" spellcheck="false" autocomplete="off" autocapitalize="off">
              <button type="button" class="btn main" id="keyask-use">Use this key</button></div>
            <p class="note" id="keyask-note" role="status"></p>
          </section>
        <fieldset id="page" data-view="run" data-state="down">
          <header class="wrap">
            <div class="logo"><svg viewBox="0 0 100 50" aria-hidden="true" class="mark-crane"></svg><span>Origami</span></div>
            <nav class="views" aria-label="Pages">
              <button type="button" data-view="run" aria-current="page">Now</button>
              <button type="button" data-view="library">Models</button>
              <button type="button" data-view="saved">Saved</button>
              <button type="button" data-view="settings">Settings<i id="setup-dot" hidden><span class="sr">, something waits there</span></i></button>
            </nav>
            <button type="button" class="mini" id="chip" data-state="down"><svg viewBox="0 0 100 50" aria-hidden="true" class="mark-crane"></svg><span id="chip-text">Connecting</span></button>
          </header>
          <div class="wrap bands">
            <p class="band" id="banner" hidden role="status"><span id="banner-text"></span></p>
            <section class="job" id="job" hidden aria-live="polite">
              <div class="job-row"><div><h2 id="job-title"></h2><p id="job-stage"></p></div><p class="job-figure" id="job-figure"></p><button type="button" class="btn sm" id="job-button">Cancel</button></div>
              <div class="job-track" role="progressbar" aria-labelledby="job-title" aria-valuemin="0" aria-valuemax="100" id="job-track"><span id="job-fill"></span></div>
            </section>
          </div>
        <div class="wrap" id="view-run">
          <section class="stage" id="stage" aria-label="What Origami is doing">
            <div class="paper"><canvas id="crane" role="img" aria-label="A paper crane drawn in characters: what Origami is doing"></canvas>
              <div class="memwrap" id="memwrap" hidden><div class="sheet" id="memsheet"></div></div></div>
            <div class="words">
              <div class="num" id="num" hidden><b id="nv"></b><span id="nu"></span></div>
              <h1 id="stage-h" aria-live="polite">Connecting</h1>
              <p class="sub" id="stage-s"><span id="stage-pre"></span><span class="which" id="picker"><span id="title">Origami</span><select id="model" aria-label="Model"></select></span><span id="stage-post"></span></p>
              <p class="live-text" id="live-text"></p>
              <ul class="slowed" id="slowed-list" hidden role="alert"></ul>
              <div class="notice" id="notice" hidden role="alert"><h2 id="notice-title"></h2><p id="notice-text"></p>
                <ol class="steps" id="notice-steps" hidden>
                  <li>On this Mac, open System Settings › Privacy &amp; Security › Files &amp; Folders.</li>
                  <li>Under origami (or under the program that starts it, when the message above names one), turn on Removable Volumes. If macOS shows a prompt instead, click Allow. A new origami binary started on its own needs this again; one started by a fixed launcher does not.</li>
                  <li>Come back here and choose Check again.</li>
                </ol>
                <div class="acts"><a class="btn" id="notice-settings" href="x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders" hidden>Open Privacy settings</a>
                  <button type="button" class="btn" id="notice-retry">Check again</button><button type="button" class="btn" id="notice-setup" hidden>Change the setup</button></div>
              </div>
              <div class="first" id="first" hidden></div>
              <div class="acts"><button type="button" class="btn main" id="use-model" hidden>Load it</button><button type="button" class="btn" id="power" hidden>Unload</button><button type="button" class="link" id="unfold" aria-expanded="false" aria-controls="memwrap" hidden>Unfold</button></div>
              <p class="note" id="use-model-why" role="status"></p><p class="note said" id="model-note" role="status"></p>
            </div>
          </section>
          <div class="wizard" id="wizard" hidden aria-label="Set up this Mac"></div>
          <section class="why" id="why" hidden aria-label="What memory holds, and what sets the speed"></section>
          <section class="figs" id="figs" aria-label="The reply these figures belong to" hidden></section>
          <section class="day" id="day" hidden>
            <div class="head"><h2 id="day-title"></h2><p>Each dot is a reply. The faster it was written, the higher and brighter it is. Bigger dots are longer replies.</p>
              <div class="daynav"><button type="button" class="link sm" id="day-back">Day before</button><button type="button" class="link sm" id="day-next">Day after</button></div></div>
            <div class="fscroll" id="dots-scroll"><canvas id="dots" tabindex="0" role="img" aria-label="The replies of the day"></canvas></div>
            <div class="one" id="one" aria-live="polite"></div>
          </section>
          <section id="recent" hidden></section>
        </div>
        <div class="wrap" id="view-library" hidden>
          <div class="top"><div><h1 id="storage-total">Models</h1><p class="sub" id="library-sub"></p></div>
            <div class="acts2"><button type="button" class="btn" id="library-clear" aria-pressed="false">What can I clear?</button><button type="button" class="btn" id="add-open" aria-expanded="false" aria-controls="add">Add a model</button></div></div>
          <section class="add" id="add" hidden aria-label="Add a model">
            <div class="add-row" id="add-row"><input type="text" id="add-source" aria-label="Model to add" placeholder="owner/name, or a folder or .gguf path" spellcheck="false" autocomplete="off" autocapitalize="off">
              <button type="button" class="btn sm" id="add-check">Check</button><button type="button" class="btn sm" id="add-browse">Browse…</button></div>
            <div class="add-row" id="add-base-row" hidden><label for="add-base">Add as</label><select id="add-base"></select></div>
            <p class="add-info" id="add-info" role="status"></p>
            <div class="acts2"><button type="button" class="btn main sm" id="add-go" hidden>Add model</button><button type="button" class="btn sm" id="add-to" hidden>Write it elsewhere…</button></div>
          </section>
          <div id="storage-recovery"></div>
          <div class="space">
            <div><div class="sheets" id="sheets"></div>
              <p class="fine" id="disk-budget"></p><p class="note" id="storage-read" role="status"></p><button type="button" class="link sm" id="storage-refresh">Check the drives again</button></div>
            <div><div id="model-list"></div><p class="note" id="model-list-why" role="status"></p><p class="note" id="storage-why" role="status"></p><p class="note said" id="storage-note" role="status"></p></div>
          </div>
          <div id="dock" hidden><section id="experts" aria-label="Where this model is read from">
            <div id="x-now"><div id="x-sources"></div><p id="x-said" role="status"></p><p id="x-speed"></p><p id="x-unused"></p>
              <div class="acts2" id="x-acts"></div><p class="note" id="x-acts-why" role="status"></p></div>
            <fieldset id="x-change" hidden><h3 id="x-change-head">Where the hot copy goes</h3>
              <p id="x-change-text"></p>
              <div class="pick" id="x-drives" role="radiogroup" aria-labelledby="x-change-head"></div>
              <div id="x-folder-row"><span id="x-folder-text"></span> <button type="button" class="link sm" id="x-folder">Choose another folder…</button></div>
              <div id="x-size-row"><div class="qh"><h3>Size, <span id="x-size"></span></h3><button type="button" class="tog" id="x-auto" aria-pressed="false">Automatic</button></div>
                <div class="land"><canvas id="land" aria-hidden="true"></canvas>
                  <input type="range" id="x-cap" min="0" max="1" step="1" value="0" aria-label="Size of the hot copy" aria-describedby="x-size-note x-size-edge">
                  <div class="ends" id="x-ends" aria-hidden="true"><span>Most used experts</span><span>Least used</span></div></div>
                <p id="x-size-note"></p><p id="x-size-edge"></p><div id="x-hundred"></div></div>
              <label class="check" id="x-keep-row" hidden><input type="checkbox" id="x-keep"><span>Keep this size when another model is loaded</span></label>
              <p id="x-plan" role="status"></p>
              <div class="acts2"><button type="button" class="btn main sm" id="x-use">Change size</button><button type="button" class="link sm" id="x-cancel">Cancel</button></div>
              <div id="x-places-row" hidden><h3 id="x-places-head">More drives</h3><p>A further copy on another drive, so more of them read at once.</p>
                <div id="x-places" role="group" aria-labelledby="x-places-head"></div>
                <div class="acts2"><button type="button" class="btn sm" id="x-places-save" aria-describedby="x-places-why">Save drives</button><span class="fine" id="x-places-why"></span></div></div></fieldset>
            <p class="note said" id="experts-note" role="status"></p>
          </section></div>
        </div>
        <div class="wrap" id="view-saved" hidden>
          <div class="top"><h1>Saved</h1></div>
          <section class="sec"><h2>Presets</h2><p>A model with its settings, under one name. Use one and Origami switches to it.</p>
            <div class="notes" id="presets"></div>
            <div class="add-row preset-new"><input type="text" id="preset-name" aria-label="Name for a new preset" placeholder="A name, such as Long chats" maxlength="64" spellcheck="false" autocomplete="off">
              <button type="button" class="btn sm" id="preset-save">Save the settings in use as a preset</button></div>
            <p class="note said" id="preset-note" role="status"></p><p class="note" id="preset-why" role="status"></p></section>
          <section class="sec"><h2>Prompts Origami remembers</h2><p>Text it has already read, so the next message starts at once. Fold a corner to keep one: kept prompts stay, the others make room for newer ones.</p>
            <div class="strip mods" id="prompt-models" role="radiogroup" aria-label="Model"></div>
            <div id="prompts"></div><p class="note said" id="prompt-note" role="status"></p></section>
        </div>
        <div class="wrap" id="view-settings" hidden>
          <div class="top"><h1>Settings</h1><section class="update" id="update" hidden aria-label="Update"><p><b id="update-title"></b> <a id="update-link" href="https://github.com/janji/origami/releases" target="_blank" rel="noopener noreferrer">Release notes</a></p>
            <p id="update-summary"></p><p id="update-replies"></p>
            <details><summary>How to update</summary><pre class="pv-text" id="update-commands" tabindex="0" aria-label="Commands that update Origami"></pre><button type="button" class="link sm" data-copy="update-commands" aria-label="Copy the update commands">Copy</button>
              <p id="update-restart"></p><p class="note said" id="update-note" role="status"></p></details></section></div>
          <section class="sec"><h2>How it answers</h2><p id="tune-for"></p>
            <p class="empty" id="setup-empty" hidden>These show once a model runs.</p>
            <div id="tune"><fieldset class="set" id="dials">
              <div class="q dial" id="d-context"><h3 id="l-context">How much can it keep in mind?</h3><p id="h-context"></p>
                <input type="range" id="context" min="0" max="4" step="1" value="0" hidden><div class="strip" id="t-context" role="radiogroup" aria-labelledby="l-context" aria-describedby="h-context"></div><p class="effect" id="e-context"></p></div>
              <div class="q dial" id="d-quality"><h3 id="l-quality">How faithful should it be?</h3><p id="h-quality"></p>
                <input type="range" id="quality" min="0" max="0" step="1" value="0" hidden><div class="strip" id="t-quality" role="radiogroup" aria-labelledby="l-quality" aria-describedby="h-quality"></div><p class="effect" id="e-quality"></p></div>
              <div class="q dial" id="d-reasoning"><h3 id="l-reasoning">How long may it think?</h3><p id="h-reasoning"></p>
                <input type="range" id="reasoning" min="0" max="4" step="1" value="0" hidden><div class="strip" id="t-reasoning" role="radiogroup" aria-labelledby="l-reasoning" aria-describedby="h-reasoning"></div>
                <div id="d-override" hidden><p id="l-override">And when an app asks for a level of its own?</p>
                  <input type="range" id="override" min="0" max="1" step="1" value="0" hidden><div class="strip" id="t-override" role="radiogroup" aria-labelledby="l-override" aria-describedby="h-override"></div><p id="h-override"></p></div></div>
              <div class="q dial" id="d-memory"><div class="qh"><h3><label for="memory">How much memory may it take?</label></h3><span><output id="o-memory" for="memory"></output><button type="button" class="tog" id="auto" aria-pressed="true">Automatic</button></span></div><p id="h-memory"></p>
                <div id="mem"></div>
                <input type="range" id="memory" min="0" max="1" step="1" value="0" aria-describedby="h-memory"><p class="effect" id="e-memory"></p><p class="note" id="fits"></p>
                <div id="health"></div><p class="note" id="health-why" role="status"></p><button type="button" class="link sm" id="health-reload" hidden>Reload to apply</button><p class="note said" id="health-note" role="status"></p>
                <div class="wired" id="wired-memory" hidden><p class="note" id="wired-state"></p>
                  <button type="button" class="btn sm" id="wired-restore" hidden>Restore macOS ceiling</button><p class="note said" id="wired-note" role="status"></p><p class="note" id="wired-restore-why" role="status"></p>
                  <details><summary>Memory figures</summary>
                    <dl><dt>Saved limit</dt><dd id="wired-saved"></dd><dt>Loaded limit</dt><dd id="wired-active"></dd><dt>Allowed right now</dt><dd id="wired-usable"></dd><dt>Origami's memory</dt><dd id="wired-footprint"></dd>
                      <dt>macOS ceiling</dt><dd id="wired-system"></dd><dt>The GPU's own suggestion</dt><dd id="wired-metal"></dd></dl><p class="fine" id="wired-help"></p></details></div></div>
            </fieldset></div>
            <div class="acts2 last"><button type="button" class="btn sm" id="restore" hidden>Restore last working settings</button><span class="note said" id="restore-note"></span><span class="note" id="restore-why" role="status"></span></div>
          </section>
          <section class="sec"><h2>Apps and devices</h2><p>Origami has no chat window of its own: apps on this Mac, or on your network, talk to it.</p>
            <div class="set">
              <div class="q" id="connect"><h3>Connect an app</h3><p>Paste these into any app that lets you add your own model. Apps made for OpenAI, Anthropic or Ollama all work.</p>
                <div class="cp"><span id="c-url-label">Address</span><code id="c-url" aria-labelledby="c-url-label"></code><button type="button" class="link sm" data-copy="c-url" aria-label="Copy the address">Copy</button></div>
                <div class="cp"><span id="c-model-label">Model</span><code id="c-model" aria-labelledby="c-model-label"></code><button type="button" class="link sm" data-copy="c-model" aria-label="Copy the model name">Copy</button></div>
                <div class="cp"><span>Key</span><span id="c-key">anything</span></div>
                <details><summary>Thinking levels, and the Pi agent</summary>
                  <p>Apps choose how long it thinks with <code>reasoning_effort</code>: none, minimal, low, medium, high, xhigh or max. Those that read <code>/v1/models</code> find the levels there. Pi reads a model's levels only from its own settings: put this in <code>~/.pi/agent/models.json</code>, choose the model with <code>/model</code>, and <code>/thinking</code> offers every level.</p>
                  <pre class="pv-text" id="c-pi" tabindex="0" aria-label="Pi's models.json"></pre><button type="button" class="link sm" data-copy="c-pi" aria-label="Copy Pi's models.json">Copy</button></details>
                <p class="note said" id="connect-note" role="status"></p></div>
              <div class="q" id="access"><h3 id="l-listen">Who can use it?</h3><p id="acc-local-hint"></p>
                <div class="strip" id="acc-listen" role="radiogroup" aria-labelledby="l-listen">
                  <label><input type="radio" name="listen" id="acc-local" value="local"><span>This Mac only</span></label>
                  <label><input type="radio" name="listen" id="acc-lan" value="lan"><span>This network too</span></label></div>
                <div id="acc-key-row" hidden><label class="check"><input type="checkbox" id="acc-key" aria-describedby="acc-key-hint"><span>Other devices need the key</span></label>
                  <p class="fine" id="acc-key-hint"></p></div>
                <div class="acts2"><button type="button" class="btn sm" id="acc-save">Save</button><button type="button" class="btn sm" id="acc-restart" hidden>Restart Origami now</button></div><p class="note" id="acc-save-why" role="status"></p>
                <p class="note said" id="acc-note" role="status"></p>
                <div id="acc-open-box" hidden><h3 id="acc-open-head">Open it on another device</h3>
                  <p id="acc-open-hint"></p>
                  <img class="acc-qr" id="acc-qr" alt="" hidden>
                  <div class="cp"><span id="acc-url-label">Address</span><code id="acc-url" aria-labelledby="acc-url-label"></code><button type="button" class="link sm" data-copy="acc-url" aria-label="Copy the address">Copy</button></div>
                  <div class="cp" id="acc-more-row"><span id="acc-more-label">Or</span><code id="acc-more" aria-labelledby="acc-more-label"></code></div>
                  <div class="cp" id="acc-key-show"><span id="acc-keytext-label">Key</span><code id="acc-keytext" aria-labelledby="acc-keytext-label"></code><button type="button" class="link sm" data-copy="acc-keytext" aria-label="Copy the key">Copy</button></div>
                  <p class="note said" id="acc-copy-note" role="status"></p></div></div>
            </div></section>
          <section class="sec"><h2>Fine tuning</h2><p>Nothing here needs touching. It is for experiments, and for finding out what happened.</p>
            <details class="fold" id="sampling"><summary><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1l9 7-9 7z" fill="#94b5a4"/><path d="M4 1l9 7H4z" fill="#d8efe3"/></svg><b>Word choice</b><span>How it picks each word.<span id="sm-hint"></span></span></summary><div>
              <fieldset id="sm-group">
                <div class="strip short" id="sm-choice" role="radiogroup" aria-label="Word choice">
                  <label><input type="radio" name="sampling" id="sm-recommended" value="recommended"><span>As the model's makers advise</span></label>
                  <label><input type="radio" name="sampling" id="sm-custom" value="custom"><span>My own</span></label></div>
                <p class="fine" id="sm-source"></p>
              <div class="sm-modes"><table><thead><tr><th>The model's</th><th class="r">Thinking</th><th class="r">Not thinking</th><th class="r">With tools</th></tr></thead>
                <tbody id="sm-table"></tbody></table></div>
              <fieldset class="sm-dials" id="sm-dials">
                <div class="dial"><div class="qh"><span><label for="sm-temperature">Creativity</label><span class="tech">temperature</span></span><output id="o-sm-temperature" for="sm-temperature"></output></div>
                  <input type="range" id="sm-temperature" min="0" max="2" step="0.05" value="0.7"><span class="sm-mark" id="m-sm-temperature" aria-hidden="true" hidden></span><p class="hint">0 = always the most likely word, the same reply every time; higher = more varied.</p></div>
                <div class="dial"><div class="qh"><span><label for="sm-top_p">Word pool</label><span class="tech">top_p</span></span><output id="o-sm-top_p" for="sm-top_p"></output></div>
                  <input type="range" id="sm-top_p" min="0.05" max="1" step="0.05" value="0.8"><span class="sm-mark" id="m-sm-top_p" aria-hidden="true" hidden></span><p class="hint">Draws from the likeliest words that together hold this share of the chance; 1 = every word.</p></div>
                <div class="dial"><div class="qh"><span><label for="sm-top_k">Shortlist</label><span class="tech">top_k</span></span><output id="o-sm-top_k" for="sm-top_k"></output></div>
                  <input type="range" id="sm-top_k" min="0" max="100" step="1" value="20"><span class="sm-mark" id="m-sm-top_k" aria-hidden="true" hidden></span><p class="hint">Draws from this many of the likeliest words; 0 = no limit.</p></div>
                <div class="dial"><div class="qh"><span><label for="sm-min_p">Minimum chance</label><span class="tech">min_p</span></span><output id="o-sm-min_p" for="sm-min_p"></output></div>
                  <input type="range" id="sm-min_p" min="0" max="0.5" step="0.01" value="0"><span class="sm-mark" id="m-sm-min_p" aria-hidden="true" hidden></span><p class="hint">Leaves out words below this share of the likeliest word's chance; 0 = none.</p></div>
                <div class="dial"><div class="qh"><span><label for="sm-presence_penalty">Repetition brake</label><span class="tech">presence_penalty</span></span><output id="o-sm-presence_penalty" for="sm-presence_penalty"></output></div>
                  <input type="range" id="sm-presence_penalty" min="0" max="2" step="0.1" value="0"><span class="sm-mark" id="m-sm-presence_penalty" aria-hidden="true" hidden></span><p class="hint">Above 0, words already used come back less often.</p></div>
              </fieldset>
                <label class="check"><input type="checkbox" id="sm-override"><span>Use these even when an app sends its own</span></label>
              </fieldset>
              <div class="acts2"><button type="button" class="link sm" id="sm-reset">Back to the makers' advice</button></div><p class="note said" id="sm-note" role="status"></p></div></details>
            <details class="fold" id="selftune"><summary><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1l9 7-9 7z" fill="#94b5a4"/><path d="M4 1l9 7H4z" fill="#d8efe3"/></svg><b>Tune for this Mac</b><span id="st-line">Times it here and suggests settings</span></summary><div>
              <p><span id="basis"></span> <button type="button" class="btn sm" id="measure">Time a short reply</button></p>
              <div class="tune-options" id="st-options">
                <label>Find<select id="st-mode"><option value="memory">The fastest memory limit</option><option value="tradeoffs">The speed of each quality level</option></select></label>
                <label id="st-budget-label">Time limit<select id="st-budget"><option value="" selected>8 min</option><option value="15">15 min</option><option value="30">30 min</option></select></label>
                <label id="st-floor-label" hidden>Lowest quality<select id="st-floor"></select></label></div>
              <p id="st-scope">Reloads the model at a few memory limits (10 to 20 minutes) and suggests the highest this Mac keeps without cutting or swapping. Your setting is not changed.</p>
              <details><summary>What is tested</summary><p>The fastest memory limit: a long prompt, then two writing prompts at each limit; a limit macOS cut or swapped for is out, and your saved limit is reloaded at the end. The speed of each quality level: writing prompts at each level with your thinking setting, after a warm-up, at temperature 0; saved settings stay unchanged until you apply one.</p></details>
              <div class="acts2"><button type="button" class="btn sm" id="st-go">Run tuning</button><button type="button" class="link sm" id="st-reload" hidden>Reload to apply</button></div>
              <p class="note" id="st-why" role="status"></p><p class="note" id="st-note" role="status"></p><div id="st-result"></div></div></details>
            <details class="fold" id="advanced"><summary><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1l9 7-9 7z" fill="#94b5a4"/><path d="M4 1l9 7H4z" fill="#d8efe3"/></svg><b>Every other setting</b><span>Switches most people never need, each explained</span></summary><div>
              <p>Leave a field empty for its default. Presets keep these too, except the server group.</p>
              <div id="adv-groups"></div>
              <div class="acts2"><button type="button" class="btn main sm" id="adv-save">Save</button><button type="button" class="link sm" id="adv-discard">Discard</button><button type="button" class="btn sm" id="adv-restart" hidden>Restart Origami now</button></div>
              <p class="note" id="adv-why" role="status"></p><p class="note said" id="adv-note" role="status"></p></div></details>
            <details class="fold" id="folder-settings"><summary><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1l9 7-9 7z" fill="#94b5a4"/><path d="M4 1l9 7H4z" fill="#d8efe3"/></svg><b>Folders</b><span>Where remembered prompts go, and where to look for models</span></summary><div>
              <div id="folders"></div><p class="note said" id="folders-note" role="status"></p><button type="button" class="btn sm" id="folders-reload" hidden>Reload now</button></div></details>
            <details class="fold" id="diary"><summary><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1l9 7-9 7z" fill="#94b5a4"/><path d="M4 1l9 7H4z" fill="#d8efe3"/></svg><b>What happened</b><span>A diary of what Origami did by itself, newest first</span></summary><div><div id="events"></div></div></details>
          </section>
          <footer id="footer"></footer>
        </div>
        <div class="savebar" id="savebar" hidden><div class="wrap"><div class="said-what"><p id="save-state" role="status">Connecting…</p><p class="fine" id="overall"></p><p class="fine" id="pending-text"></p><p class="note" id="apply-note" role="status"></p><p class="note" id="save-why" role="status"></p>
          <div id="review" hidden><p id="review-text" role="status"></p><div class="acts2"><button type="button" class="btn main sm" id="review-keep">Keep mine</button><button type="button" class="btn sm" id="review-take">Take theirs</button></div></div></div>
          <div class="acts2"><button type="button" class="btn main sm" id="apply" disabled>Save and reload</button><button type="button" class="btn main sm" id="reload-saved" hidden>Reload to apply</button><button type="button" class="link sm" id="save">Save for later</button><button type="button" class="link sm" id="discard">Discard</button><button type="button" class="link sm" id="pending-discard" hidden>Discard the saved change</button></div></div></div>
        </fieldset></main>
        <dialog class="fs" id="fs" aria-labelledby="fs-title">
          <div class="fs-head"><h2 id="fs-title">Choose a folder</h2><button type="button" id="fs-close">Close</button></div>
          <nav aria-label="Folder path"><ol class="fs-crumbs" id="fs-crumbs"></ol></nav>
          <p class="note" id="fs-host"></p><div class="fs-path"><input type="text" id="fs-path" aria-label="Folder path on the server" placeholder="Paste a host folder path"><button type="button" id="fs-go">Go</button></div><input type="search" id="fs-search" aria-label="Filter folders" placeholder="Filter this folder">
          <div class="fs-body">
            <div class="fs-places"><span class="label" id="fs-places-label">Drives and places</span><ul id="fs-roots" aria-labelledby="fs-places-label"></ul></div>
            <div><span class="label" id="fs-here">Folders</span><ul id="fs-list" aria-labelledby="fs-here"></ul></div>
          </div>
          <button type="button" id="fs-more" hidden>Next page</button>
          <p class="note" id="fs-note" role="status"></p>
          <div class="fs-new" id="fs-new" hidden><input type="text" id="fs-name" aria-label="New folder name" placeholder="New folder name" spellcheck="false" autocomplete="off" autocapitalize="off">
            <button type="button" id="fs-make">Create</button></div>
          <div class="actions"><a class="button" id="fs-settings" href="x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders" hidden>Open Privacy settings</a>
            <button type="button" id="fs-mkdir">New folder</button><button type="button" class="primary" id="fs-choose">Choose this folder</button></div>
        </dialog>
        <dialog class="fs" id="storage-confirm" aria-labelledby="storage-confirm-title"><div class="fs-head"><h2 id="storage-confirm-title"></h2><button type="button" id="storage-cancel">Cancel</button></div><div id="storage-confirm-body"></div><div class="actions"><button type="button" class="primary" id="storage-accept">Continue</button></div></dialog>
        <dialog class="fs pv" id="pv" aria-labelledby="pv-title">
          <div class="fs-head"><h2 id="pv-title">Saved prompt</h2><button type="button" id="pv-close">Close</button></div>
          <p class="note" id="pv-meta"></p>
          <pre class="pv-text" id="pv-text" tabindex="0" aria-label="Saved text"></pre>
          <textarea class="pv-text" id="pv-edit" aria-label="System prompt text" spellcheck="false" hidden></textarea>
          <div class="add-row"><input type="text" id="pv-name" aria-label="Name" placeholder="Name" spellcheck="false" autocomplete="off" autocapitalize="off">
            <button type="button" id="pv-rename">Rename</button></div>
          <p class="note" id="pv-note" role="status"></p>
          <div class="actions" id="pv-actions"><button type="button" id="pv-keep" aria-pressed="false">Keep</button>
            <button type="button" id="pv-edit-start">Edit text</button><button type="button" id="pv-delete">Delete</button></div>
          <div class="actions" id="pv-confirm" hidden><span>Delete this saved prompt and its files?</span>
            <button type="button" id="pv-delete-yes">Delete</button><button type="button" id="pv-delete-no">Cancel</button></div>
        </dialog>
        <dialog class="fs ask" id="ask" aria-labelledby="ask-title" aria-describedby="ask-text">
          <h2 id="ask-title"></h2><p id="ask-text"></p>
          <input type="text" id="ask-input" aria-labelledby="ask-title" spellcheck="false" autocomplete="off" hidden>
          <div class="actions"><button type="button" id="ask-no">Cancel</button><button type="button" class="primary" id="ask-yes">Continue</button></div>
        </dialog>
        <div class="toasts" id="toasts" aria-hidden="true"></div>
        <script>
        \#(DashboardPaper.js)
        \#(DashboardScript.js)
        </script>
        </body>
        </html>
        """#
}
