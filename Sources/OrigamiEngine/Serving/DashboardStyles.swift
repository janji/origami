enum DashboardStyles {
    static let css = #"""
        /* A HUD console, dark only. The left rail is the machine: the crane as the live state, the state plate, the model,
           Start or Stop, the four views. The right side is panels with chamfered corners holding drawn measurements.
           Pale phosphor ink; phosphor mint is live and the primary action, amber is work and what waits for you, red is
           failure. Labels, values and buttons in monospace capitals; sentences in the system sans. Nothing moves the
           layout on hover or focus: explanations open on request. */
        :root {
          --bg: #060807; --rail: #090d0b; --panel: #0b100e; --panel-2: #111814; --line: #1b2520; --line-2: #2e3d35; --track: #151d19;
          --ink: #d8efe3; --ink-rgb: 216, 239, 227; --ink-2: #93a99d; --dim: #70857a;
          --sig: #8cffc9; --sig-rgb: 140, 255, 201; --sig-ink: #03120a; --amber: #ffb84d; --amber-rgb: 255, 184, 77; --bad: #ff6a5c; --bad-rgb: 255, 106, 92;
          --glow: 0 0 12px rgba(var(--sig-rgb), .5); --ink-glow: 0 0 10px rgba(var(--ink-rgb), .45);
          --hatch: repeating-linear-gradient(-45deg, currentColor 0 1px, transparent 1px 5px);
          /* The crane's characters, per state (the script reads them from the canvas). */
          --art-hi: 236, 252, 244; --art-lo: 70, 128, 100; --art-dot: 46, 64, 55; --art-bg: 9, 13, 11; --art-accent: 255, 184, 77; --art-band: 140, 255, 201;
          --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace;
          --sans: system-ui, -apple-system, "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
          --ease: cubic-bezier(.16, 1, .3, 1);
          --cut: 12px;
          /* Added to the home screen, the page runs full screen under a see-through status bar (and a notch, sideways). */
          --safe-top: env(safe-area-inset-top, 0px); --safe-right: env(safe-area-inset-right, 0px);
          --safe-bottom: env(safe-area-inset-bottom, 0px); --safe-left: env(safe-area-inset-left, 0px);
          color-scheme: dark;
        }
        * { box-sizing: border-box; }
        [hidden] { display: none !important; }
        html { -webkit-text-size-adjust: 100%; scrollbar-color: var(--line-2) var(--bg); background: var(--bg); }
        body { margin: 0; color: var(--ink); font: 14px/1.5 var(--sans); caret-color: var(--sig); font-variant-numeric: tabular-nums; background: var(--bg); }
        /* Faint scanlines over everything: one fixed layer, nothing to repaint. */
        body::before { content: ""; position: fixed; inset: 0; z-index: 40; pointer-events: none; background: repeating-linear-gradient(0deg, rgba(0, 0, 0, .18) 0 1px, transparent 1px 3px); }
        ::selection { background: var(--sig); color: var(--sig-ink); }
        :focus-visible { outline: 2px solid var(--sig); outline-offset: 2px; }
        ::-webkit-scrollbar { width: 10px; height: 10px; } ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: var(--line-2); border: 3px solid var(--bg); }
        .label, th, summary, button, .button, .chip, .badge, output, .ticks, .sum-hint, code, .mono { font-family: var(--mono); }
        .label, th, summary, button, .button, .chip { font-size: 11px; font-weight: 500; letter-spacing: .12em; text-transform: uppercase; }
        .muted { color: var(--ink-2); }
        fieldset { margin: 0; padding: 0; border: 0; min-width: 0; }
        code { font-size: 12px; color: var(--sig); background: var(--panel-2); padding: 1px 6px; overflow-wrap: anywhere; }
        a { color: var(--ink); text-underline-offset: 3px; text-decoration-color: var(--line-2); }
        a:hover { color: var(--sig); text-decoration-color: currentColor; }
        h1, h2, h3 { margin: 0; }
        /* What an action said (saved, failed, working) shows as a toast; the note itself stays for screen readers. */
        .said { position: absolute; width: 1px; height: 1px; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }

        /* A HUD panel: a hairline frame with its top-left and bottom-right corners cut, the top-left edge brighter. */
        .hud, .hrow { position: relative; isolation: isolate; }
        .dials > .dial::before, .dials > .dial::after, .hud::before, .hrow::before, .hud::after, .hrow::after { content: ""; position: absolute; z-index: -1; pointer-events: none;
          clip-path: polygon(var(--cut) 0, 100% 0, 100% calc(100% - var(--cut)), calc(100% - var(--cut)) 100%, 0 100%, 0 var(--cut)); }
        .dials > .dial::before, .hud::before, .hrow::before { inset: 0; --edge: var(--line-2); --hi: var(--ink-2);
          background: linear-gradient(var(--hi), var(--hi)) var(--cut) 0 / 56px 1px no-repeat, linear-gradient(var(--hi), var(--hi)) 0 var(--cut) / 1px 28px no-repeat,
            linear-gradient(135deg, transparent calc(50% - 1px), var(--hi) calc(50% - 1px) calc(50% + .5px), transparent calc(50% + .5px)) 0 0 / var(--cut) var(--cut) no-repeat, var(--edge); }
        .dials > .dial::after, .hud::after, .hrow::after { inset: 1px; background: linear-gradient(180deg, rgba(var(--ink-rgb), .025), transparent 120px), var(--panel); }

        /* The shell: the rail, then the work */
        .shell { display: grid; grid-template-columns: 296px minmax(0, 1fr); min-height: 100vh; background: linear-gradient(90deg, var(--rail) 295px, var(--line) 295px 296px, transparent 296px); }
        .main { min-width: 0; max-width: 1220px; width: 100%; padding: 28px max(36px, var(--safe-right)) 0 36px; display: flex; flex-direction: column; gap: 20px; }
        #view-run, #view-setup, #view-library, #view-settings { display: flex; flex-direction: column; gap: 20px; min-width: 0; }

        /* The rail */
        .rail { position: sticky; top: 0; align-self: start; height: 100vh; overflow-y: auto; scrollbar-width: none; display: flex; flex-direction: column; gap: 16px;
          padding: calc(20px + var(--safe-top)) 18px calc(18px + var(--safe-bottom)) max(18px, var(--safe-left)); }
        .brand { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; padding: 0 2px; }
        .wordmark { font: 600 13px var(--mono); letter-spacing: .42em; color: var(--ink); text-shadow: var(--ink-glow); }
        .ver { font: 11px var(--mono); letter-spacing: .08em; color: var(--dim); }
        .crane { height: 196px; flex: none; overflow: hidden; }
        .art { position: absolute; inset: 1px; display: block; width: calc(100% - 2px); height: calc(100% - 2px); filter: drop-shadow(0 0 4px rgba(var(--ink-rgb), .7)) drop-shadow(0 0 16px rgba(var(--sig-rgb), .45)); transition: filter .4s ease-out, opacity .4s ease-out; }
        /* The crane is the state: bright and breathing when ready, lit by a moving band while it works, scanned in while
           the model loads, dim when stopped, red when it failed. */
        #page[data-state="stopped"] .art, #page[data-state="down"] .art, #page:disabled .art { --art-hi: 132, 156, 144; --art-lo: 40, 56, 48; filter: drop-shadow(0 0 4px rgba(var(--ink-rgb), .18)); }
        #page[data-state="failed"] .art { --art-hi: 255, 106, 92; --art-lo: 90, 34, 30; filter: drop-shadow(0 0 7px rgba(var(--bad-rgb), .4)); }
        #page:is([data-state="busy"], [data-state="loading"], [data-state="reloading"], [data-state="stopping"]) .crane::before { --hi: var(--amber); }
        #page[data-state="failed"] .crane::before { --hi: var(--bad); }
        #page[data-state="ready"] .crane::before { --hi: var(--sig); }
        #page[data-state="busy"] .art { filter: drop-shadow(0 0 6px rgba(var(--amber-rgb), .45)) drop-shadow(0 0 22px rgba(var(--sig-rgb), .2)); }
        #page:is([data-state="busy"], [data-state="loading"], [data-state="reloading"], [data-state="stopping"]) .art { --art-band: 255, 184, 77; --art-hi: 255, 214, 150; --art-lo: 104, 74, 34; }
        @keyframes breathe { 50% { opacity: .78; } }
        @media (prefers-reduced-motion: no-preference) { #page[data-state="ready"] .art { animation: breathe 5s ease-in-out infinite; } }
        .state { display: flex; flex-direction: column; gap: 8px; margin-top: -4px; }
        /* The state plate. Its mark differs by shape as well as colour: ready a filled square, working a turning ring,
           loading a hollow square, failed a ringed one, stopped a dim one. Ready is the filled, lit plate. */
        .chip { display: flex; align-items: center; gap: 10px; min-height: 34px; padding: 0 14px; white-space: nowrap; color: var(--ink-2); background: var(--panel-2);
          clip-path: polygon(0 0, 100% 0, calc(100% - 12px) 100%, 0 100%); font-size: 12px; font-weight: 700; letter-spacing: .2em; transition: background-color .2s ease-out, color .2s ease-out; }
        .chip i { flex: none; width: 8px; height: 8px; background: var(--dim); }
        .chip[data-state="ready"] { color: var(--sig-ink); background: var(--sig); box-shadow: var(--glow); }
        .chip[data-state="ready"] i { background: var(--sig-ink); }
        .chip:is([data-state="busy"], [data-state="reloading"], [data-state="loading"], [data-state="stopping"]) { color: var(--amber); background: repeating-linear-gradient(-45deg, rgba(var(--amber-rgb), .22) 0 1px, transparent 1px 7.07px) 0 0 / 20px 100%, rgba(var(--amber-rgb), .1); }
        .chip:is([data-state="busy"], [data-state="reloading"]) i { background: var(--amber); }
        .chip:is([data-state="loading"], [data-state="stopping"]) i { background: transparent; border: 1px solid var(--amber); }
        .chip[data-state="failed"] { color: #1a0503; background: var(--bad); }
        .chip[data-state="failed"] i { background: #1a0503; outline: 1px solid #1a0503; outline-offset: 2px; }
        /* Stopped: the rail keeps Start; the panel on Now says what stopping did. */
        #page[data-state="stopped"] .live-text, #first [data-first="start"] { display: none; }
        .live-text { margin: 0; min-height: 3em; font-size: 12.5px; line-height: 1.5; color: var(--ink-2); overflow-wrap: anywhere; }
        .live-text .key { display: inline-block; width: 7px; height: 7px; background: var(--dim); margin-right: 5px; }
        /* A prompt being read: a bar fills under the state, its reused part dim. */
        .readline { position: relative; height: 4px; background: var(--track); }
        .readline span { position: absolute; top: 0; height: 4px; transition: width .25s ease-out, left .25s ease-out; }
        #reused { left: 0; background: var(--dim); }
        #read { background: var(--amber); box-shadow: 0 0 10px rgba(var(--amber-rgb), .7); }
        /* The hot copy's chip shows only while the copy is being built; Health says the rest. */
        a.chip { min-height: 26px; font-size: 11px; letter-spacing: .1em; font-weight: 500; text-decoration: none; }
        a.chip:not([data-state="busy"]) { display: none; }
        .x-chip-name { color: var(--ink-2); }
        /* The model: its name is the menu that switches it, then what it runs as, then its one action. */
        .model { display: flex; flex-direction: column; gap: 10px; padding-top: 14px; border-top: 1px solid var(--line); }
        .hero-name { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
        h1 { font: 600 14px/1.35 var(--mono); overflow-wrap: anywhere; }
        .lede, .lede:empty, .note:empty, .badges:empty { display: none; }
        .picker { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
        .picker .label, .model-label { color: var(--dim); font-size: 10px; letter-spacing: .16em; }
        .picker .select { width: 100%; }
        .picker select { font-family: var(--mono); font-weight: 600; white-space: normal; }
        /* The heading shows by itself only while there is no menu, while a model loads, or while another model is chosen and not loaded yet. */
        #page:not([data-state="loading"]):not([data-state="reloading"]):not([data-choosing]) .hero-name:has(.picker:not([hidden])) h1 { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
        /* No model yet: the rail names none; the path on Now says what comes first. */
        #page[data-state="down"] .hero-name { display: none; }
        #page[data-choosing] h1::before { content: "Running "; display: block; font-size: 10px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--dim); }
        #page:is([data-state="loading"], [data-state="reloading"]) .picker { display: none; }
        .badges { display: flex; flex-wrap: wrap; gap: 6px; margin: 0; }
        .badge { font-size: 10.5px; letter-spacing: .06em; padding: 3px 7px; border: 1px solid var(--line-2); color: var(--ink-2); white-space: nowrap; }
        .badge b { color: var(--ink); font-weight: 500; }
        .badge[data-b="differs"] { border-color: rgba(var(--amber-rgb), .6); color: var(--amber); white-space: normal; }
        .badge[data-b="differs"] b { color: inherit; }
        .model button.start, .power { width: 100%; }
        .model .note { margin: 0; }
        .power[data-starts="true"]:not(:disabled) { background: var(--sig); color: var(--sig-ink); border-color: var(--sig); font-weight: 700; box-shadow: var(--glow); }
        /* The views: an icon and a word; the open one is a lit plate. */
        .views { display: flex; flex-direction: column; gap: 2px; padding-top: 14px; border-top: 1px solid var(--line); }
        .views button { display: flex; align-items: center; gap: 12px; width: 100%; min-height: 40px; padding: 0 12px; border: 0; background: none; color: var(--ink-2); text-align: left; font-size: 12px; letter-spacing: .16em;
          clip-path: polygon(0 0, 100% 0, calc(100% - 10px) 100%, 0 100%); }
        .views svg { flex: none; width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.3; stroke-linecap: square; }
        .views button[aria-current="page"] { color: var(--ink); background: var(--panel-2); text-shadow: var(--ink-glow); }
        .views button[aria-current="page"] svg { stroke: var(--sig); filter: drop-shadow(0 0 4px rgba(var(--sig-rgb), .7)); }
        .views button i { font-style: normal; color: var(--amber); margin-left: auto; font-size: 10px; }
        .views button i:empty { display: none; }
        .rail-foot { margin-top: auto; padding-top: 12px; font: 10.5px/1.6 var(--mono); letter-spacing: .04em; color: var(--dim); overflow-wrap: anywhere; }
        .rail-foot:empty { display: none; }

        /* Buttons, and Origami's state on them. A button is a hairline box that lights up under the pointer; the primary one
           is a filled plate. Busy: a drifting hatch and the action's word ("Deleting…"), no second press. Failed: red and a
           cross. Waiting for you: amber. Disabled: dashed, dim, the not-allowed cursor, and its reason beside it. */
        button, .button { color: var(--ink); background: transparent; border: 1px solid var(--line-2); border-radius: 0; padding: 8px 13px; cursor: pointer; line-height: 1.3;
          transition: background-color .15s ease-out, color .15s ease-out, border-color .15s ease-out, box-shadow .15s ease-out; }
        .button { display: inline-block; text-decoration: none; }
        /* Hover only where a pointer hovers: a touch screen keeps the last tap's hover. */
        @media (hover: hover) {
          button:hover:not(:disabled), .button:hover { color: var(--sig); border-color: var(--sig); background: rgba(var(--sig-rgb), .07); box-shadow: 0 6px 18px -10px rgba(var(--sig-rgb), .7); }
          .views button:hover:not(:disabled) { background: rgba(var(--ink-rgb), .04); box-shadow: none; color: var(--ink); }
          button.primary:hover:not(:disabled), .power[data-starts="true"]:hover:not(:disabled), .auto[aria-pressed="true"]:hover:not(:disabled), .x-unit [aria-pressed="true"]:hover:not(:disabled), .x-acts [aria-expanded="true"]:hover:not(:disabled) { background: #c2ffe3; color: var(--sig-ink); box-shadow: 0 0 0 1px var(--sig), 0 8px 26px -6px rgba(var(--sig-rgb), .8); }
        }
        button:active:not(:disabled) { background: rgba(var(--sig-rgb), .14); }
        button:disabled { color: var(--dim); border-style: dashed; border-color: var(--line-2); cursor: not-allowed; }
        button.primary { background: var(--sig); color: var(--sig-ink); border-color: var(--sig); font-weight: 700; padding: 11px 18px; box-shadow: 0 6px 22px -10px rgba(var(--sig-rgb), .8); }
        button.primary:disabled { background: transparent; color: var(--dim); border-color: var(--line-2); box-shadow: none; }
        button.small, .measure { padding: 5px 10px; font-size: 10.5px; }
        @keyframes drift { to { background-position: 20px 0; } }
        @keyframes turn { to { transform: rotate(1turn); } }
        @keyframes pulse { 50% { opacity: .45; } }
        /* At work: the button names what it is doing (the script sets data-busy), over a hatch that drifts. */
        button[aria-busy="true"], button.primary[aria-busy="true"], .power[aria-busy="true"] { color: var(--amber); border: 1px solid var(--amber); cursor: progress; box-shadow: none;
          background: repeating-linear-gradient(-45deg, rgba(var(--amber-rgb), .22) 0 2px, transparent 2px 7.07px) 0 0 / 20px 100%; }
        button[aria-busy="true"][data-busy] { font-size: 0; }
        button[aria-busy="true"][data-busy]::after { content: attr(data-busy); font-size: 11px; }
        #job[aria-busy="true"] #job-title::before, #add-info[aria-busy="true"]::before, #fs[aria-busy="true"] #fs-here::before, #pv-text[aria-busy="true"]::before, #storage-read[aria-busy="true"]::before {
          content: ""; display: inline-block; width: 10px; height: 10px; margin-right: 10px; vertical-align: -1px; border: 1px solid var(--amber); background: linear-gradient(135deg, var(--amber) 50%, transparent 50%); }
        @media (prefers-reduced-motion: no-preference) {
          button[aria-busy="true"], .chip:is([data-state="busy"], [data-state="reloading"], [data-state="loading"], [data-state="stopping"]) { animation: drift .9s linear infinite; }
          #job[aria-busy="true"] #job-title::before, #add-info[aria-busy="true"]::before, #fs[aria-busy="true"] #fs-here::before, #pv-text[aria-busy="true"]::before, #storage-read[aria-busy="true"]::before,
          .chip:is([data-state="loading"], [data-state="reloading"], [data-state="busy"], [data-state="stopping"]) i {
            background: none; border: 2px solid var(--amber); border-right-color: transparent; border-radius: 50%; animation: turn .8s linear infinite; }
          .chip:is([data-state="loading"], [data-state="reloading"], [data-state="busy"], [data-state="stopping"]) i { width: 11px; height: 11px; margin: -2px; border-width: 1.5px; }
          .chip[data-state="ready"] i { animation: pulse 2.4s ease-in-out infinite; }
        }
        /* What removes something turns red under the pointer. */
        @media (hover: hover) { :is([data-preset="delete"], [data-sact="remove"], [data-sact="prune"], [data-mremove], #pv-delete, #pv-delete-yes):hover:not(:disabled) { color: var(--bad); border-color: var(--bad); background: rgba(var(--bad-rgb), .1); box-shadow: 0 6px 18px -10px rgba(var(--bad-rgb), .7); } }
        button[data-failed] { color: var(--bad); border-color: var(--bad); background: transparent; }
        button[data-failed]:not([aria-busy="true"])::before, .job[data-state="failed"] #job-title::before { content: "×"; content: "×" / ""; margin-right: 8px; color: var(--bad); }
        input[aria-invalid="true"] { border-color: var(--bad); }
        select[data-ask], .button[data-ask], button[data-ask] { border-color: var(--amber); color: var(--amber); box-shadow: 0 0 0 1px var(--amber), 0 0 18px -4px rgba(var(--amber-rgb), .7); }

        /* Fields */
        .select { position: relative; display: inline-flex; min-width: 0; max-width: 100%; }
        select { appearance: none; -webkit-appearance: none; font: 13px var(--mono); color: var(--ink); background: var(--panel); border: 1px solid var(--line-2);
          border-radius: 0; padding: 8px 34px 8px 11px; min-width: 0; max-width: 100%; text-overflow: ellipsis; cursor: pointer; transition: border-color .15s ease-out, box-shadow .15s ease-out;
          background-image: linear-gradient(45deg, transparent 50%, var(--ink-2) 50%), linear-gradient(135deg, var(--ink-2) 50%, transparent 50%);
          background-position: calc(100% - 17px) 50%, calc(100% - 12px) 50%; background-size: 5px 5px; background-repeat: no-repeat; }
        .select select { width: 100%; background-image: none; padding: 9px 34px 9px 11px; }
        @media (hover: hover) { select:hover:not(:disabled) { border-color: var(--sig); } }
        .select svg { position: absolute; right: 12px; top: 50%; width: 12px; height: 12px; margin-top: -6px; pointer-events: none; stroke: var(--sig); fill: none; stroke-width: 1.5; }
        select:disabled { cursor: not-allowed; color: var(--ink-2); border-style: dashed; }
        .select:has(select:disabled) svg { stroke: var(--dim); }
        input[type="text"], input[type="search"], input[type="number"], input[type="password"], textarea { font: 14px var(--mono); color: var(--ink); background: var(--panel); border: 1px solid var(--line-2); border-radius: 0; padding: 9px 12px;
          min-width: 0; flex: 1; transition: border-color .15s ease-out, box-shadow .15s ease-out; }
        @media (hover: hover) { input[type="text"]:hover, input[type="search"]:hover { border-color: var(--ink-2); } }
        input[type="text"]:focus-visible, input[type="search"]:focus-visible, input[type="number"]:focus-visible, input[type="password"]:focus-visible, textarea:focus-visible, select:focus-visible { outline: none; border-color: var(--sig); box-shadow: 0 0 0 1px var(--sig), 0 0 16px -4px rgba(var(--sig-rgb), .6); }
        input::placeholder { color: var(--dim); }
        input[type="radio"], input[type="checkbox"] { appearance: none; -webkit-appearance: none; flex: none; width: 14px; height: 14px; border: 1px solid var(--ink-2); background: var(--panel); vertical-align: -2px; cursor: pointer; margin: 0; }
        input[type="radio"] { border-radius: 50%; }
        input[type="radio"]:checked, input[type="checkbox"]:checked { border-color: var(--sig); background: var(--sig); box-shadow: inset 0 0 0 3px var(--panel), var(--glow); }
        input[type="radio"]:disabled, input[type="checkbox"]:disabled { border-color: var(--dim); cursor: not-allowed; }

        /* Panel headings: a monospace name, a dotted leader, the panel's own figure at the right. */
        .panel-head, .flow-head { display: flex; align-items: baseline; gap: 12px; margin: 0 0 16px; min-width: 0; }
        .panel-head h2, .flow-head .label { display: flex; align-items: baseline; gap: 10px; flex: 1; min-width: 0; font: 600 11px var(--mono); letter-spacing: .16em; text-transform: uppercase; color: var(--ink); white-space: nowrap; }
        .panel-head h2::after, .flow-head .label::after { content: ""; flex: 1; min-width: 12px; border-bottom: 1px dotted var(--line-2); }
        .flow-head > span:last-child, .panel-head > :last-child:not(h2) { font: 12px var(--mono); color: var(--ink-2); white-space: nowrap; }
        /* Sections outside a panel: a small square, the name, a hairline. */
        .block > h2, .library-head h2, details.block > summary h2 { display: flex; align-items: center; gap: 10px; font: 600 11px var(--mono); letter-spacing: .16em; text-transform: uppercase; white-space: nowrap; }
        .block > h2 { margin: 0 0 14px; }
        .block > h2::before, .library-head h2::before { content: ""; flex: none; width: 6px; height: 6px; background: var(--ink-2); }
        .block:not(.hud) > h2::after { content: ""; flex: 1; height: 1px; background: var(--line); }
        .hud { padding: 18px 20px 20px; }
        .hud.block > h2 { margin-bottom: 16px; }

        /* Notices: what keeps Origami from working, and how to fix it. They stand first. */
        .notice-box { position: relative; isolation: isolate; padding: 16px 20px; }
        .notice-box::before, .notice-box::after { content: ""; position: absolute; z-index: -1; clip-path: polygon(var(--cut) 0, 100% 0, 100% calc(100% - var(--cut)), calc(100% - var(--cut)) 100%, 0 100%, 0 var(--cut)); }
        .notice-box::before { inset: 0; background: rgba(var(--amber-rgb), .75); }
        .notice-box::after { inset: 1px; background: linear-gradient(rgba(var(--amber-rgb), .06), rgba(var(--amber-rgb), .06)), var(--panel); }
        .notice[data-kind="failed"] .notice-box::before { background: var(--bad); }
        .notice[data-kind="failed"] .notice-box::after { background: linear-gradient(rgba(var(--bad-rgb), .07), rgba(var(--bad-rgb), .07)), var(--panel); }
        .notice[data-kind="failed"] h2 { color: var(--bad); }
        #banner .notice-box::before { background: var(--line-2); }
        #banner .notice-box::after { background: var(--panel); }
        #pending .actions { margin-top: 12px; }
        .notice h2, .job h2 { font: 600 15px var(--sans); color: var(--amber); }
        .job h2 { color: var(--ink); }
        .notice p { margin: 6px 0 0; color: var(--ink-2); max-width: 78ch; overflow-wrap: anywhere; }
        #banner p, #pending p { margin: 0; }
        .steps { margin: 12px 0 0; padding-left: 3ch; max-width: 78ch; }
        .steps li { padding: 2px 0; }
        .steps li::marker { color: var(--amber); font-family: var(--mono); }
        .notice-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
        .keyask { max-width: 820px; margin: 40px auto; padding: 0 16px; }
        .keyask .add-row { margin-top: 14px; max-width: 60ch; }
        /* Slowed by: shown only while something slows Origami down; one line per condition, what, then the fix. */
        .slowed[data-calm="1"] { display: none; }
        .slowed .notice-box { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 4px 20px; }
        .slowed h2 { font: 600 11px var(--mono); letter-spacing: .16em; text-transform: uppercase; padding-top: 3px; }
        .slowed ul { margin: 0; padding: 0; list-style: none; max-width: 120ch; }
        .slowed li { padding: 2px 0; color: var(--ink-2); overflow-wrap: anywhere; }
        .slowed li b { color: var(--ink); font-weight: 600; }

        /* A job: adding, converting, tuning, moving, with its progress */
        .job-in { padding: 16px 20px 18px; }
        .job[data-state="running"] .job-in::before { --edge: rgba(var(--amber-rgb), .7); --hi: var(--amber); }
        .job[data-state="done"] .job-in::before { --edge: rgba(var(--sig-rgb), .6); --hi: var(--sig); }
        .job[data-state="failed"] .job-in::before { --edge: var(--bad); --hi: var(--bad); }
        .job-row { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; align-items: center; gap: 8px 22px; }
        .job-stage { margin: 4px 0 0; font-size: 13px; color: var(--ink-2); overflow-wrap: anywhere; }
        .job-figure { margin: 0; font: 600 22px var(--mono); color: var(--amber); }
        .job-track { position: relative; height: 6px; margin-top: 14px; background: var(--track); }
        .job-track span { position: absolute; left: 0; top: 0; height: 100%; color: var(--amber); background: var(--hatch), rgba(var(--amber-rgb), .35); box-shadow: 0 0 12px -2px rgba(var(--amber-rgb), .8); transition: width .25s ease-out; }
        .job[data-state="done"] .job-track span { background: var(--sig); box-shadow: var(--glow); }
        .job[data-state="failed"] .job-track, .job[data-state="cancelled"] .job-track { display: none; }

        /* Small text: notes, hints, the reason a control is held back (beside it: a tooltip never shows on touch). */
        .note { margin: 10px 0 0; color: var(--ink-2); font-size: 13px; }
        .note[id$="-why"]:not(:empty)::before { content: ""; display: inline-block; width: 6px; height: 6px; margin-right: 8px; border: 1px solid var(--dim); transform: rotate(45deg); vertical-align: 1px; }
        .fhint { margin: 4px 0 10px; color: var(--ink-2); font-size: 13px; max-width: 72ch; }
        .empty { color: var(--ink-2); margin: 0; }
        .sub { display: block; color: var(--ink-2); font-size: 12.5px; }
        .tag { color: var(--ink-2); font-family: var(--mono); font-size: 11px; letter-spacing: .06em; }
        .tag.kept { color: var(--amber); }
        .actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
        .sum-hint { font-size: 11.5px; letter-spacing: .02em; color: var(--ink-2); white-space: normal; text-transform: none; }
        .sum-hint:empty { display: none; }
        /* Folded sections: a bar that opens; + closed, − open. */
        details.block { padding: 0; }
        details.block > summary { display: flex; align-items: center; gap: 14px; padding: 15px 20px; cursor: pointer; list-style: none; }
        details.block > summary h2 { flex: none; margin: 0; transition: color .15s ease-out; }
        details.block > summary h2::before { content: "+"; width: 1ch; color: var(--sig); font-weight: 400; font-size: 14px; }
        details.block[open] > summary h2::before { content: "−"; }
        details.block > summary .sum-hint { margin-left: auto; text-align: right; }
        @media (hover: hover) { details.block > summary:hover h2 { color: var(--sig); } }
        details.block > :not(summary) { margin-left: 20px; margin-right: 20px; }
        details.block[open] { padding-bottom: 20px; }
        summary::-webkit-details-marker { display: none; }
        /* The small disclosures open with the sections' mark. */
        .tuning-help > summary, .folder-settings > summary, #memory-more > summary, .file-path > summary, .more > summary, .update details > summary { list-style: none; cursor: pointer; width: fit-content; color: var(--ink-2); }
        .tuning-help > summary::before, .folder-settings > summary::before, #memory-more > summary::before, .file-path > summary::before, .more > summary::before, .update details > summary::before { content: "+"; display: inline-block; width: 2ch; color: var(--sig); }
        :is(.tuning-help, .folder-settings, #memory-more, .file-path, .more, .update details)[open] > summary::before { content: "−"; }
        @media (hover: hover) { :is(.tuning-help, .folder-settings, #memory-more, .file-path, .more, .update details) > summary:hover { color: var(--sig); } }

        /* Now: the speed. Pixel digits and figures as leader rows at the left, the last replies as bars at the right. */
        .speed-row { display: grid; grid-template-columns: minmax(250px, 5fr) minmax(0, 8fr); gap: 32px; align-items: stretch; }
        .speed-main { display: flex; flex-direction: column; justify-content: space-between; gap: 18px; min-width: 0; }
        .big { margin: 0; display: flex; align-items: flex-end; gap: 14px; white-space: nowrap; line-height: 1; }
        .px { display: block; height: 84px; width: auto; fill: var(--ink); filter: drop-shadow(0 0 8px rgba(var(--ink-rgb), .55)) drop-shadow(0 0 22px rgba(var(--sig-rgb), .25)); }
        #page[data-state="busy"] .px { fill: var(--amber); filter: drop-shadow(0 0 8px rgba(var(--amber-rgb), .55)); }
        .big #speed { font: 600 40px var(--mono); letter-spacing: -0.03em; }
        .big.px-on #speed { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
        .big:not(.px-on) .px { display: none; }
        .big small { font: 500 12px var(--mono); letter-spacing: .14em; text-transform: uppercase; color: var(--ink-2); padding-bottom: 4px; }
        .big.none #speed { font: 500 18px/1.35 var(--sans); letter-spacing: 0; color: var(--ink-2); white-space: normal; }
        .big.none small { display: none; }
        .trace { display: block; width: 100%; height: 168px; min-width: 0; }
        .basis { margin: 0; color: var(--ink-2); font-size: 12.5px; display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 6px 12px; white-space: normal; text-align: right; }
        .gauge .panel-head { align-items: center; }
        .gauge .panel-head h2 { flex: 0 1 auto; }
        .gauge .panel-head h2::after { display: none; }
        .gauge .panel-head .basis { flex: 1; }
        .figures { display: grid; gap: 8px; margin: 0; }
        .figures:empty { display: none; }
        .figures div { display: flex; align-items: baseline; gap: 10px; min-width: 0; }
        .figures dt { display: flex; align-items: baseline; gap: 10px; flex: 1; min-width: 0; font: 11px var(--mono); letter-spacing: .12em; text-transform: uppercase; color: var(--ink-2); white-space: nowrap; }
        .figures dt::after { content: ""; flex: 1; min-width: 12px; border-bottom: 1px dotted var(--line-2); }
        .figures dd { margin: 0; font: 600 18px var(--mono); white-space: nowrap; }
        .figures dd small { font-size: 11px; font-weight: 400; color: var(--ink-2); margin-left: 4px; }
        /* First run: what Origami found, each one press away; the setup steps, as `origami setup` asks them. */
        .first p { margin: 0 0 12px; color: var(--ink-2); }
        .path { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 0 0 22px; padding: 0; list-style: none; counter-reset: step; }
        .path li { counter-increment: step; display: grid; gap: 4px; padding: 12px 14px; border: 1px dashed var(--line-2); color: var(--dim); }
        .path li::before { content: counter(step); font: 600 22px var(--mono); }
        .path b { font: 600 12px var(--mono); letter-spacing: .12em; text-transform: uppercase; }
        .path span { font-size: 12.5px; }
        .path [data-on] { border: 1px solid var(--sig); color: var(--ink); box-shadow: inset 0 0 0 1px rgba(var(--sig-rgb), .2), 0 0 24px -10px rgba(var(--sig-rgb), .8); }
        .path [data-on]::before, .path [data-on] span { color: var(--sig); }
        .path [data-done] { border-style: solid; color: var(--ink-2); }
        .first .actions { margin-top: 12px; flex-wrap: wrap; }
        /* overflow-wrap is inherited: long folder paths in legends, labels and notes wrap at 390 px instead of scrolling sideways. */
        .wizard fieldset { border: 0; padding: 0; margin: 18px 0 0; min-width: 0; overflow-wrap: anywhere; }
        .wizard legend { padding: 0; font: 600 13px var(--mono); letter-spacing: .06em; color: var(--sig); }
        .wizard label { display: flex; gap: 10px; align-items: baseline; margin: 10px 0 0; cursor: pointer; }
        .wizard label .note, .wizard legend .note { display: block; margin: 2px 0 0; font-weight: 400; font-family: var(--sans); letter-spacing: 0; }
        .wizard input[type="text"] { margin: 8px 0 0 24px; width: calc(100% - 24px); }
        /* While a model loads or reloads, Now shows that alone: the numbers were the last model's. */
        .loadline { display: none; margin: 0; color: var(--amber); font-family: var(--mono); font-size: 13px; letter-spacing: .04em; }
        #page:is([data-state="loading"], [data-state="reloading"]) .loadline { display: block; }
        #page:is([data-state="loading"], [data-state="reloading"]) #view-run > :not(.loadline, .first, .wizard), #page:is([data-state="loading"], [data-state="reloading"]) .badges { display: none; }

        /* Now: three instruments. Where the last request's time went, where the experts were read from, this Mac's memory. */
        .flows { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; }
        .flow { min-width: 0; }
        .flow:empty { display: none; }
        /* A bar of parts. Each part differs by pattern as well as colour: lit ink, amber hatch, plain, dots, red, an outline. */
        .abar { display: flex; gap: 2px; height: 18px; margin: 0 0 12px; overflow: hidden; }
        .abar span { flex: 0 1 0; min-width: 2px; transition: flex-grow .4s var(--ease); }
        .abar [data-k="a"] { background: var(--sig); box-shadow: 0 0 12px -2px rgba(var(--sig-rgb), .7); }
        .abar [data-k="b"] { color: var(--amber); background: var(--hatch), rgba(var(--amber-rgb), .22); }
        .abar [data-k="c"] { background: var(--ink-2); opacity: .55; }
        .abar [data-k="d"] { background: radial-gradient(var(--dim) 1px, transparent 1.4px) 0 0 / 4px 4px; }
        .abar [data-k="e"] { background: var(--bad); }
        .abar [data-k="f"] { box-shadow: inset 0 0 0 1px var(--line-2); }
        /* Expert reads: a field of dots, as many lit as were read from each place. */
        .abar.dots { height: 54px; gap: 0; -webkit-mask: radial-gradient(circle, #000 2px, transparent 2.6px) 0 0 / 9px 9px; mask: radial-gradient(circle, #000 2px, transparent 2.6px) 0 0 / 9px 9px; }
        .abar.dots [data-k] { box-shadow: none; opacity: 1; }
        .abar.dots [data-k="a"] { background: var(--sig); }
        .abar.dots [data-k="b"] { background: var(--ink); }
        .abar.dots [data-k="c"] { background: var(--dim); }
        .akeys { display: grid; gap: 6px; font-size: 12.5px; color: var(--ink-2); }
        .akeys span { display: flex; align-items: baseline; gap: 8px; }
        .akeys span::after { content: ""; order: 1; flex: 1; min-width: 10px; border-bottom: 1px dotted var(--line-2); }
        .akeys b { order: 2; color: var(--ink); font: 500 12.5px var(--mono); }
        .akeys i { flex: none; display: inline-block; width: 8px; height: 8px; font-size: 0; }
        .akeys [data-k="a"] { background: var(--sig); } .akeys [data-k="b"] { color: var(--amber); background: var(--hatch), rgba(var(--amber-rgb), .22); }
        .akeys [data-k="c"] { background: var(--ink-2); opacity: .55; } .akeys [data-k="d"] { background: radial-gradient(var(--dim) 1px, transparent 1.4px) 0 0 / 4px 4px; } .akeys [data-k="e"] { background: var(--bad); } .akeys [data-k="f"] { box-shadow: inset 0 0 0 1px var(--ink-2); }
        .dots + .akeys [data-k], .akeys.round [data-k] { border-radius: 50%; }
        .dots + .akeys [data-k="b"] { background: var(--ink); } .dots + .akeys [data-k="c"] { background: var(--dim); opacity: 1; }
        /* The memory bar carries two marks: how far Origami may grow now, and its limit. */
        .mbar { position: relative; }
        .mbar i { position: absolute; top: -5px; height: 28px; width: 0; border-left: 1px solid var(--ink); pointer-events: none; }
        .mbar i[data-t="budget"] { border-left-style: dashed; border-color: var(--ink-2); }
        /* The breakdown and the verdict, under a bar: the figures fold away, a slow verdict stands out. */
        .why { margin-top: 12px; font-size: 13px; color: var(--ink-2); }
        .why p { margin: 3px 0; overflow-wrap: anywhere; }
        .why b { color: var(--ink); font-weight: 600; }
        .why .verdict { color: var(--dim); }
        .why .verdict[data-slow] { color: var(--amber); }
        .more { margin-top: 8px; font-size: 13px; }
        .more > summary { text-transform: none; letter-spacing: .02em; font-size: 12px; }

        /* Health: a tile per thing that can need you. Its mark says ready (a square), look here (an amber diamond),
           failed (a ringed red square) or not there (hollow); what stands behind a calm tile opens with its ?. */
        #health { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
        .hrow { display: grid; grid-template-columns: 12px minmax(0, 1fr); align-content: start; gap: 8px 12px; padding: 16px 48px 16px 18px; font-size: 13.5px; }
        .hrow .hmore > summary { position: absolute; top: 13px; right: 14px; margin: 0; }
        /* Health's memory line, inside the Memory instrument: no frame of its own. */
        .mem-health { margin-top: 14px; padding-top: 12px; border-top: 1px dotted var(--line-2); }
        .mem-health .hrow { padding: 0 30px 0 0; gap: 8px 10px; }
        .mem-health .hrow::before, .mem-health .hrow::after, .mem-health .hrow > .label { display: none; }
        .mem-health .hrow .hmore > summary { top: -2px; right: 0; }
        .hrow::before { --hi: var(--line-2); }
        .hrow:has(.mark[data-m="warn"])::before, .hrow:has(.mark[data-m="live"])::before { --edge: rgba(var(--amber-rgb), .55); --hi: var(--amber); }
        .hrow:has(.mark[data-m="fail"])::before { --edge: var(--bad); --hi: var(--bad); }
        .hrow .mark { margin: 4px 0 0; align-self: start; }
        .hrow .label { color: var(--ink-2); align-self: center; }
        .hrow > div { grid-column: 2; min-width: 0; color: var(--ink-2); }
        .hrow > div b { color: var(--ink); font-weight: 600; }
        .hrow .sub { margin-top: 6px; max-width: 86ch; }
        .hmore { display: inline; }
        .hmore > summary { display: inline-grid; place-items: center; width: 20px; height: 20px; vertical-align: 1px; list-style: none; cursor: pointer; margin-left: 8px; padding: 0; color: var(--sig); border: 1px solid var(--line-2); font-size: 11px; letter-spacing: 0; }
        .hmore > summary::before { content: "?"; }
        .hmore[open] > summary { border-color: var(--sig); background: var(--sig); color: var(--sig-ink); }
        @media (hover: hover) { .hmore > summary:hover { border-color: var(--sig); } }
        /* Work under way shows its caption without being asked. */
        .hbar ~ .hmore[open] > summary { display: none; }
        .hrow .hact { grid-column: 2; display: flex; flex-wrap: wrap; gap: 8px; }
        .hrow .hact:empty { display: none; }
        .mark { display: inline-block; flex: none; width: 8px; height: 8px; margin-right: 9px; vertical-align: 1px; background: var(--dim); }
        .mark[data-m="ink"], .mark[data-m="ok"] { background: var(--sig); box-shadow: var(--glow); }
        .mark[data-m="live"], .mark[data-m="warn"] { background: var(--amber); box-shadow: 0 0 10px rgba(var(--amber-rgb), .6); }
        .mark[data-m="warn"] { transform: rotate(45deg); }
        .mark[data-m="fail"] { background: var(--bad); outline: 1px solid var(--bad); outline-offset: 2px; }
        .mark[data-m="none"] { background: transparent; border: 1px solid var(--dim); }
        .hbar { display: block; position: relative; height: 5px; max-width: 46ch; margin: 8px 0 3px; background: var(--track); }
        .hbar span { position: absolute; left: 0; top: 0; height: 100%; background: var(--sig); }
        .hbar[data-m="warn"] span { color: var(--amber); background: var(--hatch), rgba(var(--amber-rgb), .35); }
        .hbar i { position: absolute; top: -3px; width: 1px; height: 11px; background: var(--ink-2); }
        .update p { margin: 0 0 4px; }
        #health-why:not(:empty) { margin: 0 0 12px; }
        #health-reload { margin: 0 0 12px; }

        /* Tables: requests, saved prompts, sources, comparisons */
        table { width: 100%; border-collapse: collapse; font-size: 13px; }
        th { text-align: left; color: var(--dim); font-size: 10.5px; padding: 0 14px 9px 0; border-bottom: 1px solid var(--line-2); white-space: nowrap; }
        td { padding: 10px 14px 10px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
        tr:last-child td { border-bottom: 0; }
        td.r, th.r { text-align: right; white-space: nowrap; font-family: var(--mono); }
        th.r { font-size: 10.5px; }
        td:last-child, th:last-child { padding-right: 0; }
        @media (hover: hover) { #recent tbody tr:hover td, #prompts tbody tr:hover td { background: rgba(var(--ink-rgb), .03); } }
        #recent .ending { display: none; }
        #recent td.t-split { width: 30%; max-width: 0; vertical-align: middle; }
        #recent .abar { margin: 0; height: 8px; }
        #recent .abar [data-k="a"] { box-shadow: none; }
        /* No requests yet: what an app needs, each one press to copy. */
        .hookup { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: 8px 14px; max-width: 720px; margin: 12px 0 0; }
        .hookup .label { color: var(--ink-2); }
        .events { max-height: 320px; overflow: auto; font-size: 12.5px; }
        .events div { display: grid; grid-template-columns: 64px 1fr; gap: 14px; padding: 6px 0; border-bottom: 1px solid var(--line); }
        .events time { color: var(--dim); font-family: var(--mono); }

        /* Setup: the dials at the left, this Mac's memory answering each move at the right */
        .tune { display: flex; flex-direction: column; gap: 20px; }
        .readout { order: -1; }
        .dials { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; align-items: start; }
        .dials > .dial { position: relative; isolation: isolate; padding: 18px 20px 20px; }
        .dial .row { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px 16px; min-height: 28px; }
        .dial-name { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
        .dial-name .label { font-size: 12px; font-weight: 600; letter-spacing: .16em; }
        .dial output { font: 600 18px var(--mono); letter-spacing: -0.01em; text-align: right; color: var(--sig); text-shadow: var(--glow); }
        /* A dial's words open with its ?; they also show when it is switched off or set to something that changes replies. */
        .q { display: inline-grid; place-items: center; width: 20px; height: 20px; padding: 0; font-size: 11px; letter-spacing: 0; color: var(--ink-2); }
        .q::before { content: "?"; }
        .q[aria-expanded="true"] { background: var(--sig); color: var(--sig-ink); border-color: var(--sig); }
        .dial .hint { display: none; margin: 10px 0 0; color: var(--ink-2); font-size: 13px; max-width: 70ch; }
        .dial:is([data-off], [data-differs], [data-help]) .hint, #d-memory:has(details[open]) .hint { display: block; }
        .dial[data-differs] output { color: var(--amber); text-shadow: 0 0 12px rgba(var(--amber-rgb), .5); }
        .dial[data-off] output, .dial[data-off] .ticks, .dials:disabled output, .dials:disabled .ticks, .dials:disabled .ticks .on, .sm-dials:disabled output { color: var(--dim); text-shadow: none; }
        .dial-effect { margin: 8px 0 0; font-size: 13px; color: var(--amber); }
        .dial-effect:empty { display: none; }
        .auto { padding: 4px 9px; font-size: 10.5px; }
        .auto[aria-pressed="true"] { background: var(--sig); color: var(--sig-ink); border-color: var(--sig); border-style: solid; font-weight: 700; }
        .auto[aria-pressed="true"]:disabled { background: var(--dim); color: var(--bg); border-color: var(--dim); }
        input[type="range"] { -webkit-appearance: none; appearance: none; display: block; width: 100%; height: 26px; margin: 12px 0 0; background: transparent; cursor: pointer; }
        input[type="range"]:disabled { cursor: not-allowed; }
        input[type="range"]::-webkit-slider-runnable-track { height: 4px; background: linear-gradient(to right, var(--sig) 0 var(--fill, 0%), var(--track) var(--fill, 0%) 100%); }
        input[type="range"]:disabled::-webkit-slider-runnable-track { background: linear-gradient(to right, var(--dim) 0 var(--fill, 0%), var(--track) var(--fill, 0%) 100%); }
        input[type="range"]::-moz-range-track { height: 4px; background: var(--track); }
        input[type="range"]::-moz-range-progress { height: 4px; background: var(--sig); }
        input[type="range"]:disabled::-moz-range-progress { background: var(--dim); }
        /* The thumb lights under the pointer without changing its size. */
        input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 12px; height: 22px; margin-top: -9px; background: var(--sig); border: 0; border-radius: 0; box-shadow: var(--glow); transition: background-color .15s ease-out, box-shadow .15s ease-out; }
        input[type="range"]::-moz-range-thumb { width: 12px; height: 22px; background: var(--sig); border: 0; border-radius: 0; box-shadow: var(--glow); }
        @media (hover: hover) { input[type="range"]:hover:not(:disabled)::-webkit-slider-thumb { background: #d4ffec; box-shadow: 0 0 16px rgba(var(--sig-rgb), .9); } }
        input[type="range"]:active:not(:disabled)::-webkit-slider-thumb { background: #fff; }
        input[type="range"]:focus-visible { outline: none; }
        input[type="range"]:focus-visible::-webkit-slider-thumb { outline: 2px solid var(--sig); outline-offset: 3px; }
        input[type="range"]:focus-visible::-moz-range-thumb { outline: 2px solid var(--sig); outline-offset: 3px; }
        input[type="range"]:disabled::-webkit-slider-thumb { background: var(--dim); box-shadow: none; }
        input[type="range"]:disabled::-moz-range-thumb { background: var(--dim); box-shadow: none; }
        .ticks { position: relative; height: 18px; margin-top: 8px; font-size: 11px; color: var(--ink-2); }
        .ticks span { position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap; transition: color .15s ease-out; }
        .ticks span:first-child { transform: none; }
        .ticks span:last-child { transform: translateX(-100%); }
        .ticks span:only-child { left: auto !important; right: 0; transform: none; }
        .ticks .on { color: var(--sig); }
        .ticks .far { text-decoration: underline dotted; text-underline-offset: 3px; }
        .wired-memory { margin-top: 12px; font-size: 13px; }
        .wired-memory dl { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 4px 16px; margin: 10px 0 0; }
        .wired-memory dt { color: var(--ink-2); }
        .wired-memory dd { margin: 0; text-align: right; font-family: var(--mono); }
        .wired-memory .note { max-width: 66ch; }
        #wired-state { color: var(--amber); }
        .readout { display: flex; flex-direction: column; gap: 16px; }
        .dial[data-differs]::before { --edge: rgba(var(--amber-rgb), .55); --hi: var(--amber); }
        .effects { position: relative; isolation: isolate; padding: 16px 18px; }
        .effects::before, .effects::after { content: ""; position: absolute; z-index: -1; clip-path: polygon(var(--cut) 0, 100% 0, 100% calc(100% - var(--cut)), calc(100% - var(--cut)) 100%, 0 100%, 0 var(--cut)); }
        .effects::before { inset: 0; background: rgba(var(--amber-rgb), .75); }
        .effects::after { inset: 1px; background: linear-gradient(rgba(var(--amber-rgb), .05), rgba(var(--amber-rgb), .05)), var(--panel); }
        .overall { margin: 0 0 8px; font: 600 15px var(--mono); color: var(--amber); }
        .effect { display: grid; grid-template-columns: minmax(0, 1fr) auto 15ch; align-items: center; gap: 12px; padding: 4px 0; font-size: 12.5px; }
        .effect .what { color: var(--ink-2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .effect .word { text-align: right; white-space: nowrap; font-family: var(--mono); }
        /* A model switch is never cut short: both names show in full. */
        .effect .what.whole { color: var(--ink); white-space: normal; overflow-wrap: anywhere; }
        .scale { font-family: var(--mono); letter-spacing: .32em; color: var(--dim); white-space: nowrap; }
        .scale b { color: var(--amber); font-weight: 600; }
        .mem .label { display: flex; align-items: baseline; gap: 10px; color: var(--ink); font-weight: 600; letter-spacing: .16em; margin-bottom: 14px; }
        .mem .label::after { content: ""; flex: 1; border-bottom: 1px dotted var(--line-2); }
        .mem { display: grid; grid-template-columns: minmax(0, 3fr) minmax(220px, 2fr); gap: 0 28px; align-items: center; }
        .mem > .label, .mem > .fits, .mem > .basis { grid-column: 1 / -1; }
        .mem > .fits, .mem > .basis { margin-top: 14px; max-width: 75ch; }
        .mem canvas { display: block; width: 100%; height: 42px; filter: drop-shadow(0 0 5px rgba(var(--sig-rgb), .35)); }
        .keys { display: grid; grid-template-columns: 1fr; gap: 6px; font-size: 12.5px; color: var(--ink-2); }
        .keys span { white-space: nowrap; }
        .keys i { font-style: normal; font-family: var(--mono); margin-right: 8px; }
        .keys b { color: var(--ink); font: 500 12.5px var(--mono); }
        .k-fixed { color: var(--ink); } .k-experts { color: var(--sig); } .k-context { color: var(--amber); } .k-others { color: var(--dim); } .k-freed { color: var(--ink-2); }
        .readout .basis { justify-content: flex-start; text-align: left; }
        .fits { margin: 0; font-size: 13px; color: var(--ink-2); }
        .fits[data-state="ok"]::before { content: ""; display: inline-block; width: 7px; height: 7px; margin-right: 8px; background: var(--sig); box-shadow: var(--glow); }
        .fits[data-state="warn"] { color: var(--amber); }
        .fits:empty { display: none; }
        .restore-row:has(#restore[hidden]) .note:empty { display: none; }
        .restore-row #restore[hidden] + .note:empty + .note:empty { display: none; }
        .preset-new { margin-top: 14px; max-width: 60ch; }
        #presets .hact { flex-wrap: wrap; }
        /* Choosing among places (drives, sampling, access) */
        .drives { margin-top: 10px; font-size: 13px; }
        .drives label { display: grid; grid-template-columns: auto minmax(0, 1fr) auto 15ch; align-items: baseline; gap: 12px; padding: 9px 0; border-top: 1px solid var(--line); cursor: pointer; }
        .drives label:first-child { border-top: 0; }
        .drives label:has(input:checked) > span:nth-of-type(1) { color: var(--sig); }
        .drives label > span:nth-of-type(1) { min-width: 0; overflow-wrap: anywhere; }
        .drives .no { color: var(--dim); }
        .drives .no, fieldset:disabled label { cursor: not-allowed; }
        .drives label > span:last-child { text-align: right; }
        .prepare { margin: 18px 0 0; padding: 16px; border: 1px solid rgba(var(--amber-rgb), .7); }
        .prepare h3 { font: 600 14px var(--sans); }
        .prepare p { margin: 8px 0 0; color: var(--ink-2); }
        .prepare button { margin-top: 12px; width: 100%; }
        .prepare .other { width: auto; }
        /* Sampling: the model's recommendation per mode, or custom dials for every mode */
        .sm-modes { overflow-x: auto; margin-top: 12px; }
        .sm-modes th, .sm-modes td { padding-top: 6px; padding-bottom: 6px; font-size: 12.5px; }
        .sm-dials { margin-top: 12px; max-width: 72ch; }
        .tech { margin-left: 8px; color: var(--dim); font: 11px var(--mono); letter-spacing: 0; text-transform: none; }
        .sm-dials .dial .hint { display: block; }
        #sm-source, .sm-mark { display: none; }
        #sm-choice label span:empty { display: none; }
        .acc-check { display: flex; align-items: baseline; gap: 12px; margin-top: 14px; font-size: 13px; cursor: pointer; }
        .acc-check + .fhint { margin-left: 26px; }
        /* Tuning */
        .tune-options { display: flex; gap: 18px; flex-wrap: wrap; }
        .tune-options label { display: grid; gap: 6px; font-size: 12.5px; color: var(--ink-2); }
        .tuning-help { margin-top: 10px; font-size: 13px; }
        .tuning-help summary { text-transform: none; letter-spacing: .02em; font-size: 12px; }
        #st-result { margin-top: 16px; } #st-result:empty { display: none; }
        #st-result > p:first-child { margin: 0; font: 600 20px var(--mono); }
        #st-result > button { margin-top: 10px; }

        /* Models: each one a row, the running one lit, a low-bit variant saying its replies differ */
        .library-head { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }
        .library-head h2 { flex: 1; margin: 0; }
        .library-head h2::after { content: ""; flex: 1; height: 1px; background: var(--line); }
        .mrow { display: grid; grid-template-columns: 12px minmax(0, 1fr) auto; align-items: center; gap: 4px 14px; padding: 13px 0; border-top: 1px solid var(--line); }
        .mrow:first-child { border-top: 0; padding-top: 2px; }
        .mrow .mark { margin: 0; }
        .mrow strong { font: 600 14px var(--mono); overflow-wrap: anywhere; }
        .mrow:has(.mark[data-m="ok"]) strong { color: var(--sig); text-shadow: var(--glow); }
        .mrow .badge { margin-left: 8px; vertical-align: 1px; }
        .mrow .hact { display: flex; gap: 8px; }
        .mhead { margin: 18px 0 0; font: 500 11px var(--mono); letter-spacing: .12em; text-transform: uppercase; color: var(--ink-2); }
        .add { margin-top: 18px; padding: 16px; border: 1px solid var(--line-2); background: var(--panel-2); }
        .add-row { display: flex; gap: 10px; }
        .add-row + .add-row { margin-top: 10px; align-items: center; }
        .add-info { margin: 10px 0 0; color: var(--ink-2); }
        .add-info:empty { display: none; }
        .add .go { margin-top: 12px; }
        /* Experts: where the running model's experts are read from, each drive's role and state, and how reads split */
        #experts { scroll-margin-top: 24px; }
        #experts > h2 { flex-wrap: wrap; white-space: normal; }
        .x-model { font: 400 12px var(--sans); letter-spacing: 0; text-transform: none; color: var(--ink-2); overflow-wrap: anywhere; }
        .x-lede { display: none; }
        #x-sources td { vertical-align: baseline; }
        #x-sources .x-role { white-space: nowrap; }
        #x-sources .x-state .sub { max-width: 60ch; }
        .x-acts [aria-expanded="true"] { background: var(--sig); color: var(--sig-ink); border-color: var(--sig); }
        .job-track.x-track { display: block; max-width: 46ch; margin: 8px 0 6px; }
        .rsplit { display: flex; gap: 2px; height: 6px; margin-top: 16px; background: var(--track); }
        .rsplit span { flex: none; height: 100%; width: 0; transition: width .25s ease-out; }
        #rs-mem { background: var(--sig); box-shadow: var(--glow); } #rs-hot { background: var(--ink); } #rs-drive { background: var(--dim); }
        .x-said { margin: 8px 0 0; font-size: 13px; color: var(--ink-2); }
        .x-said:empty, .x-acts:empty { display: none; }
        .x-acts { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
        .x-pair { display: inline-flex; align-items: center; gap: 10px; }
        .x-why { font-size: 12.5px; color: var(--ink-2); }
        .x-unused button { margin-left: 6px; padding: 3px 9px; vertical-align: baseline; }
        .x-size { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; margin-top: 12px; }
        .x-size .label { color: var(--ink-2); }
        /* The hot copy's size over the experts' popularity: bars inside the size lit, outside faint; the chosen edge amber, the
           copy now dashed; no room hatched. The plot is inset by half the slider's thumb so the thumb sits on the edge it sets. */
        .x-unit { display: inline-flex; }
        .x-unit button { white-space: nowrap; }
        .x-unit button + button { margin-left: -1px; }
        .x-unit [aria-pressed="true"] { background: var(--sig); color: var(--sig-ink); border-color: var(--sig); }
        .x-copy { flex: 1 1 100%; max-width: 760px; }
        .x-copy .sub { display: block; margin-top: 4px; }
        .x-graph { margin: 4px 6px 0; }
        .x-axis { display: block; font: 11px var(--mono); color: var(--ink-2); }
        .x-ranks { display: flex; justify-content: space-between; gap: 12px; margin-top: 4px; }
        .x-ranks span:nth-child(2) { text-align: center; }
        .x-plot { position: relative; height: 140px; margin-top: 4px; border-bottom: 1px solid var(--ink-2); border-left: 1px solid var(--line-2);
          background: linear-gradient(var(--line) 1px, transparent 1px) 0 0 / 100% 28px, linear-gradient(90deg, var(--line) 1px, transparent 1px) 0 0 / 8% 100%; }
        .x-plot svg { display: block; width: 100%; height: 100%; }
        .x-plot rect { fill: var(--dim); opacity: .4; transition: opacity .12s ease-out; }
        .x-plot rect.in { fill: var(--sig); opacity: 1; }
        .x-noroom { position: absolute; top: 0; bottom: 0; right: 0; border-left: 1px solid var(--ink-2); background: repeating-linear-gradient(135deg, var(--line-2) 0 1px, transparent 1px 6px); }
        .x-noroom span { position: absolute; top: 20px; right: 4px; max-width: calc(100% - 8px); padding: 0 4px; font-size: 11px; line-height: 1.3; text-align: right; color: var(--ink-2); background: var(--panel); }
        .x-now, .x-edge { position: absolute; top: 0; bottom: -1px; width: 0; }
        .x-now { border-left: 1px dashed var(--ink-2); }
        .x-now::after { content: "now"; position: absolute; top: 2px; left: 4px; font: 10px var(--mono); color: var(--ink-2); background: var(--panel); padding: 0 2px; }
        .x-edge { border-left: 2px solid var(--amber); margin-left: -1px; box-shadow: 0 0 10px rgba(var(--amber-rgb), .7); }
        /* More drives: ranks a faster drive holds are hatched and named; each drive its own size. */
        .x-plot rect.on { fill: var(--ink-2); opacity: .55; }
        .x-on { position: absolute; top: 0; bottom: 0; background: repeating-linear-gradient(45deg, var(--line-2) 0 1px, transparent 1px 5px); border-right: 1px solid var(--ink-2); }
        .x-on span { position: absolute; top: 2px; left: 4px; max-width: calc(100% - 8px); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font: 10px var(--mono); color: var(--ink-2); background: var(--panel); padding: 0 2px; }
        .x-places { margin-top: 18px; }
        .x-places h3 { font: 600 13px var(--sans); }
        .x-place .x-copy { padding: 0 0 10px 26px; }
        .x-place > .sub { display: block; padding: 0 0 8px 26px; color: var(--ink-2); }
        .x-place input[type=range] { width: 100%; }
        .x-place label { grid-template-columns: auto minmax(0, 1fr) auto; }
        #x-places-save { margin-top: 10px; margin-right: 8px; }
        #x-cap { margin-top: 2px; }
        #x-cap:not(:disabled)::-webkit-slider-thumb { background: var(--amber); box-shadow: 0 0 12px rgba(var(--amber-rgb), .6); }
        #x-cap:not(:disabled)::-moz-range-thumb { background: var(--amber); }
        /* Every model's copies on a shared drive, and the disk budget beside storage. */
        .x-shared:empty { display: none; }
        .x-shared { margin: 14px 0; font-size: 13px; }
        .x-shared table { width: 100%; }
        .x-shared .x-keep { white-space: nowrap; }
        #disk-budget p { margin: 4px 0; }
        /* Storage: each drive a bar of what Origami's items take by role, the drive's other files and its free space; then
           the items, one folded group per model. */
        #store-folders .library-head { flex-wrap: wrap; }
        #storage-total { font: 12px var(--mono); }
        .drive-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 18px; }
        .sdrive { border: 1px solid var(--line); background: var(--panel-2); padding: 14px 16px; }
        .sdrive-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 2px 12px; font: 12px var(--mono); color: var(--ink-2); }
        .sdrive h3 { font: 600 13px var(--mono); color: var(--ink); }
        .sbar { display: flex; gap: 2px; height: 12px; margin: 12px 0; background: var(--track); overflow: hidden; }
        .sbar span { flex: none; height: 100%; }
        .skeys { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink-2); }
        .skeys i { display: inline-block; width: 8px; height: 8px; margin-right: 6px; }
        [data-role="model"] { background: var(--sig); } [data-role="pack"] { background: var(--ink-2); } [data-role="hot copy"] { background: var(--amber); }
        [data-role="prompts"] { color: var(--amber); background: var(--hatch), rgba(var(--amber-rgb), .25); } [data-role="origami"] { background: var(--ink); } [data-role="other"] { background: var(--line-2); }
        .model-files { border-top: 1px solid var(--line); }
        .model-files h3 { font: 600 13px var(--mono); overflow-wrap: anywhere; }
        .model-files > summary { display: flex; gap: 12px; align-items: baseline; padding: 13px 0; letter-spacing: 0; text-transform: none; cursor: pointer; list-style: none; }
        .model-files > summary::before { content: "+"; color: var(--sig); width: 1ch; }
        .model-files[open] > summary::before { content: "−"; }
        @media (hover: hover) { .model-files > summary:hover h3 { color: var(--sig); } }
        .model-files > summary span { margin-left: auto; font-size: 12px; color: var(--ink-2); white-space: nowrap; }
        .sitems { list-style: none; margin: 0 0 8px; padding: 0 0 0 2ch; }
        .frow { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 0; font-size: 13.5px; }
        .frow > div { min-width: 0; overflow-wrap: anywhere; }
        .sitems .frow { flex-wrap: wrap; border-top: 1px solid var(--line); }
        .file-title { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
        .file-location { font: 12px var(--mono); color: var(--ink-2); }
        .file-path { margin-top: 2px; font-size: 12px; color: var(--ink-2); overflow-wrap: anywhere; }
        .file-path summary { font-size: 10px; display: inline; letter-spacing: .08em; }
        .file-path p { margin: 4px 0 0; font-family: var(--mono); }
        .sact { display: flex; flex-wrap: wrap; gap: 8px; }
        .sact button { font-size: 10px; padding: 6px 9px; letter-spacing: .08em; }
        .folder-settings { margin-top: 18px; }
        .folder-settings .fhint { display: none; }
        .fgroup { padding: 14px 0 0; }
        .fgroup h3 { font: 600 13px var(--sans); }
        .fgroup > button { margin-top: 4px; }
        .fentries { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin-top: 10px; font-size: 13.5px; }
        #storage-recovery p { margin: 0 0 12px; color: var(--amber); }

        /* Connect an app, and Access: who reaches Origami, the address other devices open, with its QR code */
        .pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px; align-items: start; }
        .conn h3, #acc-open-box h3 { margin: 22px 0 0; font: 600 11px var(--mono); letter-spacing: .14em; text-transform: uppercase; }
        .conn-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; margin: 10px 0; }
        .conn-row .label { min-width: 8ch; color: var(--ink-2); }
        .conn-row code { font-size: 13px; padding: 6px 10px; flex: 1 1 auto; min-width: 0; }
        .conn .pv-text { min-height: 0; max-height: 40vh; margin-bottom: 8px; }
        .acc label { grid-template-columns: auto minmax(0, 1fr); }
        .acc label > span:last-child { grid-column: 2; text-align: left; color: var(--ink-2); }
        .acc-open { display: grid; grid-template-columns: minmax(0, 1fr); gap: 10px; align-items: start; margin-top: 8px; }
        .acc-qr { width: 160px; height: 160px; margin: 6px; padding: 8px; background: #fff; image-rendering: pixelated; outline: 1px solid var(--sig); outline-offset: 5px; box-shadow: 0 0 0 5px var(--panel), 0 0 26px -2px rgba(var(--sig-rgb), .6); }
        .acc-open .conn-row { margin: 0; }
        .acc-open code { white-space: pre-line; overflow-wrap: break-word; }

        /* Dialogs: the folder browser, a confirmation, a saved prompt, a question before something that cannot be undone */
        .fs { width: min(780px, calc(100vw - 32px)); max-height: calc(100vh - 32px); padding: 22px; color: var(--ink); background: var(--panel); border: 1px solid var(--line-2); border-top-color: var(--ink-2);
          box-shadow: 0 0 0 1px rgba(var(--sig-rgb), .08), 0 24px 80px -12px rgba(0, 0, 0, .9), 0 0 60px -20px rgba(var(--sig-rgb), .35); }
        .fs::backdrop { background: rgba(2, 4, 3, .8); }
        @media (prefers-reduced-motion: no-preference) { .fs[open] { animation: rise .2s var(--ease); } @keyframes rise { from { opacity: 0; transform: translateY(8px); } } }
        /* iPadOS before 15.4 has no <dialog>: closed ones stay hidden, and the script opens one as a fixed overlay. */
        dialog:not([open]) { display: none; }
        dialog[data-fallback] { position: fixed; z-index: 30; top: calc(16px + var(--safe-top)); left: 0; right: 0; margin: 0 auto; overflow: auto; box-shadow: 0 0 0 100vmax rgba(2, 4, 3, .8); }
        .fs[open] { display: flex; flex-direction: column; gap: 12px; }
        .fs-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
        .fs-head h2, .ask h2 { font: 600 17px var(--sans); overflow-wrap: anywhere; }
        .ask { width: min(520px, calc(100vw - 32px)); }
        .ask[data-danger] { border-color: rgba(var(--bad-rgb), .6); border-top-color: var(--bad); box-shadow: 0 24px 80px -12px rgba(0, 0, 0, .9), 0 0 60px -20px rgba(var(--bad-rgb), .4); }
        .ask[data-danger] #ask-yes { background: var(--bad); border-color: var(--bad); color: #1a0503; box-shadow: 0 6px 22px -8px rgba(var(--bad-rgb), .7); }
        .ask p { margin: 0; color: var(--ink-2); overflow-wrap: anywhere; }
        .ask p:empty { display: none; }
        .ask .actions { justify-content: flex-end; }
        .fs ul, .fs ol { list-style: none; margin: 0; padding: 0; }
        .fs-crumbs { display: flex; flex-wrap: wrap; font-size: 12px; }
        .fs-crumbs li + li::before { content: "/"; color: var(--dim); padding: 0 5px; }
        .fs-crumbs button, .fs-body li button { border: 0; text-transform: none; letter-spacing: 0; font-weight: 400; text-align: left; overflow-wrap: anywhere; box-shadow: none; }
        .fs-crumbs button { padding: 2px 0; font-size: 12px; color: var(--ink-2); }
        .fs-crumbs [aria-current] { color: var(--sig); font-weight: 600; }
        .fs-path { display: flex; gap: 8px; }
        #fs-search { flex: none; width: 100%; }
        .fs-body { display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 18px; min-height: 0; }
        .fs-body > div { min-width: 0; }
        .fs-body .label { display: block; color: var(--ink-2); margin-bottom: 6px; }
        .fs-body ul { max-height: 42vh; overflow: auto; }
        .fs-body li button { display: block; width: 100%; padding: 8px 6px; border-bottom: 1px solid var(--line); font-size: 13px; }
        .fs-body li i { font-style: normal; color: var(--ink-2); margin-right: 6px; }
        .fs-body li button:hover i, .fs-body li button:hover .sub { color: inherit; }
        .fs-new { display: flex; gap: 10px; }
        .fs .actions { margin-top: 0; }
        #storage-confirm-body p { overflow-wrap: anywhere; margin: 0 0 8px; }
        .pv-text { margin: 0; min-height: 120px; max-height: 46vh; overflow: auto; padding: 12px; font: 12px/1.5 var(--mono); color: var(--ink); background: var(--bg); border: 1px solid var(--line-2); white-space: pre-wrap; overflow-wrap: anywhere; }
        textarea.pv-text { width: 100%; height: 46vh; resize: vertical; }
        .pv .actions { align-items: center; }
        .pv [aria-pressed="true"] { color: var(--amber); border-color: var(--amber); }

        /* Toasts: what an action said, top right. Done fades by itself; working stays until it ends; failed stays until dismissed. */
        .toasts { position: fixed; z-index: 35; right: max(20px, var(--safe-right)); top: calc(20px + var(--safe-top)); display: flex; flex-direction: column; gap: 8px; width: min(420px, calc(100vw - 32px)); pointer-events: none; }
        .toast { pointer-events: auto; display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: start; gap: 10px; padding: 12px 14px; font-size: 13.5px; background: var(--panel-2); border: 1px solid var(--sig);
          box-shadow: 0 14px 40px -14px rgba(0, 0, 0, .9), 0 0 30px -12px rgba(var(--sig-rgb), .5); overflow-wrap: anywhere; }
        .toast::before { content: ""; width: 8px; height: 8px; margin-top: 6px; background: var(--sig); box-shadow: var(--glow); }
        .toast[data-kind="work"] { border-color: var(--amber); box-shadow: 0 14px 40px -14px rgba(0, 0, 0, .9), 0 0 30px -12px rgba(var(--amber-rgb), .5); }
        .toast[data-kind="work"]::before { background: none; border: 1.5px solid var(--amber); border-right-color: transparent; border-radius: 50%; width: 10px; height: 10px; margin-top: 5px; box-shadow: none; }
        .toast[data-kind="bad"] { border-color: var(--bad); box-shadow: 0 14px 40px -14px rgba(0, 0, 0, .9), 0 0 30px -12px rgba(var(--bad-rgb), .5); }
        .toast[data-kind="bad"]::before { background: var(--bad); outline: 1px solid var(--bad); outline-offset: 2px; box-shadow: none; }
        .toast button { padding: 0 6px; border: 0; color: var(--ink-2); font-size: 14px; line-height: 20px; letter-spacing: 0; box-shadow: none; }
        @media (prefers-reduced-motion: no-preference) {
          .toast { animation: toast-in .28s var(--ease); } @keyframes toast-in { from { opacity: 0; transform: translateY(10px); } }
          .toast[data-out] { animation: toast-out .2s ease-in forwards; } @keyframes toast-out { to { opacity: 0; transform: translateX(16px); } }
          .toast[data-kind="work"]::before { animation: turn .8s linear infinite; }
        }

        /* The save bar shows only while there is something to save, reload or review */
        .savebar { position: sticky; bottom: 0; z-index: 9; margin: 0 -36px; padding: 0 36px var(--safe-bottom); border-top: 1px solid var(--amber); background: rgba(11, 16, 14, .97); box-shadow: 0 -12px 40px -16px rgba(var(--amber-rgb), .5); }
        .save-row { display: flex; align-items: center; justify-content: space-between; gap: 18px; padding: 14px 0; }
        .save-buttons { display: flex; gap: 8px; flex-shrink: 0; }
        .save-buttons .primary { padding: 9px 16px; }
        .savebar .note { margin: 2px 0 0; }
        #save-state { font: 600 13px var(--mono); }
        #save-state[data-pending="true"] { color: var(--amber); }
        .main::after { content: ""; display: block; height: 16px; }

        /* Narrower: the rail turns into a band above the work; on a phone the state and Start/Stop stay pinned at the top
           and the views at the bottom. */
        @media (max-width: 1100px) { .dials { grid-template-columns: minmax(0, 1fr); } .speed-row { grid-template-columns: minmax(0, 1fr); gap: 20px; } }
        @media (max-width: 900px) {
          .shell { grid-template-columns: minmax(0, 1fr); background: none; }
          .rail { position: static; height: auto; overflow: visible; display: grid; grid-template-columns: 170px minmax(0, 1fr); gap: 14px 18px; background: var(--rail); border-bottom: 1px solid var(--line);
            padding: calc(66px + var(--safe-top)) max(16px, var(--safe-right)) 16px max(16px, var(--safe-left)); }
          .brand { grid-column: 1 / -1; }
          .crane { height: 130px; grid-row: span 2; }
          .state { margin: 0; }
          .model { padding-top: 0; border-top: 0; }
          .rail-foot { display: none; }
          /* Pinned: the state plate and Start/Stop at the top, the views at the bottom. */
          .rail::before { content: ""; position: fixed; z-index: 20; top: 0; left: 0; right: 0; height: calc(54px + var(--safe-top)); background: rgba(9, 13, 11, .96); border-bottom: 1px solid var(--line); }
          #chip { position: fixed; z-index: 21; top: calc(10px + var(--safe-top)); left: max(16px, var(--safe-left)); max-width: calc(100vw - 190px); overflow: hidden; }
          .power { position: fixed; z-index: 21; top: calc(10px + var(--safe-top)); right: max(16px, var(--safe-right)); width: auto !important; min-height: 34px; }
          .views { position: fixed; z-index: 20; left: 0; right: 0; bottom: 0; flex-direction: row; gap: 0; padding: 0 max(4px, var(--safe-right)) var(--safe-bottom) max(4px, var(--safe-left)); background: rgba(9, 13, 11, .97); border-top: 1px solid var(--line); }
          .views button { flex: 1; flex-direction: column; justify-content: center; gap: 4px; min-height: 56px; padding: 0; font-size: 10px; letter-spacing: .1em; clip-path: none; text-align: center; }
          .views button i { position: absolute; margin: 0; transform: translate(14px, -12px); }
          .views button { position: relative; }
          .main { padding: 20px max(16px, var(--safe-right)) calc(76px + var(--safe-bottom)) max(16px, var(--safe-left)); gap: 16px; }
          .savebar { margin: 0 -16px; padding: 0 16px; bottom: calc(57px + var(--safe-bottom)); }
          .toasts { top: calc(64px + var(--safe-top)); }
          #view-run, #view-setup, #view-library, #view-settings { gap: 16px; }
          .hud { padding: 16px; }
          details.block > summary { padding: 14px 16px; }
          details.block > :not(summary) { margin-left: 16px; margin-right: 16px; }
          .wide { display: none; }
          #recent td { white-space: nowrap; }
          #recent th { white-space: normal; }
          #recent .sub { display: none; }
          /* The ending column is hidden here: an interrupted or failed request says so under its prompt. */
          #recent .sub.ending { display: block; white-space: normal; }
          .mrow { grid-template-columns: 12px minmax(0, 1fr); }
          .mrow .hact { grid-column: 2; flex-wrap: wrap; }
          .job-row { grid-template-columns: minmax(0, 1fr) auto; }
          .job-row button { grid-column: 1 / -1; justify-self: start; }
          .slowed .notice-box { grid-template-columns: minmax(0, 1fr); }
          .add-row { flex-wrap: wrap; }
          .hookup { grid-template-columns: minmax(0, 1fr) auto; }
          .hookup .label { grid-column: 1 / -1; margin-bottom: -6px; }
          .save-row { align-items: stretch; flex-direction: column; gap: 8px; }
          .save-buttons button { flex: 1; padding: 9px; }
          .sitems { padding-left: 0; }
          .sitems .frow { flex-direction: column; align-items: flex-start; }
          /* Each place the experts are read from becomes a block: drive and role (reads at the right), then size and state. */
          #x-sources thead { display: none; }
          #x-sources table, #x-sources tbody { display: block; }
          #x-sources tr { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 2px 14px; padding: 11px 0; border-bottom: 1px solid var(--line); }
          #x-sources tr:last-child { border-bottom: 0; }
          #x-sources td { padding: 0; border: 0; }
          #x-sources .x-reads { grid-column: 3; grid-row: 1; }
          #x-sources .x-role { white-space: normal; }
          #x-sources .x-reads[data-l]::before { content: attr(data-l) " "; color: var(--ink-2); }
          #x-sources .x-sz { grid-column: 1; grid-row: 2; text-align: left; color: var(--ink-2); }
          #x-sources .x-state { grid-column: 2 / -1; grid-row: 2; }
          .drives label { grid-template-columns: auto minmax(0, 1fr) auto; }
          .drives label > span:last-child { grid-column: 2 / -1; text-align: left; color: var(--ink-2); }
          .x-shared tr { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 12px; padding: 8px 0; }
          .x-shared td { display: block; padding: 0; border: 0; }
          .x-shared td:nth-child(3), .x-shared td:nth-child(4) { grid-column: 1 / -1; }
          .sm-modes th, .sm-modes th.r { white-space: normal; vertical-align: bottom; }
          .fs { padding: 16px; }
          .fs-body { grid-template-columns: 1fr; gap: 12px; }
          .fs-places ul { display: flex; flex-wrap: wrap; gap: 6px; max-height: none; }
          .fs-places li button { border: 1px solid var(--line-2); padding: 5px 9px; }
          .fs-body #fs-list { max-height: 38vh; }
          .acc-open { grid-template-columns: 1fr; }
          .acc-qr { grid-row: auto; }
          .pair { grid-template-columns: minmax(0, 1fr); }
        }
        @media (max-width: 760px) {
          .rail { grid-template-columns: 120px minmax(0, 1fr); padding-top: calc(64px + var(--safe-top)); gap: 10px 14px; }
          .brand, .badges, .live-text, .state > :not(#chip) { display: none; }
          .state { display: contents; }
          .crane { height: 96px; grid-row: auto; }
          .model { justify-content: center; }
          /* Off Now, only the pinned strip and tab bar stay of the rail. */
          #page:not([data-view="run"]) .rail { display: block; height: 0; padding: 0; border: 0; }
          #page:not([data-view="run"]) :is(.crane, .model > :not(.power)) { display: none; }
          #page:not([data-view="run"]) .main { padding-top: calc(70px + var(--safe-top)); }
          .path { grid-template-columns: minmax(0, 1fr); }
          .mem { grid-template-columns: minmax(0, 1fr); }
          .mem .keys { margin-top: 12px; }
        }
        @media (max-width: 560px) {

          .power-more, .x-hot, .x-chip-name { display: none; }
          .px { height: 60px; }
          .keys { grid-template-columns: 1fr; }
          .flows { grid-template-columns: minmax(0, 1fr); }
        }
        @media (max-width: 760px) {
          #health { grid-template-columns: minmax(0, 1fr); }
        }
        /* Advanced: one row a setting, its control beside its name, what it does below. */
        .adv-group { border: 0; padding: 0; margin: 0 0 22px; min-width: 0; }
        .adv-group legend { font: 600 12px var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--ink-2); padding: 0 0 8px; }
        .adv-row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 18rem); gap: 4px 16px; align-items: center; padding: 10px 0; border-top: 1px solid var(--line-2); }
        .adv-row > label code, .adv-control code { font-size: 12px; color: var(--ink-2); overflow-wrap: anywhere; }
        .adv-control { display: flex; gap: 8px; align-items: center; justify-content: flex-end; flex-wrap: wrap; min-width: 0; }
        .adv-control input[type="text"], .adv-control input[type="number"], .adv-control input[type="password"], .adv-control select { width: 100%; min-width: 0; }
        .adv-row .fhint { grid-column: 1 / -1; margin: 0; }
        .adv-when { color: var(--ink-2); }
        @media (max-width: 640px) { .adv-row { grid-template-columns: 1fr; } .adv-control { justify-content: flex-start; } }
        /* A finger gets a taller target than a pointer needs. */
        @media (pointer: coarse) { button.small, .measure, .auto, .sact button { min-height: 36px; } .q, .hmore > summary { width: 32px; height: 32px; } }
        @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
        """#
}
