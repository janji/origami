enum DashboardStyles {
    static let css = #"""
        /* Origami's dashboard: paper folded out of the dark. One pale paper in five shades, one light (`--sig`) for what is alive or
           chosen, amber only for what is wrong. No boxes: pages are laid on lines and air, and what holds something is a fold. */
        :root { color-scheme: dark; --bg: #060807; --ink: #d8efe3; --ink-2: #9db3a7; --dim: #82978b; --line: #1f2a25; --line-2: #38483f; --edge: #4a5d53; --sig: #8cffc9; --on-sig: #03120a;
          --amber: #ffb84d; --bad: #ff8d7a; --p0: #101713; --p1: #17201b; --panel: #0e1411; --mono: ui-monospace, "SF Mono", Menlo, monospace; --ease: cubic-bezier(.16, 1, .3, 1);
          --safe-top: env(safe-area-inset-top, 0px); --safe-bottom: env(safe-area-inset-bottom, 0px); --safe-left: env(safe-area-inset-left, 0px); --safe-right: env(safe-area-inset-right, 0px); }
        * { box-sizing: border-box; min-width: 0; }
        [hidden] { display: none !important; }
        body { margin: 0; padding: var(--safe-top) var(--safe-right) calc(76px + var(--safe-bottom)) var(--safe-left); background: var(--bg); color: var(--ink); font: 16px/1.5 system-ui, -apple-system, "SF Pro Text", "Helvetica Neue", Arial, sans-serif; font-variant-numeric: tabular-nums; overflow-x: clip; -webkit-text-size-adjust: 100%; }
        ::selection { background: var(--sig); color: var(--on-sig); }
        :focus-visible { outline: 2px solid var(--sig); outline-offset: 3px; }
        h1, h2, h3, h4, p, dl, dd, ol, ul, figure { margin: 0; }
        h1 { font-size: clamp(30px, 3.6vw, 46px); line-height: 1.08; font-weight: 600; letter-spacing: -.022em; text-wrap: balance; }
        h2 { font-size: 20px; font-weight: 600; letter-spacing: -.01em; }
        fieldset { border: 0; margin: 0; padding: 0; }
        a { color: var(--ink); text-decoration-color: var(--edge); text-underline-offset: 4px; }
        a:hover { color: var(--sig); }
        code { font: 14px var(--mono); color: var(--sig); overflow-wrap: anywhere; }
        .wrap { max-width: 1320px; margin: 0 auto; padding: 0 40px; }
        .sub { color: var(--ink-2); font-size: 18px; max-width: 44ch; text-wrap: pretty; }
        .fine, .empty { font-size: 14px; color: var(--ink-2); }
        .empty { font-size: 15px; max-width: 62ch; }
        .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
        /* A line that says why something waits or what just happened; empty, it takes no room. */
        .note { font-size: 14px; color: var(--ink-2); max-width: 78ch; overflow-wrap: anywhere; }
        .note:empty, .fine:empty, .effect:empty, .live-text:empty { display: none; }

        /* Buttons and fields. */
        button { font: inherit; color: inherit; background: none; border: 0; padding: 0; cursor: pointer; text-align: start; }
        .btn, .fs .actions button, .fs .button, .fs-head button, .fs-path button, .fs-new button, .pv .add-row button, #folders button, #st-result button { display: inline-block; border: 1px solid var(--line-2); padding: 10px 18px; font-size: 16px; line-height: 1.5; font-weight: 500; text-decoration: none; color: var(--ink); transition: color .15s, border-color .15s, background .15s; }
        .btn.sm, .fs .actions button, .fs .button, .fs-head button, .fs-path button, .fs-new button, .pv .add-row button, #folders button, #st-result button { padding: 7px 13px; font-size: 15px; }
        .btn.main, .fs .actions .primary { background: var(--sig); border-color: var(--sig); color: var(--on-sig); }
        .link { color: var(--ink-2); text-decoration: underline; text-decoration-color: var(--line-2); text-underline-offset: 4px; padding: 10px 0; }
        .link.sm { padding: 5px 0; font-size: 15px; }
        .tog { padding: 5px 12px; font-size: 14px; border: 1px solid var(--edge); color: var(--ink-2); }
        .tog[aria-pressed="true"] { background: var(--sig); border-color: var(--sig); color: var(--on-sig); font-weight: 600; }
        @media (hover: hover) {
          .btn:hover:enabled, a.btn:hover, .fs button:hover:enabled, #folders button:hover:enabled, #st-result button:hover:enabled, .tog[aria-pressed="false"]:hover:enabled { border-color: var(--sig); color: var(--sig); }
          .btn.main:hover:enabled, .fs .actions .primary:hover:enabled { background: #c2ffe3; color: var(--on-sig); }
          .link:hover:enabled { color: var(--sig); }
        }
        button:disabled { cursor: not-allowed; }
        .btn:disabled, .link:disabled, .tog:disabled, .fs button:disabled, #folders button:disabled, #st-result button:disabled { opacity: .5; }
        button[aria-busy="true"] { opacity: 1 !important; color: var(--sig); border-color: var(--sig); background: none; cursor: progress; }
        button[aria-busy="true"][data-busy] { font-size: 0 !important; }
        button[aria-busy="true"][data-busy]::after { content: attr(data-busy); font-size: 15px; }
        button[data-failed] { border-color: var(--amber) !important; }
        [data-ask] { border-color: var(--amber) !important; color: var(--amber) !important; }
        input[type="text"], input[type="search"], input[type="password"], input[type="number"], select, textarea { font: inherit; color: var(--ink); background: #0b100d; border: 1px solid var(--edge); border-radius: 0; padding: 9px 11px; width: 100%; }
        input::placeholder { color: var(--dim); }
        [aria-invalid="true"] { border-color: var(--amber); }
        select { appearance: none; -webkit-appearance: none; padding-right: 32px; background: linear-gradient(45deg, transparent 50%, var(--ink-2) 50%) no-repeat right 17px center / 6px 6px, linear-gradient(-45deg, transparent 50%, var(--ink-2) 50%) no-repeat right 11px center / 6px 6px, #0b100d; }
        input[type="range"] { appearance: none; -webkit-appearance: none; display: block; width: 100%; height: 30px; background: none; margin: 0; cursor: pointer; }
        input[type="range"]::-webkit-slider-runnable-track { height: 3px; background: #3b4d43; }
        input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 20px; height: 20px; margin-top: -9px; background: var(--sig); transform: rotate(45deg) scale(.82); }
        input[type="range"]::-moz-range-track { height: 3px; background: #3b4d43; }
        input[type="range"]::-moz-range-thumb { width: 15px; height: 15px; border: 0; border-radius: 0; background: var(--sig); transform: rotate(45deg); }
        :disabled > input[type="range"], input[type="range"]:disabled { cursor: not-allowed; opacity: .55; }
        .check { display: flex; gap: 10px; align-items: baseline; cursor: pointer; font-size: 15px; }
        .check small { display: block; font-size: 13px; color: var(--ink-2); }
        /* A choice is a small square on its corner, lit when chosen. */
        input[type="radio"], input[type="checkbox"] { appearance: none; -webkit-appearance: none; flex: none; width: 14px; height: 14px; margin: 0; border: 1px solid #6d857a; background: none; transform: rotate(45deg) scale(.8); cursor: pointer; }
        input[type="checkbox"] { transform: none; width: 15px; height: 15px; align-self: center; }
        input[type="radio"]:checked, input[type="checkbox"]:checked { background: var(--sig); border-color: var(--sig); }
        input[type="checkbox"]:checked { clip-path: polygon(0 0, 100% 0, 100% 62%, 62% 100%, 0 100%); }
        input:disabled { cursor: not-allowed; }
        details > summary { cursor: pointer; }
        details:not(.fold) > summary { list-style: none; width: fit-content; color: var(--ink-2); font-size: 15px; text-decoration: underline; text-decoration-color: var(--line-2); text-underline-offset: 4px; padding: 4px 0; }
        summary::-webkit-details-marker { display: none; }
        details:not(.fold) > summary:hover { color: var(--sig); }
        .acts { display: flex; gap: 14px 20px; align-items: center; flex-wrap: wrap; }
        .acts2 { display: flex; gap: 8px 18px; flex-wrap: wrap; align-items: center; }
        .acts2.last { margin-top: 24px; }
        .acts:empty, .acts2:empty { display: none; }
        .qh { display: flex; justify-content: space-between; gap: 12px; align-items: center; }

        /* The top of every page: the name, the four pages, and a small crane that says the state. */
        header { display: flex; align-items: center; gap: 36px; height: 76px; }
        .logo { display: flex; align-items: center; gap: 10px; font-weight: 600; }
        .logo svg { width: 34px; height: 20px; }
        nav.views { display: flex; gap: 6px; }
        .views button { position: relative; padding: 9px 14px; color: var(--ink-2); }
        .views button:hover { color: var(--ink); }
        .views button[aria-current] { color: var(--ink); background: var(--p1); clip-path: polygon(0 0, 100% 0, calc(100% - 9px) 100%, 0 100%); }
        #setup-dot { display: inline-block; width: 7px; height: 7px; margin: 0 0 2px 8px; background: var(--sig); transform: rotate(45deg); }
        .mini { margin-left: auto; color: var(--ink-2); display: flex; gap: 10px; align-items: center; }
        .mini:hover { color: var(--ink); }
        .mini svg { width: 28px; height: 17px; flex: none; }
        .mini:is([data-state="stopped"], [data-state="down"], [data-state="loading"], [data-state="reloading"], [data-state="stopping"], [data-state="unavailable"]) svg { opacity: .45; }
        .mini[data-state="warn"] { color: var(--amber); }
        .bands { display: grid; gap: 10px; }
        .band { padding: 10px 0; color: var(--ink-2); border-bottom: 1px solid var(--line); }
        .job { padding: 14px 0 18px; border-bottom: 1px solid var(--line); }
        .job-row { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; align-items: center; gap: 8px 22px; }
        .job h2 { font-size: 16px; }
        #job-stage { font-size: 15px; color: var(--ink-2); overflow-wrap: anywhere; }
        .job-figure { font-size: 24px; font-weight: 600; }
        .job-track { display: block; height: 8px; margin-top: 12px; background: var(--p1); clip-path: polygon(0 0, 100% 30%, 100% 100%, 0 70%); }
        .job-track span { display: block; height: 100%; background: var(--sig); transition: width .6s var(--ease); }
        .job[data-state="failed"] h2 { color: var(--amber); }
        .job:is([data-state="failed"], [data-state="cancelled"]) .job-track { display: none; }

        /* Now. */
        .stage { display: grid; justify-items: center; padding-bottom: 10px; }
        .stage .paper { width: 100%; max-width: 680px; }
        #crane { display: block; width: 100%; height: clamp(220px, 36vh, 340px); cursor: pointer; }
        .memwrap { max-width: 440px; margin: 0 auto; cursor: pointer; }
        .words { display: grid; gap: 8px; justify-items: center; text-align: center; }
        .words .acts { justify-content: center; margin-top: 10px; }
        .stage.has h1 { font-size: 26px; letter-spacing: -.02em; margin-top: 14px; }
        .stage.open { grid-template-columns: minmax(300px, 5fr) 8fr; gap: 48px; align-items: center; min-height: min(52vh, 500px); }
        .stage.open .words { justify-items: start; text-align: left; gap: 16px; }
        .stage.open .acts { justify-content: start; }
        .stage.open h1 { font-size: clamp(28px, 3vw, 40px); }
        .num b { display: block; font-size: clamp(104px, 14vw, 184px); line-height: .92; font-weight: 650; letter-spacing: -.055em; color: var(--ink); }
        .num span { display: block; font-size: 19px; color: var(--ink-2); margin-top: 8px; }
        .num i { font-style: normal; display: inline-block; transform-origin: 50% 60%; }
        .num i.f { animation: turn .42s var(--ease); }
        @keyframes turn { from { transform: perspective(500px) rotateX(-88deg); opacity: .2; } }
        .num.past b { color: #7f978a; }
        .num.warn b { color: var(--amber); }
        .which { position: relative; display: inline-block; color: var(--ink); font-weight: 600; border-bottom: 1px dashed var(--edge); }
        .which:hover { color: var(--sig); border-color: var(--sig); }
        .which select { position: absolute; inset: -8px 0; width: 100%; height: calc(100% + 16px); padding: 0; opacity: 0; cursor: pointer; font-size: 16px; }
        .which:has(select:focus-visible) { outline: 2px solid var(--sig); outline-offset: 5px; }
        .live-text { font-size: 15px; color: var(--ink-2); max-width: 70ch; overflow-wrap: anywhere; }
        .slowed { list-style: none; padding: 0; display: grid; gap: 8px; max-width: 60ch; color: var(--ink-2); }
        .slowed b { color: var(--amber); font-weight: 600; }
        .notice { display: grid; gap: 14px; max-width: 74ch; text-align: left; color: var(--ink-2); overflow-wrap: anywhere; }
        .notice h2 { color: var(--amber); }
        .notice[data-main] h2 { display: none; }
        .notice[data-main] { text-align: center; }
        .steps { padding-left: 22px; display: grid; gap: 8px; }
        .steps li::marker { color: var(--ink); font-weight: 600; }
        .notice .acts { justify-content: start; margin: 0; }
        .notice[data-main] .acts { justify-content: center; }
        .first { display: grid; gap: 14px; justify-items: center; color: var(--ink-2); max-width: 860px; }
        .path { list-style: none; padding: 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); width: min(720px, 86vw); counter-reset: step; }
        .path li { counter-increment: step; padding: 14px 18px; background: var(--p1); text-align: left; font-size: 14px; }
        .path li:nth-child(odd) { clip-path: polygon(0 0, 100% 9px, 100% 100%, 0 calc(100% - 9px)); }
        .path li:nth-child(even) { clip-path: polygon(0 9px, 100% 0, 100% calc(100% - 9px), 0 100%); background: var(--p0); }
        .path b { display: block; font-size: 16px; color: var(--ink); }
        .path b::before { content: counter(step) ". "; }
        .path [data-on] { background: var(--sig); color: var(--on-sig); }
        .path [data-on] b { color: var(--on-sig); }
        .wizard { max-width: 760px; margin: 20px auto 34px; display: grid; gap: 26px; }
        .wizard legend { padding: 0; font-size: 19px; font-weight: 600; }
        .wizard fieldset > p { color: var(--ink-2); font-size: 15px; }
        .wizard label { display: grid; grid-template-columns: 16px 1fr; gap: 0 10px; align-items: baseline; margin-top: 10px; cursor: pointer; }
        .wizard label .note { grid-column: 2; }
        .wizard legend .note { display: block; font-weight: 400; }
        .wizard input[type="text"] { margin: 8px 0 0 26px; width: calc(100% - 26px); }
        .figs { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px 48px; padding: 34px 0 8px; }
        .figs .when { grid-column: 1 / -1; border-top: 1px solid var(--line); padding-top: 20px; color: var(--ink-2); font-size: 15px; }
        .figs .when b { color: var(--ink); font-weight: 600; }
        .figs h2 { font-size: 15px; font-weight: 500; color: var(--ink-2); }
        .figs .n { font-size: 34px; font-weight: 600; letter-spacing: -.03em; line-height: 1.25; }
        .figs .n small { font-size: 15px; font-weight: 400; letter-spacing: 0; color: var(--ink-2); margin-left: 8px; }
        .figs div > p:not(.n) { color: var(--ink-2); font-size: 15px; margin: 2px 0 10px; }
        .why { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 22px 48px; padding: 26px 0 10px; }
        .why h2 { font-size: 16px; margin-bottom: 4px; }
        .why p { color: var(--ink-2); font-size: 15px; max-width: 60ch; text-wrap: pretty; }
        .why p + p { margin-top: 8px; }
        .day { margin-top: 22px; padding-top: 22px; border-top: 1px solid var(--line); }
        .day .head { display: flex; justify-content: space-between; gap: 6px 32px; align-items: baseline; flex-wrap: wrap; }
        .day .head p { color: var(--ink-2); font-size: 15px; flex: 1 1 420px; }
        .daynav { display: flex; gap: 18px; }
        .fscroll { overflow-x: auto; overflow-y: hidden; }
        #dots { display: block; width: 100%; height: 320px; cursor: pointer; }
        #dots:focus-visible { outline-offset: -2px; }
        .one { display: grid; grid-template-columns: minmax(260px, 5fr) 8fr; gap: 48px; align-items: center; color: var(--ink-2); min-height: 110px; }
        .one b { color: var(--ink); font-weight: 600; }
        .one small { display: block; font-size: 14px; }
        #recent { max-width: 620px; margin: 30px auto 0; }
        #recent > p { color: var(--ink-2); margin: 4px 0 12px; }

        /* A sheet of paper cut to true areas: pieces on the canvas, names in `.labs`, the pointer a lamp over it. */
        .sheet { position: relative; }
        .sheet canvas { display: block; width: 100%; }
        .sheet canvas.hit { cursor: pointer; }
        .sheet .lamp { position: absolute; inset: 0 0 auto 0; aspect-ratio: 1; pointer-events: none; opacity: 0; transition: opacity .4s; background: radial-gradient(circle 190px at var(--x, 50%) var(--y, 50%), rgba(255, 255, 255, .34), transparent); mix-blend-mode: soft-light; }
        @media (hover: hover) { .sheet:hover .lamp { opacity: 1; } }
        .lab { position: absolute; transform: translate(-50%, -50%); text-align: center; font-size: 13px; line-height: 1.25; pointer-events: none; white-space: nowrap; }
        .lab b { display: block; font-size: 15px; font-weight: 600; }
        .lab.s, .lab.s b { font-size: 13px; }
        .call { position: absolute; font-size: 13px; line-height: 18px; white-space: nowrap; color: var(--ink); pointer-events: none; }
        .call b { font-weight: 600; }
        .sheet svg.lead { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }

        /* A strip folded like an accordion: parts of a whole, or a choice. */
        .strip-box { position: relative; }
        .strip { display: flex; padding: 8px 0; width: 100%; }
        .strip > * { height: 58px; display: flex; align-items: center; justify-content: center; font-size: 14px; overflow: hidden; white-space: nowrap; min-width: 4px; transition: background .2s, color .2s, flex-grow .5s var(--ease); }
        .strip > :nth-child(odd) { clip-path: polygon(0 0, 100% 9px, 100% 100%, 0 calc(100% - 9px)); }
        .strip > :nth-child(even) { clip-path: polygon(0 9px, 100% 0, 100% calc(100% - 9px), 0 100%); }
        .strip > button, .strip > label { flex: 1; background: var(--p1); color: var(--ink-2); cursor: pointer; }
        .strip > :is(button, label):nth-child(even) { background: var(--p0); }
        .strip > :is(button, label):hover { color: var(--ink); }
        .strip > button.far { color: #6f8579; }
        .strip > button[aria-checked="true"], .strip > label:has(input:checked) { background: var(--sig); color: var(--on-sig); font-weight: 600; }
        .strip > button:focus-visible, .strip > label:has(input:focus-visible) { outline: 0; box-shadow: inset 0 0 0 3px var(--ink); }
        .strip > button:disabled { color: #5d7568; cursor: not-allowed; }
        .strip > button[aria-checked="true"]:disabled { background: #5d8a75; color: var(--on-sig); }
        .strip label input { position: absolute; opacity: 0; pointer-events: none; }
        .strip.short > * { height: 44px; }
        .out { position: relative; height: 0; }
        .out span { position: absolute; font-size: 13px; line-height: 18px; white-space: nowrap; color: var(--ink); }
        .out i { position: absolute; top: -6px; width: 1px; background: #6d857a; }
        .open .strip > * { animation: unfold .5s var(--ease) both; }
        @keyframes unfold { from { transform: scaleX(.55); } }

        /* Models. */
        .top { padding: 22px 0 30px; display: flex; justify-content: space-between; align-items: end; gap: 24px 32px; flex-wrap: wrap; }
        .top .sub { margin-top: 8px; max-width: 62ch; }
        .space { display: grid; grid-template-columns: minmax(0, 1fr) 400px; gap: 48px; align-items: start; }
        .space > :first-child { position: sticky; top: 20px; display: grid; gap: 8px; justify-items: start; }
        .sheets { display: flex; gap: 28px; align-items: flex-end; width: 100%; margin-bottom: 12px; }
        .sheets figcaption { display: flex; justify-content: space-between; gap: 2px 12px; padding-top: 12px; font-size: 15px; color: var(--ink-2); flex-wrap: wrap; }
        .sheets figcaption b { color: var(--ink); font-weight: 600; }
        .away { color: var(--amber); }
        #storage-recovery:not(:empty) { display: grid; gap: 12px; padding-bottom: 24px; color: var(--ink-2); }
        button.row { display: grid; grid-template-columns: 18px 1fr auto; gap: 12px; width: 100%; padding: 12px 0; border-bottom: 1px solid var(--line); align-items: center; transition: color .15s; }
        .row:hover, .row[aria-expanded="true"] { color: var(--sig); }
        .sw { width: 18px; height: 18px; clip-path: polygon(0 0, 100% 0, 100% 62%, 62% 100%, 0 100%); }
        .row small, .clear small, .pair small { display: block; color: var(--ink-2); font-size: 13px; font-weight: 400; }
        .row .gb, .clear b { font-weight: 600; }
        .more { padding: 14px 0 20px 30px; border-bottom: 1px solid var(--line); display: grid; gap: 12px; color: var(--ink-2); font-size: 15px; }
        .more h3 { font-size: 15px; color: var(--ink); font-weight: 600; margin-top: 4px; }
        .more b { color: var(--ink); font-weight: 600; }
        .more .strip > * { height: 46px; font-size: 13px; }
        .pair { display: grid; grid-template-columns: 1fr auto auto; gap: 8px 14px; align-items: baseline; }
        .pair > b { text-align: right; }
        .clear { display: grid; grid-template-columns: 1fr auto auto; gap: 14px; align-items: center; padding: 12px 0; border-bottom: 1px solid var(--line); }
        .raw { font: 12px var(--mono); color: var(--dim); overflow-wrap: anywhere; }
        .paths p { font-size: 13px; overflow-wrap: anywhere; margin-top: 6px; }
        #experts, #x-now, #x-change, #x-size-row, .x-place { display: grid; gap: 12px; }
        #x-sources { display: grid; gap: 8px; }
        #x-sources small { display: block; font-size: 13px; }
        #x-now p:empty, #x-change p:empty { display: none; }
        #x-change { border-top: 1px solid var(--line); padding-top: 14px; }
        .pick { display: grid; gap: 2px; }
        .pick label { display: grid; grid-template-columns: 16px 1fr; gap: 10px; padding: 8px 0; align-items: baseline; cursor: pointer; color: var(--ink-2); }
        .pick label:has(:checked) { color: var(--ink); }
        .pick label.no { cursor: not-allowed; opacity: .75; }
        .pick small { display: block; font-size: 13px; color: var(--ink-2); }
        #x-folder-row { font-size: 13px; overflow-wrap: anywhere; }
        #x-folder { display: block; }
        .land { margin: 4px 0; }
        #land { display: block; width: 100%; height: 110px; }
        .land canvas + input { margin-top: -6px; }
        .ends { display: flex; justify-content: space-between; font-size: 13px; }
        .add { padding: 0 0 30px; display: grid; gap: 10px; max-width: 760px; }
        .add-row { display: flex; gap: 10px; align-items: center; }
        .add-row button { flex: none; }
        .add-row label { flex: none; color: var(--ink-2); }
        .add-info { color: var(--ink-2); font-size: 15px; overflow-wrap: anywhere; }

        /* Saved: a preset is a note with its corner folded; a remembered prompt has a corner to fold. */
        .sec { padding: 0 0 46px; }
        .sec > h2 { font-size: 26px; }
        .sec > p:not(.note, .empty) { color: var(--ink-2); max-width: 66ch; margin: 4px 0 20px; }
        .notes { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 22px; }
        .notes > .empty { grid-column: 1 / -1; }
        .paper-note { position: relative; padding: 18px 20px 16px; background: linear-gradient(155deg, #1d2923, #121a16 70%); clip-path: polygon(0 0, calc(100% - 30px) 0, 100% 30px, 100% 100%, 0 100%); display: grid; gap: 8px; align-content: start; }
        .paper-note::after { content: ""; position: absolute; top: 0; right: 0; width: 30px; height: 30px; background: linear-gradient(45deg, #c9e4d6 0 50%, transparent 50%); }
        .paper-note.on { background: linear-gradient(155deg, #2b4a3b, #16241d 75%); }
        .paper-note.on::after { background: linear-gradient(45deg, var(--sig) 0 50%, transparent 50%); }
        .paper-note :is(h3, h4) { font-size: 18px; font-weight: 600; padding-right: 24px; overflow-wrap: anywhere; }
        .paper-note p { color: var(--ink-2); font-size: 14px; }
        .paper-note .acts2 { gap: 6px 14px; }
        .paper-note .link.sm { font-size: 14px; }
        .finger { display: grid; grid-template-columns: 110px 1fr; gap: 4px 12px; font-size: 14px; align-items: center; color: var(--ink-2); }
        .finger .strip { padding: 0; }
        .finger .strip > * { height: 15px; flex: 1; background: #33443b; }
        .finger .strip > :nth-child(odd) { clip-path: polygon(0 0, 100% 3px, 100% 100%, 0 calc(100% - 3px)); }
        .finger .strip > :nth-child(even) { clip-path: polygon(0 3px, 100% 0, 100% calc(100% - 3px), 0 100%); }
        .finger .strip > .on { background: var(--sig); }
        .preset-new { max-width: 680px; margin-top: 20px; }
        .mods { max-width: 620px; margin-bottom: 18px; }
        #prompts { display: grid; gap: 16px; }
        #prompts h3 { font-size: 17px; font-weight: 600; }
        #prompts > p { color: var(--ink-2); }
        .saves { border-top: 1px solid var(--line); }
        .save { display: grid; grid-template-columns: 22px minmax(160px, 1.3fr) minmax(110px, 1fr) 76px auto; gap: 14px; align-items: center; padding: 11px 0; border-bottom: 1px solid var(--line); }
        .save .bar { height: 8px; background: #94b5a4; clip-path: polygon(0 0, 100% 30%, 100% 100%, 0 70%); }
        .save small { color: var(--ink-2); font-size: 13px; display: block; }
        .save .gb { text-align: right; }
        .corner { width: 22px; height: 22px; background: #33443b; clip-path: polygon(0 0, 60% 0, 100% 40%, 100% 100%, 0 100%); transition: background .15s; }
        .corner:hover:enabled, .corner:focus-visible { background: var(--sig); }

        /* Settings. */
        .update { max-width: 520px; font-size: 15px; color: var(--ink-2); display: grid; gap: 4px; }
        .update b { color: var(--sig); font-weight: 600; }
        .set { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 36px 64px; align-items: start; }
        .q { display: grid; gap: 6px; align-content: start; }
        .q h3 { font-size: 19px; font-weight: 600; letter-spacing: -.01em; }
        .q > p, #d-override p, .q details p { color: var(--ink-2); font-size: 15px; }
        .q.dial > p:not(.effect, .note) { min-height: 46px; }
        .q .effect { font-size: 14px; color: var(--ink-2); }
        #d-override { margin-top: 8px; display: grid; gap: 2px; }
        #d-memory output { font-weight: 600; margin-right: 12px; }
        #health { font-size: 15px; color: var(--ink-2); }
        #health b { color: var(--ink); font-weight: 600; }
        #health .link { margin-right: 18px; }
        .wired { display: grid; gap: 8px; justify-items: start; border-top: 1px solid var(--line); padding-top: 12px; margin-top: 6px; }
        .wired dl { display: grid; grid-template-columns: auto auto; gap: 4px 20px; font-size: 14px; padding: 8px 0; color: var(--ink-2); }
        .wired dd { color: var(--ink); }
        .cp { display: grid; grid-template-columns: 84px 1fr auto; gap: 12px; align-items: center; padding: 10px 0; border-bottom: 1px solid var(--line); }
        .cp > span:first-child { color: var(--ink-2); }
        .cp code { white-space: pre-line; }
        .q .acts2 { margin-top: 8px; }
        #acc-open-box { display: grid; gap: 6px; margin-top: 14px; }
        #acc-open-box > p { color: var(--ink-2); font-size: 15px; }
        .acc-qr { width: 190px; height: 190px; background: #fff; padding: 10px; image-rendering: pixelated; }
        .fold { border-top: 1px solid var(--line); }
        .fold:last-child { border-bottom: 1px solid var(--line); }
        .fold > summary { list-style: none; display: grid; grid-template-columns: 22px 200px 1fr; gap: 12px; padding: 16px 0; align-items: center; }
        .fold > summary > span { color: var(--ink-2); }
        .fold > summary svg { width: 16px; height: 16px; transition: transform .3s var(--ease); }
        .fold[open] > summary svg { transform: rotate(90deg); }
        .fold > summary:hover b { color: var(--sig); }
        .fold > div { padding: 4px 0 26px 34px; display: grid; gap: 14px; }
        .fold > div > p, .fold details p { color: var(--ink-2); font-size: 15px; max-width: 78ch; }
        #sm-group { display: grid; gap: 14px; }
        .sm-dials { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 22px 48px; }
        .sm-dials .hint { color: var(--ink-2); font-size: 14px; }
        .sm-dials output { font-weight: 600; }
        .sm-dials label { font-weight: 600; }
        .tech { font: 12px var(--mono); color: var(--dim); margin-left: 8px; }
        .sm-mark { display: block; width: max-content; font-size: 13px; line-height: 18px; color: var(--ink-2); }
        #sm-choice { max-width: 560px; }
        table { border-collapse: collapse; width: 100%; font-size: 15px; }
        th { text-align: left; font-weight: 500; color: var(--ink-2); font-size: 14px; }
        th, td { padding: 8px 18px 8px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
        .r { text-align: right; }
        .sm-modes { overflow-x: auto; max-width: 640px; }
        #st-result { overflow-x: auto; }
        .tune-options { display: flex; gap: 14px 22px; flex-wrap: wrap; }
        .tune-options label { display: grid; gap: 4px; font-size: 14px; color: var(--ink-2); }
        .adv-group legend { font-size: 17px; font-weight: 600; padding: 16px 0 4px; }
        .adv-row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(200px, 300px); gap: 4px 24px; padding: 12px 0; border-bottom: 1px solid var(--line); align-items: center; }
        .adv-row strong { font-weight: 600; }
        .adv-row > label code { font-size: 12px; color: var(--dim); margin-left: 8px; }
        .adv-row > .fhint { grid-column: 1; font-size: 14px; color: var(--ink-2); max-width: 78ch; }
        .adv-control { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
        .adv-control > input { flex: 1; }
        .acc-check { display: flex; gap: 8px; align-items: center; font-size: 14px; }
        .fgroup { display: grid; gap: 8px; justify-items: start; padding-bottom: 20px; }
        .fgroup h3 { font-size: 16px; font-weight: 600; }
        .fhint { color: var(--ink-2); font-size: 14px; }
        .frow { display: flex; justify-content: space-between; align-items: center; gap: 14px; width: 100%; font-size: 15px; overflow-wrap: anywhere; }
        .frow .sub, .fs .sub, .fentries .sub { display: block; font-size: 13px; max-width: none; }
        .fentries { font-size: 15px; }
        .fentries select { display: inline-block; width: 76px; margin: 0 8px; }
        .events { max-height: 420px; overflow: auto; }
        .events div { display: grid; grid-template-columns: 78px 1fr; gap: 12px; padding: 5px 0; font-size: 15px; }
        .events time { color: var(--ink-2); }
        footer { padding: 24px 0; font-size: 14px; color: var(--dim); }
        .savebar { position: fixed; inset: auto 0 0 0; background: #13201a; border-top: 1px solid var(--line-2); z-index: 8; padding-bottom: var(--safe-bottom); }
        .savebar > div { display: flex; gap: 10px 24px; align-items: center; padding-top: 12px; padding-bottom: 12px; flex-wrap: wrap; }
        .said-what { margin-right: auto; flex: 1 1 320px; }
        #save-state { font-weight: 600; }

        /* Dialogs: a folder, a plan to confirm, a remembered prompt, a question. */
        .fs { width: min(780px, calc(100vw - 32px)); max-height: calc(100vh - 32px); max-height: calc(100dvh - 32px); padding: 26px; color: var(--ink); background: var(--panel); border: 1px solid var(--line-2); overflow: auto; overscroll-behavior: contain; }
        .fs::backdrop { background: rgba(2, 4, 3, .8); }
        .fs[data-fallback] { position: fixed; inset: 16px; margin: auto; z-index: 30; height: fit-content; }
        .fs[open] { display: flex; flex-direction: column; gap: 14px; }
        .fs p { color: var(--ink-2); overflow-wrap: anywhere; }
        .fs p + p { margin-top: 10px; }
        .fs-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
        .fs h2 { overflow-wrap: anywhere; }
        .fs .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
        .fs ul, .fs ol { list-style: none; padding: 0; }
        .fs-crumbs { display: flex; flex-wrap: wrap; font-size: 14px; }
        .fs-crumbs li + li::before { content: "/"; color: var(--dim); padding: 0 6px; }
        .fs-crumbs button { color: var(--ink-2); }
        .fs-crumbs [aria-current] { color: var(--ink); font-weight: 600; }
        .fs-path, .fs-new { display: flex; gap: 10px; }
        .fs-path button, .fs-new button { flex: none; }
        .fs-body { display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 24px; min-height: 0; }
        .fs-body .label { display: block; font-size: 14px; color: var(--ink-2); margin-bottom: 6px; }
        .fs-body ul { max-height: 42vh; overflow: auto; }
        .fs-body li button { display: block; width: 100%; padding: 9px 4px; border-bottom: 1px solid var(--line); font-size: 15px; overflow-wrap: anywhere; }
        .fs-body li i { font-style: normal; color: var(--ink-2); margin-right: 6px; }
        .fs label { display: flex; gap: 10px; align-items: baseline; }
        .pv-text { margin: 0; min-height: 60px; max-height: 46vh; overflow: auto; padding: 14px; font: 13px/1.5 var(--mono); color: var(--ink); background: var(--bg); border: 1px solid var(--line-2); white-space: pre-wrap; overflow-wrap: anywhere; }
        textarea.pv-text { width: 100%; height: 46vh; resize: vertical; }
        .pv [aria-pressed="true"] { color: var(--sig); border-color: var(--sig); }
        .ask { width: min(520px, calc(100vw - 32px)); }
        .ask p:empty { display: none; }
        .ask .actions { justify-content: flex-end; }
        .ask[data-danger] #ask-yes { background: var(--amber); border-color: var(--amber); color: #1f1200; }
        .keyask { max-width: 640px; margin: 14vh auto 0; padding: 0 24px; display: grid; gap: 18px; color: var(--ink-2); }
        .keyask h1 { color: var(--ink); }
        .toasts { position: fixed; z-index: 35; right: max(20px, var(--safe-right)); top: calc(20px + var(--safe-top)); display: grid; gap: 8px; width: min(420px, calc(100vw - 32px)); pointer-events: none; }
        .toast { pointer-events: auto; display: grid; grid-template-columns: 1fr auto; gap: 12px; padding: 13px 16px; font-size: 15px; background: #1a2921; clip-path: polygon(0 0, 100% 5px, 100% 100%, 0 calc(100% - 5px)); animation: arrive .28s var(--ease); overflow-wrap: anywhere; }
        .toast[data-kind="ok"] { background: #24402f; }
        .toast[data-kind="bad"] { background: #46320f; }
        .toast button { color: var(--ink-2); padding: 0 4px; }
        .toast[data-out] { opacity: 0; transition: opacity .2s; }
        @keyframes arrive { from { opacity: 0; transform: translateY(8px); } }

        @media (max-width: 1180px) {
          .space { grid-template-columns: 1fr; }
          .space > :first-child { position: static; }
          .stage.open { grid-template-columns: 1fr; gap: 24px; min-height: 0; }
          .why { grid-template-columns: 1fr; }
          .one { grid-template-columns: 1fr; gap: 4px; padding: 10px 0 16px; }
          .save { grid-template-columns: 22px 1fr 76px auto; }
          .save .bar { grid-column: 2; grid-row: 2; }
        }
        @media (max-width: 700px) {
          .wrap { padding: 0 18px; }
          header { gap: 8px; height: 64px; }
          .logo span { display: none; }
          .views { gap: 0; }
          .views button { padding: 11px 10px; }
          .mini:not([data-state="warn"]) span { display: none; }
          header:has(.mini[data-state="warn"]) { flex-wrap: wrap; height: auto; padding-top: 12px; padding-bottom: 12px; }
          .mini[data-state="warn"] { width: 100%; margin: 0; }
          .sub, .num span { font-size: 17px; }
          #crane { height: 210px; }
          .figs { grid-template-columns: 1fr; gap: 28px; }
          .path { grid-template-columns: 1fr; width: 100%; gap: 4px; }
          .path li:nth-child(n) { clip-path: none; }
          .strip > * { font-size: 12px; }
          .top { padding-bottom: 20px; }
          .sheets { flex-direction: column; align-items: flex-start; }
          .sheets figure { flex: none !important; width: var(--w); }
          .more { padding-left: 0; }
          .link.sm { padding: 9px 0; }
          .save { grid-template-columns: 22px 1fr 64px; gap: 4px 12px; }
          .save .bar { grid-column: 2 / 4; }
          .save .acts2 { grid-column: 2 / 4; }
          .set { grid-template-columns: 1fr; gap: 34px; }
          .q.dial > p:not(.effect, .note) { min-height: 0; }
          .fold > summary { grid-template-columns: 22px 1fr; }
          .fold > summary > span { grid-column: 2; }
          .fold > div { padding-left: 0; }
          .adv-row { grid-template-columns: 1fr; }
          .cp { grid-template-columns: 64px 1fr auto; }
          .job-row { grid-template-columns: minmax(0, 1fr) auto; }
          .add-row { flex-wrap: wrap; }
          .add-row input { flex: 1 1 100%; }
          .fs { padding: 18px; }
          .fs-body { grid-template-columns: 1fr; gap: 14px; }
          .fs-places ul { max-height: 24vh; }
        }
        @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
        """#
}
