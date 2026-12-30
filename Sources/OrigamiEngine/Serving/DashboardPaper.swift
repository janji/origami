/// The dashboard's drawings, first in the page's one script: the crane (Origami's state), a sheet cut into pieces of
/// true area (space on a drive or in memory), a folded strip (parts of a whole, or a choice) and the points of light
/// (the replies of a day). They draw what they are given and know nothing about Origami; `DashboardScript` does.
enum DashboardPaper {
    static let js = #"""
        "use strict";
        const $ = (id) => document.getElementById(id);
        const esc = (text) => String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
        const reduced = matchMedia("(prefers-reduced-motion: reduce)");
        const ease = (t) => 1 - (1 - Math.max(0, Math.min(1, t))) ** 3;
        // Paper tones, light to dark, then the lit one (live, chosen), what is empty, and the two inks.
        const PAPER = { pale: "#bfdccd", mid: "#94b5a4", deep: "#6f9482", dusk: "#4d6b5c", shade: "#25332c", night: "#17201b", lit: "#8cffc9", ink: "#d8efe3", dark: "#03120a" };
        const MONO = "ui-monospace, Menlo, monospace";

        // A canvas at its size on the page, cleared: its context, width and height in CSS pixels.
        function fit(canvas) {
          const w = canvas.clientWidth, h = canvas.clientHeight, d = window.devicePixelRatio || 1;
          if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
          const x = canvas.getContext("2d");
          x.setTransform(d, 0, 0, d, 0, 0); x.clearRect(0, 0, w, h);
          return [x, w, h];
        }
        function inside(x, y, P) {
          let hit = false;
          for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
            const [a, b] = P[i], [c, d] = P[j];
            if ((b > y) !== (d > y) && x < (c - a) * (y - b) / (d - b) + a) hit = !hit;
          }
          return hit;
        }
        // The distance to a polygon's nearest edge.
        function edge(x, y, P) {
          let best = 1e9;
          for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
            const [a, b] = P[j], [c, d] = P[i], u = c - a, v = d - b;
            const t = Math.max(0, Math.min(1, ((x - a) * u + (y - b) * v) / (u * u + v * v)));
            best = Math.min(best, Math.hypot(x - a - t * u, y - b - t * v));
          }
          return best;
        }

        // The crane: flat facets [[corners], brightness], its wings down by `f` (0 up, 1 down).
        const split = (a, b, tip, light, dark) => { const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; return [[[a, m, tip], light], [[m, b, tip], dark]]; };
        const crane = (f) => [
          ...split([47, 36], [61, 37], [76 + f * 3, 5 + f * 17], 0.7, 0.55),                 // far wing
          ...split([56, 37], [67, 41], [96, 11], 0.92, 0.72),                                // tail
          [[[33, 41], [50, 33], [50, 41]], 1], [[[50, 33], [67, 41], [50, 41]], 0.8],
          [[[33, 41], [50, 41], [50, 49]], 0.68], [[[50, 41], [67, 41], [50, 49]], 0.52],    // body
          ...split([34, 41], [44, 37], [10, 9], 0.98, 0.76),                                 // neck
          [[[10, 9], [3, 15], [13.5, 13]], 1],                                               // head
          ...split([40, 37], [58, 37], [32 - f * 4, f * 20], 1, 0.84),                       // near wing
        ];
        const centre = (P) => [P.reduce((n, p) => n + p[0], 0) / P.length, P.reduce((n, p) => n + p[1], 0) / P.length];
        // The flat sheet it is folded from: a rhombus cut into as many triangles as the crane has facets, each paired with the
        // nearest facet and turned so its corners travel least.
        const FLAT = (() => {
          const T = [[[50, 3], [94, 27], [6, 27]], [[50, 51], [94, 27], [6, 27]]];
          const area = (t) => Math.abs((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]));
          while (T.length < 13) {
            T.sort((a, b) => area(b) - area(a));
            const t = T.shift(), side = [0, 1, 2].map((i) => Math.hypot(t[i][0] - t[(i + 1) % 3][0], t[i][1] - t[(i + 1) % 3][1])), k = side.indexOf(Math.max(...side));
            const p = t[k], q = t[(k + 1) % 3], r = t[(k + 2) % 3], m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
            T.push([p, m, r], [m, q, r]);
          }
          return crane(0).map(([facet]) => {
            const c = centre(facet), far = T.map((t) => { const d = centre(t); return Math.hypot(c[0] - d[0], c[1] - d[1]); }), t = T.splice(far.indexOf(Math.min(...far)), 1)[0];
            const turns = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]].map((o) => o.map((i) => t[i]));
            const way = turns.map((u) => u.reduce((n, p, i) => n + Math.hypot(p[0] - facet[i][0], p[1] - facet[i][1]), 0));
            return turns[way.indexOf(Math.min(...way))];
          });
        })();
        const noise = (c, r) => { const v = Math.sin(c * 127.1 + r * 311.7) * 43758.5453; return v - Math.floor(v); };
        const RAMP = " .:-=+*#%@";
        // Shadow and light of the paper, per tone.
        const TONE = { paper: [[70, 128, 100], [236, 252, 244]], rest: [[38, 50, 44], [126, 148, 137]], warn: [[128, 84, 24], [255, 214, 150]] };
        let pointer = null;
        const letters = [];
        // `p`: 0 a flat sheet, 1 the crane. `scan`: where a band of light is (0 to 1), or null. `fly`: 1 letters leave its back
        // (writing, `speed` tokens a second, about one letter each), -1 they fall in (reading), 0 none.
        function drawCrane(canvas, { p, flap, tone, scan, fly, speed }) {
          if (!canvas.clientWidth) return;
          const [x, w, h] = fit(canvas), size = Math.max(6, Math.min(10, w / 82));
          x.font = "600 " + size + "px " + MONO; x.textBaseline = "top";
          const cw = x.measureText("M").width, lh = size * 1.12, S = Math.min(w / 100, h / 60) * 0.98, ox = (w - 100 * S) / 2, oy = (h - 60 * S) / 2 + S, [lo, hi] = TONE[tone];
          const faces = crane(flap).map(([facet, light], i) => {
            const e = Math.max(0, Math.min(1, p * 1.7 - i * 0.055)), q = e * e * (3 - 2 * e), lift = Math.sin(q * Math.PI) * -7;
            const P = facet.map((a, k) => [FLAT[i][k][0] + (a[0] - FLAT[i][k][0]) * q, FLAT[i][k][1] + (a[1] - FLAT[i][k][1]) * q + lift]);
            const xs = P.map((a) => a[0]), ys = P.map((a) => a[1]);
            return { P, light: (0.5 + (i % 4) * 0.09) * (1 - q) + light * q, x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
          });
          for (let r = 0; r * lh < h; r++) for (let c = 0; c * cw < w; c++) {
            const X = (c * cw + cw / 2 - ox) / S, Y = (r * lh + lh / 2 - oy) / S;
            let face = null;
            for (const f of faces) if (X > f.x0 && X < f.x1 && Y > f.y0 && Y < f.y1 && inside(X, Y, f.P)) face = f;
            if (!face) {
              // Its shadow on the table.
              const d = ((X - 50) / (34 + 6 * flap)) ** 2 + ((Y - 55.5) / 3.2) ** 2;
              if (p > 0.4 && d < 1 && (c + r) % 2 === 0) {
                x.fillStyle = "rgba(120, 160, 140, " + (0.5 * (1 - d) * p * (1 - 0.35 * flap)).toFixed(2) + ")";
                x.fillText(d < 0.35 ? ":" : ".", c * cw, r * lh);
              }
              continue;
            }
            let v = face.light + 0.1 * (0.5 - (X + Y) / 150) - (edge(X, Y, face.P) < 0.55 ? 0.3 : 0) + (noise(c, r) - 0.5) * 0.1;
            if (scan != null) v += 0.35 * Math.exp(-((X + Y * 0.6 - scan * 170 + 20) ** 2) / 700);
            if (pointer) v += 0.42 * Math.exp(-((X - (pointer[0] - ox) / S) ** 2 + (Y - (pointer[1] - oy) / S) ** 2) / 130) - 0.08;
            v = Math.max(0.14, Math.min(1, v));
            x.fillStyle = "rgb(" + [0, 1, 2].map((i) => Math.round(lo[i] + (hi[i] - lo[i]) * v)) + ")";
            x.fillText(RAMP[Math.max(1, Math.round(v * 9))], c * cw, r * lh);
          }
          if (!fly) { letters.length = 0; return; }
          if (Math.random() < (fly < 0 ? 0.8 : Math.min(1, speed * 0.06))) letters.push({ x: 42 + Math.random() * 22, y: 35, t: 0, g: "etaoinshrdlucmfw"[Math.floor(Math.random() * 16)], s: Math.random() * 2 - 1 });
          for (const m of letters) {
            m.t += 0.012;
            const k = fly < 0 ? 1 - m.t : m.t;
            x.fillStyle = "rgba(140, 255, 201, " + (0.95 * Math.sin(Math.min(1, m.t) * Math.PI)).toFixed(2) + ")";
            x.fillText(m.g, ox + (m.x + Math.sin(k * 5 + m.s * 3) * 2.5 + m.s * k * 14) * S, oy + (m.y - k * 36) * S);
          }
          for (let i = letters.length; i--;) if (letters[i].t >= 1) letters.splice(i, 1);
        }
        // The small crane beside the name and the state.
        const craneMark = () => crane(0).map(([P, v]) => '<path d="M' + P.map((q) => q.map((n) => n.toFixed(1)).join(" ")).join("L") + 'Z" fill="currentColor" fill-opacity="' + (v * 0.85 + 0.12).toFixed(2) + '"/>').join("");

        // A sheet cut into pieces whose areas are their true sizes, along origami's 22.5-degree creases. A polygon is a list of
        // corners in a 100 by 100 square.
        const areaOf = (P) => { let a = 0; for (let i = 0, j = P.length - 1; i < P.length; j = i++) a += P[j][0] * P[i][1] - P[i][0] * P[j][1]; return Math.abs(a / 2); };
        const around = (P) => P.reduce((n, q, i) => { const r = P[(i + 1) % P.length]; return n + Math.hypot(q[0] - r[0], q[1] - r[1]); }, 0);
        // The part of P on the near side of a line (its normal and distance).
        function half(P, nx, ny, d) {
          const out = [];
          P.forEach((p, i) => {
            const q = P[(i + 1) % P.length], a = p[0] * nx + p[1] * ny - d, b = q[0] * nx + q[1] * ny - d;
            if (a <= 0) out.push(p);
            if (a * b < 0) { const t = a / (a - b); out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]); }
          });
          return out;
        }
        const CREASES = [...Array(16)].map((_, s) => [Math.cos(s * Math.PI / 8), Math.sin(s * Math.PI / 8), s]);
        // Every way to take `share` of P off with one crease, the best shaped first (compact, slanted, four corners or more).
        function cuts(P, share) {
          const A = areaOf(P), out = [];
          for (const [nx, ny, s] of CREASES) {
            const along = P.map((p) => p[0] * nx + p[1] * ny);
            let lo = Math.min(...along), hi = Math.max(...along);
            for (let i = 0; i < 34; i++) { const m = (lo + hi) / 2, h = half(P, nx, ny, m); if ((h.length > 2 ? areaOf(h) : 0) < A * share) lo = m; else hi = m; }
            const a = half(P, nx, ny, lo), b = half(P, -nx, -ny, -lo);
            if (a.length > 2 && b.length > 2) out.push({ a, b, c: around(a) ** 2 / areaOf(a) + around(b) ** 2 / areaOf(b) + (s % 4 === 0 ? 4 : 0) + (a.length === 3 ? 5 : 0) + (b.length === 3 ? 5 : 0) });
          }
          return out.sort((p, q) => p.c - q.c);
        }
        function cutSheet(P, items, rnd) {
          if (items.length === 1) return [{ ...items[0], P }];
          const total = items.reduce((n, i) => n + i.gb, 0), at = [];
          let sum = 0;
          for (let k = 1; k < items.length; k++) { sum += items[k - 1].gb; at.push([Math.abs(sum / total - 0.5) + rnd() * 0.25, k, sum / total]); }
          const [, k, share] = at.sort((a, b) => a[0] - b[0])[0], ways = cuts(P, share), way = ways[Math.min(ways.length - 1, Math.floor(rnd() ** 2 * 4))];
          return [...cutSheet(way.a, items.slice(0, k), rnd), ...cutSheet(way.b, items.slice(k), rnd)];
        }
        // The point deepest inside P, moved to the middle of its line: where a name has the most room.
        function roomIn(P) {
          const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
          let best = [x0, y0, 0];
          for (let i = 1; i < 16; i++) for (let j = 1; j < 16; j++) {
            const x = x0 + (x1 - x0) * i / 16, y = y0 + (y1 - y0) * j / 16;
            if (inside(x, y, P)) { const e = edge(x, y, P); if (e > best[2]) best = [x, y, e]; }
          }
          let l = best[0], r = best[0];
          while (inside(l - 1, best[1], P)) l--;
          while (inside(r + 1, best[1], P)) r++;
          return [(l + r) / 2, best[1], best[2]];
        }
        const amount = (gb) => (gb >= 100 ? Math.round(gb).toLocaleString("en-US") : gb.toFixed(gb < 10 ? 1 : 0)) + " GB";
        const wide = (text, px) => String(text).length * px;
        // Where a piece's name fits inside it on a sheet W pixels wide, or null.
        function spot(P, name, W) {
          const Q = P.map((p) => [p[0] * W / 100, p[1] * W / 100]), [cx, cy] = roomIn(Q);
          for (const [px, small] of [[7.9, false], [6.9, true]]) {
            const w = wide(name, px) / 2 + 5, h = small ? 17 : 19;
            for (const dy of [0, -8, 8, -18, 18, -30, 30]) for (const dx of [0, -10, 10, -22, 22])
              if ([[-w, -h], [w, -h], [w, h], [-w, h], [0, -h], [0, h]].every(([a, b]) => inside(cx + dx + a, cy + dy + b, Q))) return { x: cx + dx, y: cy + dy, w, h, small };
          }
          return null;
        }
        // Of many ways to cut a sheet, the one whose names fit best; a piece too small for its name goes to the lower edge,
        // where the name hangs below. The cut stays the same while the sizes hardly change, so nothing jumps between readings.
        const sheets = {};
        function sheetOf(items, W) {
          const key = Math.round(W / 20) + "|" + items.map((i) => i.key || i.name).sort().join("|"), total = items.reduce((n, i) => n + i.gb, 0), known = sheets[key];
          const near = (by) => known && items.every((i) => Math.abs(i.gb / total - known.sizes[i.key || i.name]) < by);
          const pieces = (n, list) => { let seed = 7 + n * 101; return cutSheet([[0, 0], [100, 0], [100, 100], [0, 100]], list, () => (seed = seed * 16807 % 2147483647) / 2147483647); };
          const fresh = (P) => P.map((f) => ({ ...items.find((i) => (i.key || i.name) === (f.key || f.name)), P: f.P }));
          if (near(0.002)) return fresh(known.F);
          const sizes = Object.fromEntries(items.map((i) => [i.key || i.name, i.gb / total]));
          if (near(0.02)) { const order = known.F.map((f) => items.find((i) => (i.key || i.name) === (f.key || f.name))), F = pieces(known.n, order); sheets[key] = { n: known.n, sizes, F }; return fresh(F); }
          const list = items.slice().sort((a, b) => b.gb - a.gb);
          let best = null;
          for (let n = 0; n < 90; n++) {
            const F = pieces(n, list);
            let c = 0;
            for (const f of F) {
              c += around(f.P) ** 2 / areaOf(f.P) * 0.04 + (f.P.length === 3 ? 1.5 : 0);
              if (!spot(f.P, f.short || f.name, W)) { const low = f.P.filter((p) => p[1] > 99.9); c += low.length > 1 && Math.abs(low[0][0] - low[1][0]) > 4 ? 1.2 : 5; }
            }
            if (!best || c < best.c) best = { c, n, F };
          }
          sheets[key] = { n: best.n, sizes, F: best.F };
          return fresh(best.F);
        }
        // A cut that takes `share` of a piece for a preview: one that reaches the lower edge, where a small piece can hang its name.
        function takeFrom(P, share) {
          const ways = cuts(P, share), low = (c) => { const l = c.a.filter((p) => p[1] > 99.9).map((p) => p[0]); return l.length > 1 && Math.max(...l) - Math.min(...l) > 4; };
          return ways.find((c) => c.a.length > 3 && low(c)) || ways.find((c) => c.a.length > 3) || ways[0] || null;
        }
        // Names set outside, in as few rows as keep them apart and off each other's lines: `t` the text, `x` the wanted centre;
        // sets `l` (left) and `r` (row), and gives the number of rows.
        const outs = {};
        function placeOut(L, W, px) {
          L.sort((a, b) => a.x - b.x);
          for (const l of L) l.w = wide(l.t, px);
          const key = Math.round(W) + L.map((l) => l.t + Math.round(l.x)).join();
          let best = outs[key];
          if (!best) {
            best = { c: 1e9, A: L.map(() => [0, 0]) };
            const rows = Math.min(4, L.length);
            const go = (i, c, A) => {
              if (c >= best.c) return;
              if (i === L.length) { best = { c, A: A.slice() }; return; }
              const l = L[i];
              for (let r = 0; r < rows; r++) for (const f of [0.5, 0, 1, 2]) {
                const a = Math.max(0, Math.min(W - l.w, f === 0.5 ? l.x - l.w / 2 : f === 2 ? l.x : f ? l.x - l.w + 6 : l.x - 6)), z = a + l.w;
                let k = r * 3 + Math.abs(f - 0.5);
                A.forEach(([b, q], j) => {
                  const m = L[j], y = b + m.w;
                  if (q === r && a < y + 12 && b < z + 12) k += 100;
                  if (q < r && l.x > b - 4 && l.x < y + 4) k += 40;
                  if (r < q && m.x > a - 4 && m.x < z + 4) k += 40;
                });
                go(i + 1, c + k, A.concat([[a, r]]));
              }
            };
            go(0, 0, []);
            if (Object.keys(outs).length > 200) for (const k in outs) delete outs[k];
            outs[key] = best;
          }
          L.forEach((l, i) => { [l.l, l.r] = best.A[i]; });
          return Math.max(...L.map((l) => l.r)) + 1;
        }
        // Each kind's texture, in the crane's characters.
        const TEXTURE = { copy: "/", chat: "=", other: ".", add: ":" };
        // A piece folding open about its longest side: `o` from 0 (folded over) to 1 (flat).
        function foldOpen(Q, o) {
          if (o >= 1) return Q;
          let b = 0, k = 0;
          Q.forEach((p, i) => { const q = Q[(i + 1) % Q.length], d = Math.hypot(p[0] - q[0], p[1] - q[1]); if (d > b) { b = d; k = i; } });
          const a = Q[k], c = Q[(k + 1) % Q.length], ux = (c[0] - a[0]) / b, uy = (c[1] - a[1]) / b;
          return Q.map((p) => { const d = (p[0] - a[0]) * -uy + (p[1] - a[1]) * ux; return [p[0] + uy * d * (1 - o), p[1] - ux * d * (1 - o)]; });
        }
        // Paints the pieces F ({ P, name, short, gb, kind, fill, dark }) on a `.sheet` box: canvas, `.labs` for the names.
        // look(f): "" plain, "on" lit, "off" dimmed, "gone" (to be removed), "new" (to be written); turn(i, look): how far a
        // piece is open. Gives the rows of names below the sheet and whether a piece still moves.
        function paintSheet(box, F, look = () => "", turn = () => 1) {
          const canvas = box.querySelector("canvas"), labs = box.querySelector(".labs"), W = box.clientWidth;
          if (!canvas || !labs || !W) return null;
          canvas.style.height = W + "px";
          const [x] = fit(canvas), cw = 6.2, lh = 9, low = [];
          let moving = false, html = "", lines = "";
          x.font = "600 9px " + MONO; x.textBaseline = "top";
          const shape = (Q) => { x.beginPath(); Q.forEach((p, i) => i ? x.lineTo(...p) : x.moveTo(...p)); x.closePath(); };
          const texture = (Q, glyph, colour, sx, sy, keep) => {
            x.save(); shape(Q); x.clip(); x.fillStyle = colour;
            const xs = Q.map((p) => p[0]), ys = Q.map((p) => p[1]), x1 = Math.max(...xs), y1 = Math.max(...ys);
            for (let r = Math.floor(Math.min(...ys) / lh); r * lh < y1; r++) if (r % sy === 0) for (let c = Math.floor(Math.min(...xs) / cw); c * cw < x1; c++)
              if (c % sx === 0 && !(keep && Math.abs(c * cw + 3 - keep.x) < keep.w + 5 && Math.abs(r * lh + 5 - keep.y) < keep.h + 3)) x.fillText(glyph, c * cw, r * lh);
            x.restore();
          };
          F.forEach((f, i) => {
            const Q = f.P.map((p) => [p[0] * W / 100, p[1] * W / 100]), k = look(f), dim = k === "off", o = turn(i, k);
            if (o > 0 && (o < 1 || k === "gone")) moving = true;
            const blank = f.kind === "free" || k === "gone", name = k === "gone" ? "Free again" : f.short || f.name, at = spot(f.P, name, W);
            x.save(); x.globalAlpha = dim ? 0.3 : 1;
            if (blank || o < 1) { texture(Q, ".", "#3d5247", 3, 2, blank ? at : null); shape(Q); x.setLineDash([4, 5]); x.strokeStyle = "#5d7568"; x.lineWidth = 1; x.stroke(); x.setLineDash([]); }
            if (f.kind !== "free" && o > 0) {
              const E = foldOpen(Q, o), xs = E.map((p) => p[0]), ys = E.map((p) => p[1]);
              shape(E); x.fillStyle = k === "on" || k === "new" ? PAPER.lit : f.fill; x.fill();
              const light = x.createLinearGradient(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys));
              light.addColorStop(0, "rgba(255, 255, 255, .2)"); light.addColorStop(0.5, "rgba(255, 255, 255, 0)"); light.addColorStop(1, "rgba(0, 0, 0, " + (0.24 + 0.4 * (1 - o)) + ")");
              x.fillStyle = light; x.fill();
              if (TEXTURE[f.kind]) texture(E, TEXTURE[f.kind], f.dark ? "rgba(3, 18, 10, .42)" : "rgba(157, 179, 167, .3)", 1, 1, at);
              shape(E); x.lineWidth = 2; x.strokeStyle = "#060807"; x.stroke();
              x.lineWidth = 0.7; x.strokeStyle = "rgba(255, 255, 255, .3)"; x.beginPath(); x.moveTo(...E[0]); E.slice(1, 3).forEach((p) => x.lineTo(...p)); x.stroke();
            }
            x.restore();
            if (o < 1 && k !== "gone") return;
            const ink = !blank && !dim && (f.dark || k === "on" || k === "new") ? PAPER.dark : PAPER.ink;
            if (at) html += '<div class="lab' + (at.small ? " s" : "") + '" style="left:' + at.x / W * 100 + "%;top:" + at.y + "px;color:" + ink + ";opacity:" + (dim ? 0.62 : 1) + '"><b>' + esc(name) + "</b>" + amount(f.gb) + "</div>";
            else {
              const foot = Q.filter((p) => p[1] > W - 0.5).map((p) => p[0]), [rx, ry] = roomIn(Q);
              low.push({ t: name + " " + amount(f.gb), h: "<b>" + esc(name) + "</b> " + amount(f.gb), x: foot.length > 1 ? (Math.min(...foot) + Math.max(...foot)) / 2 : rx, x0: rx, y: ry, foot: foot.length > 1, dim });
            }
          });
          const rows = low.length ? placeOut(low, W, 7.2) : 0;
          for (const o of low) {
            const ty = W + 16 + o.r * 20, tx = Math.max(o.l + 3, Math.min(o.l + o.w - 3, o.x)), hx = o.foot ? o.x : o.x0, hy = o.foot ? Math.max(o.y, W - 16) : o.y, path = "M" + hx + " " + hy + "L" + hx + " " + (W + 5) + "L" + tx + " " + (ty - 1);
            lines += '<path d="' + path + '" fill="none" stroke="#060807" stroke-width="4"/><path d="' + path + '" fill="none" stroke="' + PAPER.ink + '" stroke-opacity="' + (o.dim ? 0.4 : 0.9) + '"/><circle cx="' + hx + '" cy="' + hy + '" r="3" fill="' + PAPER.ink + '" fill-opacity="' + (o.dim ? 0.4 : 1) + '" stroke="#060807"/>';
            html += '<div class="call" style="left:' + o.l + "px;top:" + ty + "px;opacity:" + (o.dim ? 0.6 : 1) + '">' + o.h + "</div>";
          }
          labs.innerHTML = (lines ? '<svg class="lead" aria-hidden="true">' + lines + "</svg>" : "") + html;
          return { rows, moving };
        }
        const sheetBox = (label, cls = "") => '<canvas class="' + cls + '" role="img" aria-label="' + esc(label) + '"></canvas><div class="lamp" aria-hidden="true"></div><div class="labs" aria-hidden="true"></div>';
        // The pointer is a lamp over a sheet.
        document.addEventListener("pointermove", (event) => {
          const box = event.target.closest && event.target.closest(".sheet");
          if (!box) return;
          const at = box.getBoundingClientRect();
          box.style.setProperty("--x", event.clientX - at.left + "px"); box.style.setProperty("--y", event.clientY - at.top + "px");
        });

        // A folded strip: parts [name, amount, paper, ink], each as wide as its amount. A part too thin for its name has it
        // underneath, on a small line (`trim`, once the strip is on the page).
        function strip(parts, label = "") {
          const shown = parts.filter((p) => p[1] > 0);
          return '<div class="strip-box" role="img" aria-label="' + esc((label ? label + ": " : "") + shown.map((p) => p[0]).join(", ")) + '"><div class="strip" aria-hidden="true">' +
            shown.map(([name, value, paper, ink]) => '<div data-t="' + esc(name) + '" style="flex:' + value + " 1 0;background:" + paper + ";color:" + (ink || PAPER.dark) + '"><span>' + esc(name) + "</span></div>").join("") + '</div><div class="out" aria-hidden="true"></div></div>';
        }
        function trim(root) {
          for (const box of root.querySelectorAll(".strip-box")) {
            const W = box.clientWidth, out = box.querySelector(".out"), L = [];
            if (!W) continue;
            for (const part of box.querySelectorAll("[data-t]")) {
              const name = part.firstChild; name.hidden = false;
              if (name.scrollWidth + 14 > part.clientWidth) { name.hidden = true; L.push({ t: part.dataset.t, x: part.offsetLeft + part.offsetWidth / 2 }); }
            }
            const rows = L.length ? placeOut(L, W, 7.8) : 0;
            out.className = "out" + (rows ? " has" : ""); out.style.height = rows ? rows * 18 + 12 + "px" : "";
            out.innerHTML = L.map((l) => '<i style="left:' + l.x + "px;height:" + (14 + l.r * 18) + 'px"></i><span style="left:' + l.l + "px;top:" + (9 + l.r * 18) + 'px">' + esc(l.t) + "</span>").join("");
          }
        }

        // The replies of a day as points of light on thin stems: the faster, the higher and the brighter; very slow ones are
        // hollow, untimed ones a mark on the line. Time runs along, with quiet hours folded away. `rows`: { at (minute of the
        // day), clock, tps, written, usual }, oldest first; `runs`: [first, last, usual, name] stretches with one usual speed.
        const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
        const heat = (q) => q < 0.4 ? mix([98, 118, 107], [166, 205, 186], q / 0.4) : q < 0.75 ? mix([166, 205, 186], [140, 255, 201], (q - 0.4) / 0.35) : mix([140, 255, 201], [238, 255, 247], Math.min(1, (q - 0.75) / 0.25));
        function dotsLayout(rows, runs) {
          const at = [], gaps = [], starts = rows.length ? [0] : [];
          let u = 0;
          rows.forEach((r, i) => {
            if (i) { if (r.at - rows[i - 1].at > 25) { gaps.push(u + 1.35); u += 2.7; starts.push(i); } else u += 1; }
            at.push(u);
          });
          const fastest = Math.max(1, ...rows.map((r) => r.tps || 0), ...runs.map((r) => (r[2] || 0) * 1.1)), step = [0.5, 1, 2, 4, 5, 10, 20, 50, 100].find((n) => fastest / n <= 4) || 200;
          return { rows, runs, at, gaps, starts, units: u, step, top: Math.max(step * Math.ceil(fastest / step), fastest * 1.08) };
        }
        const dotsWidth = (d) => 150 + d.units * 9;
        function drawDots(canvas, d, { pick, hover, age }) {
          if (!canvas.clientWidth || !d.rows.length) return null;
          const [x, W, H] = fit(canvas), L = 58, R = 14, B = H - 58, T = 50, box = canvas.parentNode, from = box ? box.scrollLeft || 0 : 0, seen = Math.min(W, box && box.clientWidth || W);
          const X = (i) => L + 22 + (W - L - R - 44) * d.at[i] / (d.units || 1) + (d.units ? 0 : (W - L - R - 44) / 2), Y = (s) => B - (B - T) * Math.min(d.top, s) / d.top, XU = (u) => L + 22 + (W - L - R - 44) * u / (d.units || 1);
          const marks = []; for (let v = 0; v <= d.top; v += d.step) marks.push(v);
          x.font = "13px system-ui, -apple-system, sans-serif"; x.textBaseline = "middle";
          const text = (s, a, b, align = "left", colour = "#9db3a7") => { x.fillStyle = colour; x.textAlign = align; x.fillText(s, a, b); };
          for (const v of marks) { x.strokeStyle = v ? "#17201b" : "#4a5d53"; x.beginPath(); x.moveTo(L, Y(v) + 0.5); x.lineTo(W - R, Y(v) + 0.5); x.stroke(); }
          for (const g of d.gaps) {
            const gx = XU(g); x.fillStyle = "#060807"; x.fillRect(gx - 7, B - 6, 14, 12);
            x.strokeStyle = "#7c9488"; x.beginPath(); x.moveTo(gx - 7, B); x.lineTo(gx - 3, B - 6); x.lineTo(gx + 3, B + 6); x.lineTo(gx + 7, B); x.stroke();
          }
          // The first and last time of each busy stretch, where they have room.
          let free = -1e9;
          const time = (i, need) => { const a = X(i); if (a - 20 < free || need && a - need < 60) return; text(d.rows[i].clock, a, B + 17, "center"); free = a + 26; };
          d.starts.forEach((s, k) => { const e = (d.starts[k + 1] || d.rows.length) - 1; time(s, 0); if (e > s && X(e) - X(s) > 90 && (k + 1 >= d.starts.length || X(d.starts[k + 1]) - X(e) > 46)) time(e, X(s)); });
          text(d.gaps.length ? "Time of day, quiet hours folded away" : "Time of day", from + L + (seen - L - R) / 2, B + 42, "center");
          // Each stretch's usual speed: a dashed line, named once per speed where no dot is in the way.
          const spots = d.rows.map((r, i) => [X(i), r.tps ? Y(r.tps) : B]), named = [], boxes = [];
          for (const [a, b, usual, name] of d.runs) {
            if (!usual) continue;
            const yy = Y(usual), x0 = X(a) - 16;
            x.setLineDash([2, 6]); x.strokeStyle = "#5d7568"; x.beginPath(); x.moveTo(x0, yy); x.lineTo(X(b) + 16, yy); x.stroke(); x.setLineDash([]);
            if (named.includes(name)) continue;
            const label = "Usual for " + name + ", " + usual.toFixed(1), w = wide(label, 6.6), left = Math.max(from + L + 4, Math.min(W - R - w, x0));
            if (X(b) + 16 < from + L) continue;
            const clear = (y) => !spots.some(([px, py]) => px > left - 10 && px < left + w + 10 && Math.abs(py - y) < 17) && !boxes.some(([l, r, q]) => l < left + w + 12 && r > left - 12 && Math.abs(q - y) < 18);
            const y = [yy - 13, yy - 26, yy - 40, T - 14, T - 2, T + 14, yy + 14, yy - 60].find((q) => q > T - 18 && q < B - 12 && clear(q));
            if (y == null) continue;
            named.push(name); boxes.push([left, left + w, y]); text(label, left, y, "left", PAPER.ink);
            if (Math.abs(y - yy) > 16) { x.strokeStyle = "#4a5d53"; x.beginPath(); x.moveTo(left + 4, y + (y < yy ? 10 : -10)); x.lineTo(left + 4, yy); x.stroke(); }
          }
          const base = x.globalCompositeOperation, dots = d.rows.map((r, i) => {
            const k = ease((age - i * Math.min(0.018, 1 / d.rows.length)) / 0.7), q = Math.min(1, (r.tps || 0) / (d.top * 0.93));
            return { r, q, k, px: X(i), size: 2.4 + Math.min(3.4, Math.sqrt(r.written || 0) * 0.048), y: Math.min(B - 5, B - (B - Y(r.tps || 0)) * k), on: i === pick || i === hover };
          });
          x.globalCompositeOperation = "lighter";
          for (const { r, q, k, px, size, y, on } of dots) {
            if (!r.tps || q < 0.2) continue;
            const l = q * q * k * (on ? 1.5 : 1), c = heat(Math.min(q, 0.78)), tint = (a) => "rgba(" + c + ", " + Math.min(1, a).toFixed(3) + ")";
            for (const [w, a] of [[18, 0.035], [8, 0.06], [1, 0.5]]) {
              const g = x.createLinearGradient(0, y, 0, B); g.addColorStop(0, tint(a * l + (w === 1 ? 0.12 : 0))); g.addColorStop(1, tint(0));
              x.fillStyle = g; x.fillRect(px - w / 2, y, w, B - y);
            }
            const far = size + 4 + 24 * q * q, g = x.createRadialGradient(px, y, size * 0.6, px, y, far);
            g.addColorStop(0, tint(0.5 * l)); g.addColorStop(0.35, tint(0.15 * l)); g.addColorStop(1, tint(0));
            x.fillStyle = g; x.beginPath(); x.arc(px, y, far, 0, 7); x.fill();
          }
          x.globalCompositeOperation = base;
          dots.forEach(({ r, q, px, size, y }, i) => {
            const c = heat(q);
            if (!r.tps) { x.fillStyle = "#7c9488"; x.fillRect(px - 1, B - 7, 2, 7); y = B - 6; }
            else {
              x.beginPath(); x.arc(px, y, size, 0, 7);
              if (q < 0.2) { x.strokeStyle = "rgb(" + c + ")"; x.lineWidth = 1.3; x.stroke(); } else { x.fillStyle = "rgb(" + mix(c, [255, 255, 255], 0.75 * q * q) + ")"; x.fill(); }
            }
            if (i === pick || i === hover) { x.strokeStyle = i === pick ? "#fff" : "#7c9488"; x.lineWidth = 1.2; x.beginPath(); x.arc(px, y, size + 5, 0, 7); x.stroke(); }
            x.lineWidth = 1;
          });
          // The speed scale stays in view while a long day scrolls under it.
          x.fillStyle = "#060807"; x.fillRect(from, T - 12, L - 3, B - T + 24); if (from > 0) x.fillRect(from, 0, 112, 24);
          text("Tokens a second", from, 10);
          for (const v of marks) text(String(v), from + L - 14, Y(v), "right");
          return { at: (px, py) => { let best = -1, far = 900; spots.forEach(([a, b], i) => { const v = (a - px) ** 2 + (b - py) ** 2; if (v < far) { far = v; best = i; } }); return best; } };
        }
        """#
}
