---
name: Origami dashboard
description: The page the Origami binary serves. Paper folded out of the dark - one crane, cut sheets, folded strips and points of light.
colors:
  bg: "#060807"
  panel: "#0e1411"
  line: "#1f2a25"
  line-2: "#38483f"
  edge: "#4a5d53"
  ink: "#d8efe3"
  ink-2: "#9db3a7"
  dim: "#82978b"
  sig: "#8cffc9"
  on-sig: "#03120a"
  amber: "#ffb84d"
  bad: "#ff8d7a"
  paper-pale: "#bfdccd"
  paper-mid: "#94b5a4"
  paper-deep: "#6f9482"
  paper-dusk: "#4d6b5c"
  paper-shade: "#25332c"
typography:
  display: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontWeight: 600, letterSpacing: "-0.022em" }
  h1: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "clamp(30px, 3.6vw, 46px)", fontWeight: 600, lineHeight: 1.08 }
  h2: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "20px", fontWeight: 600 }
  body: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "16px", fontWeight: 400, lineHeight: 1.5 }
  note: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "14px", fontWeight: 400 }
  code: { fontFamily: "ui-monospace, 'SF Mono', Menlo, monospace", fontSize: "14px", fontWeight: 400 }
rounded:
  none: "0px"
components:
  button: { backgroundColor: "transparent", textColor: "{colors.ink}", rounded: "{rounded.none}", padding: "10px 18px" }
  button-primary: { backgroundColor: "{colors.sig}", textColor: "{colors.on-sig}", rounded: "{rounded.none}", padding: "10px 18px" }
  button-small: { backgroundColor: "transparent", textColor: "{colors.ink}", rounded: "{rounded.none}", padding: "7px 13px" }
---

# Design System: Origami dashboard

The page lives in `Sources/OrigamiEngine/Serving/`: `DashboardPage.swift` (HTML), `DashboardStyles.swift` (all CSS,
tokens on `:root`), `DashboardPaper.swift` (the drawings, which know nothing about Origami) and `DashboardScript.swift` (what
is shown and done). The frontmatter above is the normative token set; the prose says where each piece goes.

## Overview

**Creative North Star: "Paper folded out of the dark"**

One pale paper, one light, a dark room. Everything Origami does is shown by one of four forms, and each means one thing:

| Form | Means | Where |
|---|---|---|
| The crane | the state | large on Now, small at the top of every page |
| A sheet cut into pieces | space | a drive (Models), Origami's memory (Now, unfolded) |
| A folded strip | time, a share, or a choice | a reply's time, where reads came from, every setting with steps |
| A point of light | one reply | the day on Now |

Anybody should understand a page without knowing the words. There are no cards, no tiles and no boxes: pages are laid out with
air and hairlines, and what holds something is a fold.

## The forms

- **The crane** is drawn in characters on a canvas, with a soft shadow and a light that follows the pointer. Ready: open and
  still. Reading: letters fall into it. Writing: a letter rises for each token. Loading: it folds up from a flat sheet.
  Resting: a flat sheet. Something wrong: amber.
- **The sheet.** Areas are true to size, and the drives share one scale. Creases run at 22.5 degree steps, as in a real crease pattern. Every
  piece shows its name: inside, or beside it with a line when it is too small. The chosen piece takes the light.
- **The strip.** Parts are as wide as their amounts. A part too thin for its label has it underneath with a line. As
  a choice, the chosen fold is lit and the arrow keys move it.
- **The point of light** stands on a thin stem. Higher and brighter is faster, larger is longer, a hollow ring is far slower than
  usual. It rises once when the page opens, then stays still. No orbits, sparks or small cranes.

## Colors

- **Paper** in five shades (`paper-*`): what is drawn. A shade is never a state.
- **Light** (`sig`): what is alive or chosen, the primary button, focus. Text on it is `on-sig`.
- **Amber**: something is wrong or cannot be undone. Never for work in progress. `bad` is for the words of a failure.
- **Ink**, **Ink 2**, **Dim**: headings and values, sentences, and what is at rest.

A state is always said in words too, never by colour alone.

## Typography

The system sans for everything a person reads; monospace only for what is copied or typed (addresses, paths, commands).
Sentence case everywhere: no capitals, no letter-spaced labels. Tokens a second is the one very large figure on the page. Numbers use
tabular figures.

## Layout

One column of at most 1320px, 40px at the sides, with the name, the four pages and the small crane at the top. Now is centred: the crane,
the figure, one sentence, the actions; then one reply's figures and the day. Models has the sheets at the left (they stay in sight)
and the list at the right. On a phone everything is one column and the four pages are a bar at the bottom.

Hover never moves the layout and never holds something that cannot be reached otherwise.

## Motion

Motion says that something changed: the crane folds, a digit turns over, pieces unfold, points rise once. It eases out and ends;
only the crane moves on its own, and only while Origami works or is ready. With `prefers-reduced-motion` everything stands
still and says the same.

## Words

- Everyday words first: "How long may it think?", not "reasoning effort"; the setting's own name shows where one types it.
- One name for each state and each thing, on every page.
- **Warn only of the extraordinary**, with what to do. What explains the speed waits under **Unfold**.
- **A figure is current or it is gone.** The last reply's speed is dimmed and says its age, for one hour.

## Do and don't

- **Do** keep the page dark only, with system fonts, and nothing loaded from outside the binary: the Content-Security-Policy
  allows the one inline script by its hash.
- **Do** say next to a disabled control why it is, since a tooltip never shows on touch.
- **Do** keep element ids: `Tests/dashboard-checks.mjs` finds elements by id.
- **Don't** add a fifth form, a card, a tile, a gauge or a glow for decoration.
- **Don't** give a form a second meaning.
