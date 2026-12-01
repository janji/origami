---
name: Origami dashboard
description: The page the Origami binary serves. A dark HUD console - the machine in a left rail, drawn measurements in chamfered panels at the right.
colors:
  bg: "#060807"
  rail: "#090d0b"
  panel: "#0b100e"
  panel-2: "#111814"
  line: "#1b2520"
  line-2: "#2e3d35"
  track: "#151d19"
  ink: "#d8efe3"
  ink-2: "#93a99d"
  dim: "#70857a"
  sig: "#8cffc9"
  sig-hover: "#c2ffe3"
  sig-ink: "#03120a"
  amber: "#ffb84d"
  bad: "#ff6a5c"
  bad-ink: "#1a0503"
typography:
  display: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "40px", fontWeight: 600, lineHeight: 1, letterSpacing: "-0.03em" }
  figure-lg: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "22px", fontWeight: 600 }
  figure: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "18px", fontWeight: 600, letterSpacing: "-0.01em" }
  headline: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "17px", fontWeight: 600 }
  title: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "11px", fontWeight: 600, letterSpacing: "0.16em" }
  plate: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "12px", fontWeight: 700, letterSpacing: "0.2em" }
  label: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "11px", fontWeight: 500, letterSpacing: "0.12em" }
  field: { fontFamily: "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, monospace", fontSize: "13px", fontWeight: 400 }
  body: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "14px", fontWeight: 400, lineHeight: 1.5 }
  note: { fontFamily: "system-ui, -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif", fontSize: "13px", fontWeight: 400 }
rounded:
  none: "0px"
spacing:
  hairline: "2px"
  xs: "6px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  panel: "20px"
  gutter: "36px"
components:
  button: { backgroundColor: "transparent", textColor: "{colors.ink}", typography: "{typography.label}", rounded: "{rounded.none}", padding: "8px 13px" }
  button-hover: { backgroundColor: "rgba(140, 255, 201, 0.07)", textColor: "{colors.sig}" }
  button-disabled: { backgroundColor: "transparent", textColor: "{colors.dim}" }
  button-primary: { backgroundColor: "{colors.sig}", textColor: "{colors.sig-ink}", typography: "{typography.label}", rounded: "{rounded.none}", padding: "11px 18px" }
  button-primary-hover: { backgroundColor: "{colors.sig-hover}", textColor: "{colors.sig-ink}" }
  button-busy: { backgroundColor: "transparent", textColor: "{colors.amber}" }
  state-plate: { backgroundColor: "{colors.panel-2}", textColor: "{colors.ink-2}", typography: "{typography.plate}", height: "34px", padding: "0 14px" }
  state-plate-ready: { backgroundColor: "{colors.sig}", textColor: "{colors.sig-ink}" }
  state-plate-failed: { backgroundColor: "{colors.bad}", textColor: "{colors.bad-ink}" }
  view-tab: { backgroundColor: "transparent", textColor: "{colors.ink-2}", typography: "{typography.label}", height: "40px", padding: "0 12px" }
  view-tab-current: { backgroundColor: "{colors.panel-2}", textColor: "{colors.ink}" }
  panel: { backgroundColor: "{colors.panel}", rounded: "{rounded.none}", padding: "18px 20px 20px" }
  field: { backgroundColor: "{colors.panel}", textColor: "{colors.ink}", typography: "{typography.field}", rounded: "{rounded.none}", padding: "8px 34px 8px 11px" }
  explain-button: { backgroundColor: "transparent", textColor: "{colors.sig}", size: "20px" }
  explain-button-open: { backgroundColor: "{colors.sig}", textColor: "{colors.sig-ink}" }
  badge: { backgroundColor: "transparent", textColor: "{colors.ink-2}", padding: "3px 7px" }
  badge-differs: { backgroundColor: "transparent", textColor: "{colors.amber}" }
---

# Design System: Origami dashboard

The page lives in `Sources/OrigamiEngine/Serving/`: `DashboardPage.swift` (HTML), `DashboardStyles.swift` (all CSS,
tokens on `:root`) and `DashboardScript.swift` (the canvas drawings). The frontmatter above is the normative token
set; the prose says where each piece goes.

## Overview

**Creative North Star: "The machine beside the work"**

A HUD console, dark only. The left rail is the machine: the wordmark, the crane drawn in characters as the live state,
the state plate on the crane's lower edge, the live line, the model menu with its badges, the one Start/Stop action and
the four views. It stays in sight on every view. The right side is chamfered panels of drawn measurements: pixel digits
for the speed, LABEL ....... VALUE leader rows for figures, bars of parts, a field of dots for expert reads, a histogram
of the last replies on a fine grid.

Pale phosphor ink on near-black, with faint scanlines over everything and a soft glow on what is lit. Words are few:
what can be drawn is drawn, and explanations open only when asked for.

**Key Characteristics:**
- Left rail of 296px on wide screens; a top band with a pinned state plate and Start/Stop, and a bottom tab bar, on a phone.
- Panels with the top-left and bottom-right corners cut (12px), a hairline frame, the top-left edge brighter.
- Monospace capitals for labels, values and buttons; the system sans for sentences.
- Three signal colours with fixed meanings: mint is live and the primary action, amber is work and what waits for you, red is failure.
- Every state also differs by shape or pattern, never by colour alone.

## Colors

A near-black green-grey ground, pale green-white ink, and three signal colours that each mean one thing.

### Primary
- **Phosphor Mint** (`sig`): live and ready. The ready state plate, the primary button, slider fills and thumbs, a dial's value, focus rings, the open `?` button, "+"/"−" on folded sections, the current view's icon. Text on mint is **Mint Ink** (`sig-ink`). **Mint Light** (`sig-hover`) is the primary button under the pointer.

### Secondary
- **Work Amber** (`amber`): something under way or waiting for you. Busy buttons, the working state plate, job progress, the prompt-read bar, notices, the save bar's edge, a setting that changes replies ("replies differ" badge, a dial's value), the amber diamond on a Health tile.

### Tertiary
- **Failure Red** (`bad`): failed. The failed state plate and crane, a failed button with its "×", a failed job or notice, the confirm button of a dialog that cannot be undone, remove actions under the pointer. Text on red is **Red Ink** (`bad-ink`).

### Neutral
- **Ground** (`bg`): the page. **Rail** (`rail`): the left rail and the phone's top and bottom bars. **Panel** (`panel`) and **Panel 2** (`panel-2`): panel fills; Panel 2 for the state plate at rest, the current view, toasts and inline code.
- **Line** (`line`): dividers and table rules. **Line 2** (`line-2`): panel frames, button and field borders, dotted leaders. **Track** (`track`): the empty part of a bar or slider.
- **Ink** (`ink`): values and headings. **Ink 2** (`ink-2`): sentences, labels, legends. **Dim** (`dim`): table heads, disabled controls, the stopped crane.

### Named Rules
**The One Meaning Rule.** Mint, amber and red each mean one thing everywhere: live, work, failure. A colour is never used for decoration.

**The Shape Too Rule.** Every state differs by shape or pattern as well as colour: the ready mark is a filled square, working a turning ring, loading a hollow square, failed a ringed square; bar parts are lit, hatched, plain, dotted, red or outlined.

## Typography

**Label/Value Font:** `ui-monospace` (SF Mono, Menlo)
**Sentence Font:** `system-ui` (SF Pro)

**Character:** A console's monospace capitals for everything that names or measures; a quiet system sans for anything read as a sentence. System fonts only: the page makes no outside requests.

### Hierarchy
- **Display** (600, 40px, tight): the speed as text. On screen it is drawn as 84px pixel digits in SVG with a glow; the text stays for screen readers and as the fallback.
- **Figure large** (600, 22px): a job's percentage, the first-run step numbers.
- **Figure** (600, 18px): leader-row values and dial values.
- **Headline** (600, 17px sans): dialog titles; notices use 15px.
- **Title** (600, 11px, 0.16em, capitals): panel and section names, followed by a dotted leader.
- **Plate** (700, 12px, 0.2em, capitals): the state plate. The wordmark is 600 13px at 0.42em.
- **Label** (500, 11px, 0.12em, capitals): buttons, field labels, table heads, leader-row names, view names.
- **Field** (13px mono): menus; text inputs are 14px mono.
- **Body** (400, 14px/1.5 sans): sentences, Health tiles, tables. Line length at most 78ch in notices.
- **Note** (400, 13px sans): hints, reasons a control is held back, captions; 12.5px for legends.

Numbers use tabular figures everywhere.

### Named Rules
**The Two Voices Rule.** Monospace names and measures; sans explains. A sentence is never set in monospace capitals, and a value is never set in the sans.

## Layout

Two columns on wide screens: the rail (296px, sticky, full height) and the work (at most 1220px, 36px side padding,
20px between panels). The speed panel splits 5:8 between digits with leader rows and the histogram; below it three
instruments in a row (auto-fit, at least 280px each); Health as tiles (auto-fit, at least 260px); then tables.

- Below 1100px: the speed panel and the Setup dials stack to one column.
- Below 900px: the rail becomes a band above the work (crane at 130px beside the model); the state plate and Start/Stop pin to a 54px top bar; the four views become a bottom tab bar with icons over words; side padding 16px.
- Phone and home-screen use respect the safe-area insets on all four sides. Touch targets grow to 32-36px under a coarse pointer.

**The Still Layout Rule.** Nothing moves the layout on hover or focus. Hover changes colour, border and glow only; explanations open with a `?` button or a "+" disclosure, never on hover, so they work on touch too.

## Elevation & Depth

Flat panels on a flat ground; depth comes from light, not lift. Lit things glow (mint glow `0 0 12px` at half strength on the ready plate, primary button, slider thumbs, chosen checkboxes and dial values; a soft ink glow on the wordmark, pixel digits and current view). A fixed scanline layer sits over the whole page. Only dialogs and toasts cast a dark drop shadow, paired with a faint coloured halo in their signal colour.

**The Glow Is State Rule.** A glow marks something live or lit (mint), working (amber) or failed (red). Nothing glows for decoration, and nothing rises on hover.

## Shapes

Square corners everywhere (radius 0). The signature silhouette is the chamfer: panels, Health tiles and dials cut 12px off the top-left and bottom-right corners, with a hairline frame whose top-left edge and corner diagonal are brighter; a panel's state recolours that edge (amber running, mint done, red failed). The state plate and the view buttons are slanted on the right edge (12px and 10px). Circles appear only as dots: the expert-reads field, radio buttons, legend keys for dots, and the turning-ring spinner. Disabled controls take a dashed border.

## Components

### Buttons
- **Shape:** a hairline box, square corners, monospace capitals.
- **Default:** transparent with a Line 2 border; under the pointer the text and border turn mint over a faint mint wash with a soft glow beneath. Hover applies only where a pointer can hover.
- **Primary:** a filled mint plate with mint ink, bold, glowing; Mint Light under the pointer. Start on the rail is the primary when it starts.
- **Busy:** amber text and border over a drifting amber hatch, and the button names what it is doing ("Deleting…").
- **Failed:** red with a leading "×". **Waiting for you:** amber border and halo. **Disabled:** dashed, dim, the not-allowed cursor, and its reason written beside it.
- **Remove actions:** turn red under the pointer.

### State plate
The rail's statement of what Origami is doing, on the crane's lower edge: a slanted plate with a square mark and the state name in plate type. Ready is the filled, glowing mint plate; working, loading and stopping are amber over a drifting hatch; failed is a filled red plate. On a phone it is pinned top left.

### Panels (HUD frames)
Chamfered, hairline-framed, Panel fill with a faint ink wash at the top, 18px 20px 20px padding (16px on a phone). The head is a monospace title, a dotted leader, and the panel's own figure at the right. Sections outside a panel use a small square, the title and a hairline.

### Leader rows
Figures as LABEL ....... VALUE: a label in label type, a dotted leader in Line 2, a value in figure type with its unit small in Ink 2. Bar legends use the same leader with a key square (or dot) in the part's pattern.

### Fields
Panel fill, Line 2 hairline, square corners, monospace. Focus turns the border mint with a mint ring and glow; invalid is red; disabled is dashed. Sliders are a 4px track filled mint with a 12 by 22px mint thumb that brightens, never grows, under the pointer. Checkboxes and radios fill mint when chosen.

### Navigation
Four views (Now, Setup, Models, Connect): an outline icon and a word in label type. The current view is a lit plate (Panel 2, ink with glow, mint icon); an amber count may sit at the right. On a phone they become the bottom tab bar.

### Explain button (`?`)
A 20px square with a mint `?`; open, it fills mint. It opens a dial's or a Health tile's explanation in place. Folded sections open the same way with a mint "+" that becomes "−".

### Notices, toasts and dialogs
Notices are chamfered frames with an amber edge (red when failed) and a sans title. Toasts sit top right: a mint square when done (fades), an amber turning ring while working (stays), a ringed red square when failed (stays until dismissed). Dialogs are Panel boxes with a brighter top edge, rising 8px as they open; a dialog that cannot be undone has a red top edge and a red confirm button.

### The crane
The paper crane drawn in characters on a canvas inside a chamfered frame; it is the mark and the live state. Bright and slowly breathing when ready, lit by a moving amber band while working, scanned in while loading, dim when stopped, red when failed. The frame's bright edge takes the state's colour.

## Do's and Don'ts

### Do:
- **Do** keep the page dark only, with `color-scheme: dark`.
- **Do** use system fonts only: `ui-monospace` for labels, values and buttons; `system-ui` for sentences.
- **Do** keep every new colour inside the tokens above and give it one of the three signal meanings or a neutral role.
- **Do** draw a measurement (bar, dots, histogram, leader row) before writing a sentence about it.
- **Do** give every disabled control its reason beside it, since a tooltip never shows on touch.
- **Do** keep state transitions at 150-200ms ease-out, and put every repeating animation (breathing, drift, turning rings) behind `prefers-reduced-motion: no-preference`.
- **Do** keep existing element ids: `Tests/dashboard-checks.mjs` finds elements by id.

### Don't:
- **Don't** load anything from outside the binary: no web fonts, images, scripts or styles from elsewhere. The Content-Security-Policy allows only the one inline script by its hash.
- **Don't** move the layout on hover or focus, and don't open explanations on hover; use a `?` button or a disclosure.
- **Don't** round corners on panels, buttons or fields; corners are square or cut.
- **Don't** show a state by colour alone.
- **Don't** add a light theme.
