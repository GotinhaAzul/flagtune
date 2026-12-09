# Work: documents, designs, PDFs and spreadsheets

Work is a local workspace for DOCX documents, designs, PDFs and XLSX workbooks. Up to four files can stay open at once.

1. Open **Work** and choose a work folder. The folder home lists its files by kind; open one, or make a new one with **New design**, **New document** or **New spreadsheet**. A new file is written into the folder right away (Work asks for write access first and never replaces an existing file). Without folder write access, a new file can only be downloaded. Work does not load a model or read document contents from the folder just to list filenames.
2. Open the **Chat** tab to ask a question. Mention one or more files from the folder
   by name, for example `Compare @results with @planning2027`. Type `@`
   to search by approximate filename, even for a file that isn't open yet. Enter picks a match without sending the message. For a large
   PDF, use `@results:page` to attach the current page (page one for an
   unopened PDF). For XLSX, `:page` attaches the active sheet (the first sheet if unopened). Nothing is silently truncated.
3. Or select text on the page and use the little prompt beside it:
   “Rewrite more naturally.” The suggestion appears beside the selection.
   Copy it, or move it to **Comments** and review it before saving.
4. Choose **Save to original** or **Download annotated copy**.

Files never upload. The selection prompt shares only the selected text and
your request with the running local model. The sidebar shares document text only
on turns where you explicitly mention the files or pages. The model does
not get the file path, shell access, or permission to save anything. Work writes a real PDF highlight and comment; it does not rewrite the page text. It also shows comments on highlights already in a PDF.

In a browser with the File System Access API, pick the file and grant write
access when you save. Flagtune keeps the previous bytes in memory. **Undo last
save** restores those exact bytes while the file remains open. If the file has
changed outside Work, save and undo refuse rather than knowingly overwrite
the change. Browser permissions vary by WebView and system. When the API
isn't available, save downloads an annotated copy and leaves the original
alone. There is no automatic file write in either mode.

Work indexes up to 250 supported files, skipping hidden files. This preview handles PDFs up to 25 MB. Scanned pages are viewable, but need a
text layer to select passages. OCR, editing page text, signed/encrypted PDFs,
and XFA forms are outside this preview. It does not run scripts or open links
from PDFs.

## The local model

Every Work feature shares the one running model, one request at a time. What you
ask for waits its turn. Background helpers never queue: they run only when the
model is idle, give way as soon as you ask for something, and fail silently. The
model chip in the header pulses while the model is working.

## PDF page editing

Open **Pages** to rotate, move or remove pages, then save the pending changes.
Undo restores the exact previous file. Page removal is **not redaction**:
Work does not promise to erase the removed page’s data from the PDF bytes.
Signed, encrypted or structurally unsafe PDFs are not rewritten.

## DOCX writing

Open a `.docx` to write in it. Paragraph styles (Normal, Title, Heading 1–3), bold,
italic, underline and bulleted or numbered lists are editable. Tables, images,
links, fields, tracked changes and content controls are shown and kept exactly as
they are; you can move text around them but not edit inside them. Work never
rewrites a paragraph you didn't touch, and every other part of the file is saved
byte-for-byte. Protected documents open read-only. Paste inserts plain text.

The local model helps quietly in two ways:

- **Suggest as I type**: when you pause at the end of a paragraph, a short grey
  continuation may appear. Press Tab to accept it, or keep typing to ignore it.
  It runs only when the model is idle and gives way to anything you ask for.
  Turn it off in the toolbar.
- **Selected text**: a small bar offers Improve, Shorter, Fix spelling, or your
  own instruction. The suggestion appears as a diff; Accept applies it (Ctrl+Z
  undoes it), Reject discards it.

Only the text before the caret (for suggestions) or the selected text (for
rewrites) goes to the local model. Unsaved edits survive switching tabs but not
closing the page. This preview accepts documents up to 20 MB.

## Designs

**New design** makes `Untitled design.design.svg` and offers layouts (event
poster, social post, title slide, blank) in any of eight palettes. A design is a
normal SVG file that any browser shows; Work keeps the editable layers inside it
and only ever draws them from that validated data, never from SVG markup.

- Tools: select (V), text (T), rectangle (R), ellipse (O), line (L) and images
  (button or drag and drop; large photos are scaled to 2400 px). Drag to move
  (snaps to the canvas centre and edges; hold Alt to stop snapping), use handles
  to resize (Shift keeps proportions) and the top handle to rotate (Shift snaps
  to 15°). Double-click or press Enter to edit text in place.
- Arrow keys nudge (Shift for 10 px), Delete removes, Ctrl+D duplicates,
  Ctrl+Z / Ctrl+Shift+Z undo and redo, Ctrl+S saves.
- Colours can follow the palette's roles (background, soft, accent, ink), so
  picking another palette re-themes the whole design.
- **Write the text**: describe the design in a sentence and the local model
  fills the text layers that have a role (headline, subhead, details, button,
  footer). It is told to use only facts from the brief, and long or empty
  answers are trimmed or ignored. Ctrl+Z restores the previous text. A selected
  text layer also offers Shorter, Punchier and Fix spelling, as a diff to accept.
- Export PNG (2× where it fits) or PDF; the bundled fonts are embedded in the
  export. SVG downloads the design itself.

## XLSX editing

Switch worksheet tabs, select a cell or range, and edit through the formula
bar. Paste and copy cell ranges, clear values, toggle bold, and undo edits.

Formulas support arithmetic, comparisons, `&`, percentages, references to other
sheets (`Rates!B1`, `'My sheet'!A1:B4`) and Excel's array arithmetic inside
functions (`SUMPRODUCT((D2:D9="North")*B2:B9)`). Functions: SUM, AVERAGE, MIN,
MAX, COUNT, COUNTA, COUNTBLANK, PRODUCT, MEDIAN, IF, IFS, IFERROR, AND, OR, NOT,
ROUND, ROUNDUP, ROUNDDOWN, ABS, SQRT, INT, MOD, POWER, CEILING, FLOOR, SIGN,
CONCAT, CONCATENATE, TEXTJOIN, LEN, UPPER, LOWER, PROPER, TRIM, LEFT, RIGHT, MID,
SUBSTITUTE, REPT, EXACT, VALUE, ISBLANK, ISNUMBER, ISTEXT, ISERROR, SUMIF,
COUNTIF, AVERAGEIF, MAXIFS, MINIFS, SUMPRODUCT, VLOOKUP, HLOOKUP, XLOOKUP, INDEX,
MATCH, CHOOSE and SWITCH. Newer functions are saved with the `_xlfn.` prefix
Excel expects. Save keeps formula text and updates each cached result.

**fx ✦** beside the formula bar turns a description ("total of Q1", "how many
rows are North") into a formula. The local model sees only the column headers,
their ranges and two example values per column. Work offers its answer only
if its own parser accepts it, and shows the value it would produce before you
insert it.

Use **Download** to save a copy. Work does not evaluate macros or external
links. Workbooks with unsupported formulas (such as INDIRECT or whole-column
ranges) or rich structures open read-only rather than silently losing features
on save. This preview accepts XLSX files up to 12 MB; it is not a full Excel
replacement.

## Build and smoke test

Release builds include the pinned local assets from PDF.js, pdf-lib, ExcelJS and pako, with no runtime downloads. To enable Work in a build from source, run
`npm ci --prefix web/work --ignore-scripts --omit=optional` with Node 22.13+
before building. The Rust-only build can still be compiled without Node; Work
then explains that PDF support was not bundled. Build the desktop or CLI app
as usual. Use a local loopback URL, not a LAN address.

With Python, Playwright and Chromium installed, run
`python tests/work_pdf_smoke.py target/debug/flagtune`. The smoke opens a
local PDF in a browser, selects text, verifies sidebar mentions and inline rewrite requests with a
local-model stub, checks the exported PDF annotation, and exercises exact undo and
external-change protection using a controlled file handle. Also run
`python tests/work_editors_smoke.py target/debug/flagtune` with openpyxl and
pypdf to verify the XLSX and PDF page editors after saving,
`python tests/work_docx_smoke.py target/debug/flagtune` with python-docx for the DOCX
round trip, `python tests/work_home_smoke.py target/debug/flagtune` for the folder home,
`python tests/work_design_smoke.py target/debug/flagtune` for designs,
`python tests/work_sheet_formula_smoke.py target/debug/flagtune` and `node tests/work_formula.mjs` for formulas,
and `node tests/work_model_queue.mjs` for the shared model queue.

## Reading PDFs

The pager holds find and zoom. Ctrl+F (outside the chat) focuses the find box;
Enter and Shift+Enter step through matches across every page, wrapping at the ends,
and the current match is centred on screen. Matching is case-insensitive within each
text run of the PDF, so a phrase that the PDF splits across two runs is not found.
Highlights wrap text inside the existing text-layer spans, so selecting and copying are unchanged.
`−` / `+` zoom from 25% to 400% of the fitted width, and the middle button returns
to Fit. PageUp/PageDown and the left/right arrows turn pages; held keys skip ahead to
the latest page instead of drawing every page in between.
