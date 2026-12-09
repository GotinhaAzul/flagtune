# Work: PDFs and spreadsheets

Work is a local document workspace for PDFs and XLSX workbooks. Up to four files can stay open at once.

1. Open **Work** and choose a work folder. The folder home lists its files by kind; open one, or make a new one with **New spreadsheet**. A new file is written into the folder right away (Work asks for write access first and never replaces an existing file). Without folder write access, a new file can only be downloaded. Work does not load a model or read document contents from the folder just to list filenames.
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

## XLSX editing

Switch worksheet tabs, select a cell or range, and edit through the formula
bar. Paste and copy cell ranges, clear values, toggle bold, and undo edits.
Basic same-sheet formulas support arithmetic and `SUM`, `AVERAGE`, `MIN`,
`MAX`, and `COUNT`. Save keeps formula text and updates the cached result.
Use **Download** to save a copy. Work does not evaluate macros or external
links. Workbooks with unsupported formulas or rich structures open read-only
rather than silently losing features on save. This preview accepts XLSX files
up to 12 MB; it is not a full Excel replacement.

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
pypdf to verify the XLSX and PDF page editors after saving.
