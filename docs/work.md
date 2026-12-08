# Work: PDFs

Work is a local document workspace. The first document type is PDF; up to four PDFs can stay open at once.

1. Open **Work** and choose a work folder. Then select a PDF with **Open PDF**. Work does not load a model or read PDF contents from the folder just to list filenames.
2. Open the **Chat** tab to ask a question. Mention one or more open PDFs
   by name, for example `Compare @results with @planning2027`. Type `@`
   to search the folder by approximate filename, even for a PDF that isn't
   open yet. Enter picks a match without sending the message. For a large
   PDF, use `@results:page` to attach the current page (page one for an
   unopened PDF). Nothing is silently truncated.
3. Or select text on the page and use the little prompt beside it:
   “Rewrite more naturally.” The suggestion appears beside the selection.
   Copy it, or move it to **Comments** and review it before saving.
4. Choose **Save to original** or **Download annotated copy**.

PDFs never upload. The selection prompt shares only the selected text and
your request with the running local model. The sidebar shares PDF text only
on turns where you explicitly mention the files or pages. The model does
not get the file path, shell access, or permission to save anything. Work
writes a real PDF highlight annotation with a comment; it does not rewrite
the visible text. It also shows comments on highlights already in a PDF.

In a browser with the File System Access API, pick the file and grant write
access when you save. Flagtune keeps the previous bytes in memory. **Undo last
save** restores those exact bytes while the PDF remains open. If the file has
changed outside Work, save and undo refuse rather than knowingly overwrite
the change. Browser permissions vary by WebView and system. When the API
isn't available, save downloads an annotated copy and leaves the original
alone. There is no automatic file write in either mode.

Work indexes up to 250 PDFs, skipping hidden files. This preview handles PDFs up to 25 MB. Scanned pages are viewable, but need a
text layer to select passages. OCR, editing page text, signed/encrypted PDFs,
and XFA forms are outside this preview. It does not run scripts or open links
from PDFs.

## Build and smoke test

Release builds include the pinned local assets from PDF.js and pdf-lib and do
not fetch them at runtime. To enable Work in a build from source, run
`npm ci --prefix web/work --ignore-scripts --omit=optional` with Node 22.13+
before building. The Rust-only build can still be compiled without Node; Work
then explains that PDF support was not bundled. Build the desktop or CLI app
as usual. Use a local loopback URL, not a LAN address.

With Python, Playwright and Chromium installed, run
`python tests/work_pdf_smoke.py target/debug/flagtune`. The smoke opens a
local PDF in a browser, selects text, verifies sidebar mentions and inline rewrite requests with a
local-model stub, checks the exported PDF annotation, and exercises exact undo and
external-change protection using a controlled file handle.
