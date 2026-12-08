# Work: PDFs

Work is a local document workspace. The first document type is PDF.

1. Open **Work** from Flagtune and pick a PDF.
2. Highlight text on one page by selecting it with the mouse or keyboard.
3. Write a comment, or start a model in Chat and click **Ask local AI**.
4. Review the comment, then **Save to original** or **Download annotated copy**.

PDFs never upload. Flagtune sends only your selected passage, its page number,
and your request to the model that is already running locally. The model does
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

This preview handles PDFs up to 25 MB. Scanned pages are viewable, but need a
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
local PDF in a browser, selects text, verifies the local-model request with a
stub, checks the exported PDF annotation, and exercises exact undo and
external-change protection using a controlled file handle.
