"""Copy the published desktop Work modules and their locked offline assets."""
import json
from pathlib import Path
import shutil
import sys

root, assets = map(Path, sys.argv[1:])
source = root / 'web/work'
modules = source / 'node_modules'
locked = json.loads((source / 'package-lock.json').read_text())['packages']
for package in ('pdfjs-dist', 'pdf-lib', 'exceljs', 'pako'):
    info = modules / package / 'package.json'
    if not info.exists() or (json.loads(info.read_text())['version'] !=
                             locked['node_modules/' + package]['version']):
        raise SystemExit('Install locked Work assets: npm ci --prefix web/work --ignore-scripts')
work = assets / 'work'
work.mkdir(parents=True, exist_ok=True)
for page in source.iterdir():
    if page.is_file() and page.suffix in ('.html', '.js', '.css', '.svg'):
        shutil.copyfile(page, work / page.name)
index = work / 'index.html'
html = index.read_text().replace('<html lang="en">', '<html lang="en" class="work-android">')
html = html.replace('href="/" class="home"', 'href="/mobile/flagtune.html" class="home"')
html = html.replace('Work uses only the files in the folder you choose.',
                    'Choose a folder to start. Work saves edited copies on Android; originals stay untouched.')
html = html.replace('<script type="module"', '<script src="/work/android-bridge.js"></script>\n'
                    '<script src="/work/work-android.js"></script>\n<script type="module"', 1)
index.write_text(html)

vendor = work / 'vendor'
vendor.mkdir(exist_ok=True)
files = {
    'pdf.mjs': 'pdfjs-dist/legacy/build/pdf.min.mjs',
    'pdf.worker.mjs': 'pdfjs-dist/legacy/build/pdf.worker.min.mjs',
    'pdf.css': 'pdfjs-dist/web/pdf_viewer.css',
    'pdf-lib.js': 'pdf-lib/dist/pdf-lib.min.js',
    'exceljs.js': 'exceljs/dist/exceljs.min.js',
    'pako.js': 'pako/dist/pako_inflate.min.js',
    'PDFJS-LICENSE.txt': 'pdfjs-dist/LICENSE',
    'PDFLIB-LICENSE.txt': 'pdf-lib/LICENSE.md',
    'EXCELJS-LICENSE.txt': 'exceljs/LICENSE',
    'PAKO-LICENSE.txt': 'pako/LICENSE',
}
for dest, src in files.items():
    shutil.copyfile(modules / src, vendor / dest)
for name in ('cmaps', 'standard_fonts', 'wasm', 'iccs'):
    folder = modules / 'pdfjs-dist' / name
    if folder.is_dir():
        shutil.copytree(folder, vendor / name, dirs_exist_ok=True)
shutil.copytree(root / 'web/lively/fonts', assets / 'lively/fonts', dirs_exist_ok=True)
