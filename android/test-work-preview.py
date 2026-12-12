#!/usr/bin/env python3
"""Test the packaged Work assets at phone width, using a mock Android bridge."""
from base64 import b64decode
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
import os
import sys
import threading

from playwright.sync_api import expect, sync_playwright
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tests'))
from work_pdf_smoke import fixture

bridge = r'''
window.workInputs = [];
window.workSaves = [];
let pending = [];
window.FlagtuneNative = {
  chooseWorkFolder() {
    setTimeout(() => FlagtuneWork.picked({ name:'Aulas e projetos', entries:[
      { name:'Experimento.pdf', path:'Notas/Experimento.pdf', id:'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa' }
    ] }), 0);
  },
  request(id, path, method, body) {
    queueMicrotask(() => {
      if (path === '/api/status') FlagtuneAndroid.result(id,200,{ok:true,model:'fixture',context:4096});
      else if (path === '/api/chat/completions') {
        window.workInputs.push(JSON.parse(body));
        FlagtuneAndroid.result(id,200,{stream:true});
        FlagtuneAndroid.chunk(id,{choices:[{delta:{content:'Prévia '}}]});
        FlagtuneAndroid.chunk(id,{choices:[{delta:{content:'local'}}]});
        FlagtuneAndroid.chunk(id,null);
      } else FlagtuneAndroid.result(id,404,{error:'No mock for '+path});
    });
  },
  abort() {},
  beginWorkExport(size) { pending = []; window.expectedSize = size; return 'export'; },
  appendWorkExport(id, text) { pending.push(atob(text)); return id === 'export'; },
  finishWorkExport(id,name,mime) {
    const raw = pending.join('');
    if (raw.length !== window.expectedSize) throw Error('Wrong export size');
    window.workSaves.push({name,mime,data:btoa(raw)});
    setTimeout(() => FlagtuneWork.saved(window.cancelSave ? null : {ok:true}),0);
  },
  cancelWorkExport() {},
};
'''

class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.mjs':'text/javascript'}
    def log_message(self, *args): pass
    def end_headers(self):
        self.send_header('Content-Security-Policy',
            "default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; "
            "connect-src 'self'; worker-src 'self' blob:; object-src 'none'; frame-src 'none'; "
            "form-action 'none'; base-uri 'none'")
        super().end_headers()
    def do_GET(self):
        aliases = {'/work':'/work/index.html', '/work/android-bridge.js':'/android-bridge.js',
                   '/work/work-android.js':'/work-android.js', '/mobile/flagtune.html':'/flagtune.html',
                   '/mobile/android-bridge.js':'/android-bridge.js'}
        if self.path == '/work-file/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa':
            body = fixture('Experimento: 42 amostras.', 'Segunda linha para teste.')
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.path = aliases.get(self.path, self.path)
        super().do_GET()

def smoke(assets, screenshots):
    with ThreadingHTTPServer(('127.0.0.1',0), partial(Handler,directory=str(assets))) as server:
        job = threading.Thread(target=server.serve_forever,daemon=True)
        job.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_BIN','/usr/bin/chromium'),args=['--no-sandbox'])
                page=browser.new_page(viewport={'width':412,'height':875},is_mobile=True,has_touch=True,device_scale_factor=1)
                errors = []
                page.on('pageerror',lambda exc: errors.append(str(exc)))
                requested = []
                page.on('request', lambda r: requested.append(r.url))
                page.add_init_script(bridge)
                page.goto(base+'/work')
                expect(page.get_by_role('button',name='Choose folder')).to_be_enabled()
                assert page.evaluate('document.documentElement.scrollWidth') <= 412
                page.get_by_role('button',name='Choose folder').click()
                expect(page.get_by_role('heading',name='Aulas e projetos')).to_be_visible()
                assert not any('/work-file/' in url for url in requested)
                if screenshots: page.screenshot(path=str(screenshots/'flagtune-work-android-home.png'))
                page.get_by_role('button',name='Experimento.pdf').click()
                expect(page.locator('#page-number')).to_contain_text('1')
                expect(page.locator('#text-layer')).to_contain_text('42 amostras')
                page.get_by_role('button',name='Folder home').click()
                page.get_by_role('button',name='New document').click()
                expect(page.locator('[contenteditable=true]').first).to_be_visible()
                if screenshots: page.screenshot(path=str(screenshots/'flagtune-work-android-docx.png'))
                page.get_by_role('button',name='Folder home').click()
                page.get_by_role('button',name='New spreadsheet').click()
                expect(page.get_by_role('textbox',name='Cell value or formula')).to_be_visible()
                page.get_by_role('button',name='Save copy',exact=True).click()
                page.wait_for_function('() => workSaves.length === 1')
                saved = page.evaluate('workSaves[0]')
                assert saved['name'] == 'Untitled spreadsheet - edited.xlsx', saved['name']
                assert load_workbook(BytesIO(b64decode(saved['data']))).sheetnames == ['Sheet1']
                page.get_by_role('button',name='Folder home').click()
                page.get_by_role('button',name='New design').click()
                expect(page.get_by_role('button',name='PNG',exact=True)).to_be_visible()
                page.get_by_role('button',name='PNG',exact=True).click()
                page.wait_for_function('() => workSaves.length === 2')
                assert b64decode(page.evaluate('workSaves[1].data')).startswith(b'\x89PNG')
                answer = page.evaluate('''async () => {
                  const { createModelQueue } = await import('/work/model.js');
                  return createModelQueue({status:() => fetch('/api/status').then(r => r.json())})
                    .complete([{role:'user',content:'Hi'}]);
                }''')
                assert answer == 'Prévia local', answer
                assert page.evaluate('workInputs[0].stream') is True
                assert not errors, errors
                assert all(url.startswith((base+'/', 'blob:'+base+'/')) for url in requested), requested
                browser.close()
        finally:
            server.shutdown()
            job.join()
    print('PASS: staged Android Work front end, lazy PDF, DOCX, XLSX export, PNG export, local-model SSE shim; 412px. Native APIs mocked.')

if __name__ == '__main__':
    smoke(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else None)
