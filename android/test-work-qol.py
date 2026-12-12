import importlib.util, os, threading, sys
from pathlib import Path
from functools import partial
from io import BytesIO
from base64 import b64decode
from http.server import ThreadingHTTPServer
from playwright.sync_api import expect,sync_playwright
from pypdf import PdfReader
from PIL import Image
spec=importlib.util.spec_from_file_location('preview',Path(__file__).with_name('test-work-preview.py'))
preview=importlib.util.module_from_spec(spec); spec.loader.exec_module(preview)
assets=sys.argv[1]
dest=Path(sys.argv[2])
dest.mkdir(parents=True,exist_ok=True)
bridge=preview.bridge.replace('  chooseWorkFolder() {','''  chooseWorkImage() {
    setTimeout(() => FlagtuneWork.imagePicked({name:'Photo',mime:'image/png',id:'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb'}),0);
  },
  restoreWorkFolder() {
    if (sessionStorage.getItem('workFolder')) setTimeout(() => FlagtuneWork.picked(JSON.parse(sessionStorage.getItem('workFolder'))), 0);
    else setTimeout(() => FlagtuneWork.picked(null), 0);
  },
  chooseWorkFolder() {''').replace("""    setTimeout(() => FlagtuneWork.picked({ name:'Aulas e projetos', entries:[
      { name:'Experimento.pdf', path:'Notas/Experimento.pdf', id:'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa' }
    ] }), 0);""","""    const folder = {name:'Aulas e projetos', remember:true, remembered:true, entries:[
      {name:'Experimento.pdf',path:'Notas/Experimento.pdf',id:'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'}
    ]};
    sessionStorage.setItem('workFolder', JSON.stringify(folder));
    setTimeout(() => FlagtuneWork.picked(folder), 0);""").replace("""        FlagtuneAndroid.chunk(id,{choices:[{delta:{content:'Prévia '}}]});
        FlagtuneAndroid.chunk(id,{choices:[{delta:{content:'local'}}]});""","""        FlagtuneAndroid.chunk(id,{choices:[{delta:{content:'HEADLINE: Escalada de velocidade\\nSUBHEAD: Treino de sexta\\nDETAILS: Melhor marca'}}]});""")
with ThreadingHTTPServer(('127.0.0.1',0),partial(preview.Handler,directory=assets)) as server:
  threading.Thread(target=server.serve_forever,daemon=True).start()
  base=f'http://127.0.0.1:{server.server_port}'
  with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=os.environ['CHROMIUM_BIN'],args=['--no-sandbox'])
    for width in (320,360,412):
      p=b.new_page(viewport={'width':width,'height':780},is_mobile=True,has_touch=True)
      errors=[]; p.on('pageerror', lambda e: errors.append(str(e)))
      p.add_init_script(bridge)
      png = BytesIO()
      Image.new('RGB', (48, 32), '#8cca55').save(png, format='PNG')
      p.route('**/work-file/bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb',
              lambda route: route.fulfill(body=png.getvalue(),content_type='application/octet-stream'))
      p.goto(base+'/work')
      p.get_by_role('button',name='Choose folder').click()
      expect(p.get_by_text('Folder remembered')).to_be_visible()
      p.reload()
      expect(p.get_by_role('heading',name='Aulas e projetos')).to_be_visible()
      p.get_by_role('button',name='New document').click()
      edit=p.locator('[contenteditable=true]').first
      edit.fill('Rascunho de teste que ainda não foi salvo.')
      assert not p.locator('.write-ghost-toggle input').is_checked()
      assert p.evaluate('document.documentElement.scrollWidth') <= width
      assert p.locator('.write-toolbar').bounding_box()['height'] < 65
      p.get_by_role('button',name='Close Untitled document.docx').click()
      expect(p.get_by_role('dialog',name='Discard changes?')).to_be_visible()
      if width==412: p.screenshot(path=str(dest/'Work-Android-proteger-rascunho.png'))
      p.get_by_role('button',name='Keep editing').click()
      expect(edit).to_contain_text('Rascunho de teste')
      if width==412:
        p.get_by_role('button',name='Close Untitled document.docx').click()
        p.get_by_role('button',name='Discard',exact=True).click()
        p.locator('#home-files').get_by_role('button',name='Experimento.pdf').click()
        p.get_by_role('button',name='Pages',exact=True).click()
        for n in (1,2):
          p.get_by_role('button',name='Rotate right').click()
          p.get_by_role('button',name='Save page changes').click()
          p.wait_for_function(f'() => workSaves.length==={n}')
          expect(p.get_by_role('button',name='Rotate right')).to_be_enabled()
        records=p.evaluate('workSaves')
        rotations=[PdfReader(BytesIO(b64decode(x['data']))).pages[0].rotation for x in records]
        assert rotations==[90,180],rotations
        p.get_by_role('button',name='Folder home').click()
        expect(p.get_by_role('region',name='Folder home')).to_be_visible()
        p.get_by_role('button',name='New design').click()
        p.get_by_role('button',name='Title slide').click()
        p.set_viewport_size({'width':412,'height':460})
        p.get_by_role('button',name='AI text',exact=True).click()
        brief=p.get_by_role('textbox',name='Design brief')
        expect(brief).to_be_focused()
        brief.fill('Monte um slide de título para treino de escalada de velocidade.')
        p.get_by_role('button',name='Fill the text').click()
        expect(p.locator('.design-status')).to_contain_text('Filled',timeout=12000)
        expect(p.locator('.design-canvas')).to_contain_text('Escalada de velocidade')
        p.set_viewport_size({'width':412,'height':680})
        p.screenshot(path=str(dest/'Work-Android-IA-slide.png'))
        p.get_by_role('button',name='Image',exact=True).click()
        expect(p.locator('.design-canvas image')).to_have_count(1)
      assert not errors,errors
      print(f'{width}px: remembered folder bridge, draft warning/cancel, compact toolbar, autocomplete default off',flush=True)
      p.close()
    b.close()
  server.shutdown()
print('PASS: 90° then 180° PDF copies and slide AI control and image picker at short viewport, mocked native picker/model.')
