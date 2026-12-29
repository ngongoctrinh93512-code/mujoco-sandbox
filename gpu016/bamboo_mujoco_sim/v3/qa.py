import os
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=str(Path('web/chromium').resolve()),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'],headless=True)
 p=b.new_page(viewport=dict(width=1440,height=900));errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.on('console',lambda m:print(m.text[:250]) if m.type=='error' else None)
 p.goto(Path('SiteA.html').resolve().as_uri(),timeout=60000)
 print(p.locator('#error').text_content(),errors,flush=True)
 p.wait_for_function("window.ready===true",timeout=60000)
 for k in ['all','air','load','site']:
  p.click('[data-c="'+k+'"]');p.wait_for_timeout(600)
  p.screenshot(path='qa_'+k+'.png')
 p.click('#reset');p.click('#play');p.wait_for_timeout(1200)
 print(p.locator('#clock').text_content(),p.evaluate('rotors.length'),errors)
 assert p.evaluate('time')>0 and not errors
 b.close()
