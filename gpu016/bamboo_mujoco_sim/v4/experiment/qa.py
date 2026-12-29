from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=str(Path('../v3/web/chromium').resolve()),args=['--disable-dev-shm-usage'],headless=True)
 p=b.new_page(viewport={'width':1150,'height':900});errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.goto(Path('index.html').resolve().as_uri())
 assert not errors,errors
 p.screenshot(path='experiment/overview.png',full_page=True)
 for w in [1150,390]:
    p.set_viewport_size({'width':w,'height':900})
    for ctrl in ['MissionRunner','ContourRunner','LowTarget','HighTarget','Bare30Runner']:
        p.select_option('#controller',ctrl)
        for leg in [0,1]:
            p.select_option('#leg',str(leg))
            for lap in [1,2,3]:p.select_option('#lap',str(lap))
    for k in range(1,7):
        p.select_option('#pad','C000'+str(k))
        for method in ['bare30','contour']:
            p.select_option('#method',method)
            for j in range(5):p.select_option('#route',str(j))
    print(w,p.evaluate('document.body.scrollWidth'),p.locator('#decision').text_content(),errors)
    assert p.evaluate('document.body.scrollWidth')<=w
    assert not errors,errors
 b.close()
