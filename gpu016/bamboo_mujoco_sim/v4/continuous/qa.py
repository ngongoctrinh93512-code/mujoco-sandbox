"""Local page tests, run with ../v3/web/browser/bin/python on gpu016."""
from pathlib import Path
import sys,json
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
prefix='partial_' if '--partial' in sys.argv else ''
target=here/(prefix+'replay.html')
stats=json.loads((here/(prefix+'summary.json')).read_text())
expected=sum(g['pairable'] for g in stats['groups'].values())
with sync_playwright() as kit:
    browser=kit.chromium.launch(executable_path=str(here.parents[1]/'v3/web/chromium'),args=['--disable-dev-shm-usage'],headless=True)
    page=browser.new_page(viewport={'width':1180,'height':950})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(target.as_uri(),timeout=60000)
    assert page.locator('#case option').count()==expected
    page.screenshot(path=str(here/(prefix+'qa.png')),full_page=True)
    for index in range(expected):
        page.select_option('#case',str(index))
        assert page.evaluate('document.querySelectorAll("#tabs button").length===mission.items.length')
        assert page.evaluate('document.querySelectorAll("tr.current").length===1')
        assert page.evaluate('!document.body.innerText.includes("NaN")')
    page.select_option('#case','0')
    page.locator('#tabs button').last.click()
    assert page.evaluate('k===mission.items.length-1')
    page.click('#play')
    page.wait_for_timeout(450)
    page.click('#play')
    assert page.evaluate('t>L.phases[0][1] && !running')
    page.set_viewport_size({'width':375,'height':820})
    page.wait_for_timeout(200)
    assert page.evaluate('document.documentElement.scrollWidth<=375')
    assert not errors,errors
    print('Passed',expected,'missions, playback, lap selection, mobile layout')
    browser.close()
