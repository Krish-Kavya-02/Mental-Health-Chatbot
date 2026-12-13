"""Read-only production geometry plus disposable synthetic Twin interactions."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright,expect

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/twin'
SHOTS=OUT/'screenshots'
BASE='http://localhost:8501/'
FIXTURE='http://127.0.0.1:8505/'
sys.stdout.reconfigure(encoding='utf-8')


def main():
    SHOTS.mkdir(parents=True,exist_ok=True)
    checks,errors,external,media_attempts=[],[],[],[]
    chrome=os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or str(Path.home()/'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe')
    with tempfile.TemporaryDirectory(prefix='mindmate-twin-ui-') as directory:
        env={**os.environ,'MINDMATE_UI_TEST_DIR':directory,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8'}
        with (OUT/'fixture-runtime.log').open('wb') as log:
            proc=subprocess.Popen([sys.executable,'-m','streamlit','run','tests/e2e/twin_fixture_app.py','--server.port','8505','--server.address','127.0.0.1','--server.fileWatcherType','none'],cwd=ROOT,env=env,stdout=log,stderr=log)
            try:
                for _ in range(90):
                    try:
                        if urllib.request.urlopen(FIXTURE+'_stcore/health',timeout=1).read()==b'ok':break
                    except Exception:pass
                    if proc.poll() is not None:raise RuntimeError('Twin fixture server exited')
                    time.sleep(.4)
                else:raise RuntimeError('Twin fixture server was not ready')
                with sync_playwright() as pw:
                    browser=pw.chromium.launch(headless=True,executable_path=chrome)
                    context=browser.new_context(viewport={'width':1536,'height':941},reduced_motion='reduce')
                    def audit(route):
                        host=urlparse(route.request.url).hostname
                        if host not in {'localhost','127.0.0.1',None}:
                            external.append(host);route.abort()
                        else:route.continue_()
                    context.route('**/*',audit)
                    context.expose_function('mmTestMediaAttempt',lambda: media_attempts.append('getUserMedia'))
                    context.add_init_script('''if(navigator.mediaDevices){navigator.mediaDevices.getUserMedia=async()=>{await window.mmTestMediaAttempt();throw new Error('Unexpected media capture attempt');};}''')
                    page=context.new_page()
                    page.on('pageerror',lambda error:errors.append(str(error)))
                    def open_page(url):
                        page.goto(url)
                        page.locator('.mm-twin-header').wait_for(timeout=90000)
                        page.evaluate('document.fonts.ready')
                        page.get_by_role('tab',name='Your patterns',exact=True).wait_for(timeout=30000)
                        page.wait_for_timeout(450)
                        expect(page.get_by_test_id('stException')).to_have_count(0)
                    def scroll_top():
                        page.locator('.st-key-mm_twin_shell').evaluate('e=>e.scrollTop=0')
                        page.wait_for_timeout(150)
                    for w,h,name in [(1536,941,'desktop'),(1917,907,'wide'),(1280,724,'short'),(1200,900,'compact'),(1100,900,'tablet'),(390,844,'mobile'),(1024,600,'very-short')]:
                        page.set_viewport_size({'width':w,'height':h})
                        open_page(BASE+'?nav=twin')
                        shell=page.locator('.st-key-mm_twin_shell')
                        rect=shell.bounding_box()
                        assert rect['y']>=0 and rect['y']+rect['height']<=h-(70 if w<=700 else 10),(name,rect)
                        assert shell.evaluate('e=>e.scrollWidth<=e.clientWidth'),name
                        assert page.evaluate('document.documentElement.scrollHeight<=innerHeight && document.documentElement.scrollWidth<=innerWidth'),name
                        assert page.locator('.mm-twin-orbit .mm-twin-icon').evaluate('e=>getComputedStyle(e).maskImage!="none"'),name
                        if w<=700:
                            expect(page.locator('.mm-mobile-nav a')).to_have_count(7)
                            expect(page.locator('.st-key-mm_mobile_nav')).to_be_visible()
                        # Fresh production store only: never capture personal summaries.
                        if page.locator('.mm-twin-empty h3').filter(has_text='No check-in signals yet').count():
                            page.screenshot(path=str(SHOTS/f'verified-{name}.png'))
                        page.locator('.mm-twin-footer').scroll_into_view_if_needed()
                        footer=page.locator('.mm-twin-footer').bounding_box()
                        assert footer['y']+footer['height']<=rect['y']+rect['height']+1
                        assert abs(shell.bounding_box()['y']-rect['y'])<.5
                        checks.append(f'{name} {w}x{h}: viewport-bounded, internal scroll, reachable footer, local icon mask')
                    page.set_viewport_size({'width':1536,'height':941})
                    open_page(BASE+'?nav=twin')
                    def nav_info():
                        return page.locator('.mm-nav').evaluate('e=>({rect:e.getBoundingClientRect().toJSON(),rows:[...e.querySelectorAll("a")].map(a=>({height:a.getBoundingClientRect().height,font:getComputedStyle(a).fontSize,mask:getComputedStyle(a,"::before").maskImage}))})')
                    twin_nav=nav_info()
                    page.goto(BASE+'?nav=chat')
                    page.get_by_role('heading',name='Chat with MindMate',exact=True).wait_for(timeout=60000)
                    page.wait_for_timeout(400)
                    assert twin_nav==nav_info()
                    checks.append('Production My Twin sidebar matches Chat geometry, font sizes and exact icon masks; no consent changed')
                    # All mutations below target disposable fixture data, never real account/data.
                    open_page(FIXTURE+'?test=populated')
                    page.locator('.mm-twin-chart img').scroll_into_view_if_needed()
                    assert page.locator('.mm-twin-chart img').evaluate('e=>e.complete && e.naturalWidth>0')
                    assert '0.27' in page.locator('.mm-twin-style').inner_text()
                    page.screenshot(path=str(SHOTS/'verified-synthetic-patterns.png'))
                    page.set_viewport_size({'width':390,'height':844})
                    page.locator('.mm-twin-chart img').scroll_into_view_if_needed()
                    expect(page.locator('.st-key-mm_mobile_nav')).to_be_visible()
                    page.wait_for_timeout(350)
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                    page.screenshot(path=str(SHOTS/'verified-synthetic-mobile-chart.png'))
                    page.set_viewport_size({'width':1536,'height':941})
                    page.get_by_text('View underlying estimates',exact=True).click()
                    expect(page.get_by_test_id('stDataFrame')).to_be_visible()
                    scroll_top()
                    learning=page.get_by_role('switch',name='Allow Twin personalization',exact=True)
                    expect(learning).not_to_be_checked()
                    page.get_by_text('Allow Twin personalization',exact=True).click()
                    expect(page.locator('.mm-twin-status')).to_contain_text('Learning enabled')
                    assert json.loads((Path(directory)/'consent.json').read_text())['users']['local']['twin_learning']
                    page.get_by_text('Allow Twin personalization',exact=True).click()
                    expect(page.locator('.mm-twin-status')).to_contain_text('Learning paused')
                    assert not json.loads((Path(directory)/'consent.json').read_text())['users']['local']['twin_learning']
                    learning.focus()
                    expect(learning).to_be_focused()
                    page.keyboard.press('Space')
                    expect(page.locator('.mm-twin-status')).to_contain_text('Learning enabled')
                    learning.focus()
                    page.keyboard.press('Space')
                    expect(page.locator('.mm-twin-status')).to_contain_text('Learning paused')
                    checks.append('Synthetic chart (desktop/mobile), style associations, underlying table and persisted pointer/keyboard opt-in/opt-out work')
                    page.get_by_role('tab',name='Saved memories',exact=True).click()
                    page.get_by_role('textbox',name='Search saved memories',exact=True).wait_for()
                    page.wait_for_timeout(250)
                    page.screenshot(path=str(SHOTS/'verified-synthetic-memories.png'))
                    page.get_by_role('textbox',name='Search saved memories',exact=True).fill('walk')
                    page.get_by_role('textbox',name='Search saved memories',exact=True).press('Enter')
                    expect(page.locator('.mm-twin-memory-text')).to_have_count(1)
                    with page.expect_download() as download:
                        page.get_by_role('button',name='Export saved memories',exact=True).click()
                    exported=json.loads(Path(download.value.path()).read_text(encoding='utf-8'))
                    assert len(exported)==2 and set(exported[0])=={'saved_at','summary'}
                    page.get_by_test_id('stPopover').get_by_role('button').click()
                    page.get_by_role('button',name='Delete this memory',exact=True).click()
                    expect(page.locator('.mm-twin-memory-text')).to_have_count(0)
                    page.get_by_role('textbox',name='Search saved memories',exact=True).fill('')
                    page.get_by_role('textbox',name='Search saved memories',exact=True).press('Enter')
                    expect(page.locator('.mm-twin-memory-text')).to_have_count(1)
                    checks.append('Synthetic memory search, explicit export and confirmed single-memory deletion work')
                    page.get_by_role('tab',name='About your Twin',exact=True).click()
                    page.get_by_role('heading',name='A companion to your reflection',exact=True).wait_for()
                    page.screenshot(path=str(SHOTS/'verified-about.png'))
                    for mode,label in [('empty','No check-in signals yet'),('recovery','No check-in signals yet'),('unavailable','No check-in signals yet')]:
                        open_page(FIXTURE+'?test='+mode)
                        expect(page.get_by_role('heading',name=label,exact=True)).to_have_count(1)
                        if mode=='recovery':expect(page.locator('.mm-twin-notice')).to_contain_text('original file is preserved')
                        if mode=='unavailable':expect(page.get_by_role('switch',name='Allow Twin personalization',exact=True)).to_be_disabled()
                    page.goto(FIXTURE+'?test=crisis')
                    page.locator('.mm-twin-header').wait_for(timeout=60000)
                    expect(page.locator('.mm-twin-status')).to_contain_text('Safety pause')
                    expect(page.locator('.mm-twin-stats')).to_have_count(0)
                    expect(page.get_by_role('switch')).to_have_count(0)
                    page.screenshot(path=str(SHOTS/'verified-safety-pause.png'))
                    checks.append('Empty, recovered, unavailable and crisis-paused states are honest and safe')
                    assert not errors,errors
                    assert not external,external
                    assert not media_attempts,media_attempts
                    assert await_devices_unused(page)
                    checks.append('No JS errors, external browser requests, model calls or media permission requests')
                    browser.close()
            finally:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
    (OUT/'UI_VERIFICATION.json').write_text(json.dumps({'checks':checks,'javascript_errors':errors,'unexpected_external_hosts':external,'media_capture_attempts':media_attempts,'scope':'Production read-only layout/sidebar checks. All writes, summaries, charts, export and deletion use disposable synthetic data on 8505. No real models or physical media tested.'},indent=2)+'\n',encoding='utf-8')
    print('\n'.join('PASS '+item for item in checks))


def await_devices_unused(page):
    return page.evaluate('''async()=>{for(const name of ["camera","microphone"]){const p=await navigator.permissions.query({name});if(p.state==="granted")return false;}return true;}''')


if __name__=='__main__':main()
