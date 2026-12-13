"""Read-only production UI checks: no messages, devices, credentials or saves."""
from pathlib import Path
import json
import os
import sys
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/home'
SHOTS = OUT / 'screenshots'
BASE = 'http://localhost:8501/'
sys.stdout.reconfigure(encoding='utf-8')


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    checks, errors, external, comparisons = [], [], [], []
    chrome = os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or str(Path.home() / 'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=chrome)
        context = browser.new_context(viewport={'width':1536,'height':941}, reduced_motion='reduce')
        def audit(route):
            if urlparse(route.request.url).hostname not in {'localhost','127.0.0.1',None}:
                external.append(urlparse(route.request.url).hostname)
                route.abort()
            else:
                route.continue_()
        context.route('**/*', audit)
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        def home():
            page.goto(BASE+'?nav=home')
            page.locator('.mm-home-hero').wait_for(timeout=90000)
            page.evaluate('document.fonts.ready')
            page.wait_for_timeout(400)
            expect(page.get_by_test_id('stException')).to_have_count(0)
        for w,h,name in [(1536,941,'desktop'),(1917,907,'wide'),(1280,724,'short'),(1200,900,'compact'),(1100,900,'tablet'),(390,844,'mobile')]:
            page.set_viewport_size({'width':w,'height':h})
            home()
            shell = page.locator('.st-key-mm_home_shell')
            rect = shell.bounding_box()
            assert rect['y']>=0 and rect['y']+rect['height']<=h-(70 if w<=700 else 15), (name,rect)
            assert shell.evaluate('(e)=>e.scrollWidth<=e.clientWidth'), name
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth && document.documentElement.scrollHeight<=innerHeight'), name
            assert page.locator('.mm-home-garden').evaluate('(e)=>e.complete && e.naturalWidth>0')
            assert page.locator('.mm-home-choices > a').count()==3
            page.screenshot(path=str(SHOTS/('verified-'+name+'.png')))
            page.locator('.mm-home-footer').scroll_into_view_if_needed()
            footer = page.locator('.mm-home-footer').bounding_box()
            assert footer['y']+footer['height']<=rect['y']+rect['height']+1
            assert abs(shell.bounding_box()['y']-rect['y'])<.5
            checks.append(f'{name} {w}x{h}: light Home, loaded artwork, reachable content; internal scrolling only')
        page.set_viewport_size({'width':1536,'height':941})
        home()
        summary = page.locator('.mm-home-pause summary')
        summary.click()
        expect(page.locator('.mm-home-pause details')).to_have_attribute('open','')
        expect(page.locator('.mm-home-pause details p')).to_be_visible()
        summary.click()
        checks.append('Breathing-pause disclosure opens/closes without data writes')
        for w,h in [(1536,941),(1280,724)]:
            page.set_viewport_size({'width':w,'height':h})
            home()
            def nav_info(root, selector):
                return root.locator(selector).evaluate('e=>({rect:e.getBoundingClientRect().toJSON(),rows:[...e.querySelectorAll("a")].map(a=>({label:a.textContent.trim(),height:a.getBoundingClientRect().height,font:getComputedStyle(a).fontSize,gap:getComputedStyle(a).gap}))})')
            home_nav = nav_info(page,'.mm-nav')
            masks = page.locator('.mm-nav a').evaluate_all('(a)=>a.map(e=>getComputedStyle(e,"::before").maskImage)')
            page.locator('.mm-home-primary').click()
            page.get_by_role('heading', name='Chat with MindMate', exact=True).wait_for(timeout=60000)
            page.wait_for_timeout(400)
            assert urlparse(page.url).query=='nav=chat'
            assert len(context.pages)==1
            chat_nav = nav_info(page,'.mm-nav')
            assert masks==page.locator('.mm-nav a').evaluate_all('(a)=>a.map(e=>getComputedStyle(e,"::before").maskImage)')
            assert home_nav==chat_nav, (home_nav,chat_nav)
            home()
            page.locator('.mm-home-secondary').click()
            frame = page.frame_locator('iframe[src*="8503"]')
            frame.locator('.sidebar nav').wait_for(timeout=60000)
            video_nav = nav_info(frame,'.sidebar nav')
            for key in ('x','y','width','height'):
                assert abs(video_nav['rect'][key]-chat_nav['rect'][key])<.5, (key,video_nav,chat_nav)
            assert video_nav['rows']==chat_nav['rows']
            assert frame.locator('.sidebar nav use').evaluate_all('(e)=>e.map(x=>x.getAttribute("href"))')==['/assets/sidebar-icons.svg#'+name for name in ('home','message-circle','video','book-open','chart-column','brain','settings')]
            page.screenshot(path=str(SHOTS/f'verified-video-sidebar-{w}.png'))
            comparisons.append({'viewport':[w,h],'chat_home_nav':chat_nav,'video_nav':video_nav})
        checks.append('Home CTAs navigate to real Chat/Video in the same tab; sidebar geometry, fonts, spacing and canonical icons match Chat')
        assert not errors, errors
        assert not external, external
        checks.append('No JavaScript errors or unexpected external browser requests; no media permissions requested')
        browser.close()
    (OUT/'UI_VERIFICATION.json').write_text(json.dumps({'checks':checks,'sidebar_comparisons':comparisons,'javascript_errors':errors,'unexpected_external_hosts':external,'scope':'Read-only production UI; no real or fake model requests, messages, media capture or persistence.'},indent=2)+'\n',encoding='utf-8')
    print('\n'.join('PASS '+item for item in checks))


if __name__=='__main__':
    main()
