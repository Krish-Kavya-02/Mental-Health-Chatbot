"""Local-only browser inspection helper (no provider calls)."""
from pathlib import Path
import json
import sys
sys.stdout.reconfigure(encoding='utf-8')
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / 'artifacts/chat/screenshots'
SHOTS.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=str(Path.home() / 'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe'), headless=True)
    page = browser.new_page(viewport={"width": 1672, "height": 941}, device_scale_factor=1)
    page.goto('http://127.0.0.1:8501/?fixture=reference', wait_until='domcontentloaded')
    page.get_by_role('heading', name='Chat with MindMate', exact=True).wait_for(timeout=90000)
    page.wait_for_timeout(2500)
    page.screenshot(path=str(SHOTS / 'after-repair.png'), full_page=True)
    print(page.locator('body').inner_text()[-7000:])
    print(json.dumps(page.evaluate('''() => ['.st-key-mm_chat_panel','.st-key-mm_header','.st-key-mm_workspace','.st-key-mm_badge','.st-key-mm_right_rail','.st-key-mm_notes_card','.st-key-mm_thread','.mm-message-bubble','.mm-chat-heading h1','.st-key-mm_suggestions button p','[data-testid="stChatInput"]','.mm-chat-top-spacer'].map(s=>{let e=document.querySelector(s),c=getComputedStyle(e); return {s,tag:e.getAttribute('data-testid'),font:c.fontFamily,fontSize:c.fontSize,height:c.height,gap:c.gap,flex:c.flex,rect:e.getBoundingClientRect().toJSON(),children:[...e.children].map(x=>[x.tagName,x.getAttribute('data-testid'),x.className])}})''')))
    print(page.evaluate("document.fonts.check('16px Inter')"))
    print(page.locator('.st-key-mm_thread').evaluate('(e)=>{let a=[];for(let i=0;e&&i<8;i++,e=e.parentElement)a.push([e.getAttribute(\"data-testid\"),e.className,getComputedStyle(e).display,getComputedStyle(e).height,getComputedStyle(e).flex]);return a}'))
    browser.close()
