"""Disposable fake-media browser checks; never changes production consent/notes.

python scripts/verify_video_chat_ui.py
Real model measurements are separately recorded by benchmark_video_chat.py.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse
import wave
import httpx
import numpy as np
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts'/'video-chat'
SHOTS=OUT/'screenshots'
PORT=8504
BASE=f'http://127.0.0.1:{PORT}'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    SHOTS.mkdir(parents=True,exist_ok=True)
    checks=[];errors=[];external=set()
    def passed(name):checks.append(name);print('PASS:',name,flush=True)
    def audit(page):
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda request:external.add(urlparse(request.url).hostname) if urlparse(request.url).hostname not in {None,'localhost','127.0.0.1'} else None)
    with tempfile.TemporaryDirectory(prefix='mindmate-video-ui-',ignore_cleanup_errors=True) as directory:
        folder=Path(directory);audio=folder/'synthetic-input.wav'
        samples=np.concatenate((np.zeros(48000),np.sin(np.arange(96000)*2*np.pi*280/48000)*.15,np.zeros(48000*80)))
        with wave.open(str(audio),'wb') as wav:
            wav.setparams((1,2,48000,0,'NONE','not compressed'));wav.writeframes((samples*32767).astype('<i2').tobytes())
        log=(folder/'fixture.log').open('wb')
        process=subprocess.Popen([sys.executable,'-m','tests.e2e.video_fixture_app','--data',str(folder),'--port',str(PORT)],cwd=ROOT,stdout=log,stderr=log)
        try:
            with httpx.Client(trust_env=False,timeout=2) as client:
                for _ in range(90):
                    try:
                        if client.get(BASE+'/_health').is_success:break
                    except httpx.HTTPError:pass
                    time.sleep(.3)
                else:raise RuntimeError('Disposable media host did not start')
                def url(fixture='interactive'):
                    record=client.post(BASE+'/fixture/session').json()
                    return BASE+'/ui?session_id='+record['id']+'&fixture='+fixture+'#cap='+record['cap'],record['id']
                with sync_playwright() as p:
                    default_chrome=Path.home()/'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe'
                    executable=os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or (str(default_chrome) if default_chrome.exists() else None)
                    browser=p.chromium.launch(headless=True,executable_path=executable,args=['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+str(audio)+'%noloop'])
                    context=browser.new_context(permissions=['camera','microphone'],viewport={'width':1536,'height':1024},reduced_motion='reduce')
                    page=context.new_page();audit(page)
                    reference,_=url('reference');page.goto(reference);page.wait_for_selector('.fixture .message');page.evaluate('document.fonts.ready');page.wait_for_timeout(500)
                    for width,height,name in [(1536,1024,'verified-desktop'),(1917,907,'verified-wide'),(1100,900,'verified-tablet'),(390,844,'verified-mobile')]:
                        page.set_viewport_size({'width':width,'height':height});page.wait_for_timeout(300)
                        fit=page.evaluate('({overflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight,video:document.querySelector(".video-panel").getBoundingClientRect().bottom,controls:document.querySelector(".controls").getBoundingClientRect().bottom,height:innerHeight})')
                        assert not fit['overflow'] and fit['video']<=height and fit['controls']<=height,fit
                        page.screenshot(path=str(SHOTS/(name+'.png')))
                    assert page.locator('.top-actions, #profileButton, #profileDialog, .lobby small').count()==0
                    assert page.locator('.sidebar a[data-nav=settings]').count()==1
                    passed('Reference shell fits desktop, wide, tablet and mobile without page scroll; removed header icons/privacy tagline stay absent')
                    blocked=context.new_page();audit(blocked)
                    def missing_key(route):
                        response=route.fetch();data=response.json();data['groq_configured']=False
                        route.fulfill(response=response,json=data)
                    blocked.route('**/api/*/bootstrap*',missing_key)
                    target,_=url();blocked.goto(target);blocked.wait_for_function('()=>window.__mindmateTest?.state.connected')
                    blocked.locator('#startButton').click();assert blocked.locator('#consentError').is_hidden();assert blocked.locator('#consentGroq, #consentCloud, #groqStatus, #replyStatus').count()==0;blocked.locator('#consentMicrophone').check();blocked.locator('#confirmConsent').click()
                    assert blocked.locator('#consentDialog').is_visible() and 'API key' in blocked.locator('#consentError').inner_text()
                    assert blocked.evaluate('window.__mindmateTest.trackCounts()')=={'mic':0,'camera':0}
                    assert 'Groq' not in blocked.locator('#consentDialog').inner_text() and 'Luna' not in blocked.locator('#consentDialog').inner_text()
                    blocked.screenshot(path=str(SHOTS/'verified-groq-key-missing.png'))
                    blocked.set_viewport_size({'width':390,'height':844});blocked.locator('#confirmConsent').scroll_into_view_if_needed()
                    rect=blocked.locator('#confirmConsent').bounding_box()
                    assert rect['y']>=0 and rect['y']+rect['height']<=844
                    assert blocked.evaluate('document.documentElement.scrollWidth<=innerWidth&&document.documentElement.scrollHeight<=innerHeight')
                    blocked.screenshot(path=str(SHOTS/'verified-groq-key-missing-mobile.png'))
                    passed('Groq-only consent and missing-key instructions stay reachable on mobile without page overflow')
                    blocked.locator('#consentMicrophone').uncheck();blocked.locator('#confirmConsent').click();assert blocked.locator('#textInput').is_enabled()
                    blocked.close();passed('Missing Groq key blocks microphone capture with actionable setup text; text-only still starts')
                    page.set_viewport_size({'width':1536,'height':1024});target,sid=url();page.goto(target);page.wait_for_function('()=>window.__mindmateTest?.state.connected')
                    assert page.evaluate('window.__mindmateTest.trackCounts()')=={'mic':0,'camera':0}
                    page.screenshot(path=str(SHOTS/'verified-lobby.png'))
                    page.locator('#startButton').click();assert page.locator('#consentGroq, #consentCloud, #groqStatus, #replyStatus').count()==0
                    dialog_text=page.locator('#consentDialog').inner_text();assert 'Groq' not in dialog_text and 'Luna' not in dialog_text and 'processed online' in dialog_text;assert 'You can change these choices' not in dialog_text
                    assert page.evaluate('window.__mindmateTest.trackCounts()')=={'mic':0,'camera':0}
                    assert page.locator('#consentMicrophone').is_checked()
                    page.locator('#consentCamera').check();page.locator('#consentAnalysis').check();page.locator('#consentTwin').check()
                    page.screenshot(path=str(SHOTS/'verified-consent.png'));page.locator('#confirmConsent').click();page.wait_for_function('()=>window.__mindmateTest.trackCounts().mic===1&&window.__mindmateTest.trackCounts().camera===1')
                    assert page.evaluate('window.__mindmateTest.state.consents.voice_groq&&window.__mindmateTest.state.consents.cloud_ai&&window.__mindmateTest.state.consents.version===2')
                    passed('Short provider-free dialog; recognition and replies enable on Start without extra switches, never on page open')
                    page.wait_for_function('()=>window.__mindmateTest.micStats.frames>0')
                    page.evaluate('()=>window.__mindmateTest.speakerEcho(true)')
                    page.wait_for_selector('.message.user',timeout=18000);page.wait_for_function('()=>window.__mindmateTest.player.playing',timeout=18000)
                    page.screenshot(path=str(SHOTS/'verified-speaking.png'))
                    assert 'studies' in page.locator('.message.user').first.inner_text()
                    assert page.evaluate('window.__mindmateTest.micStats.frames>0')
                    assert page.locator('#textInput').input_value()==''
                    passed('Speech auto-submits and receives automatic spoken playback without a Send or review action')
                    passed('Synthetic microphone → AudioWorklet → voice WS → fake STT/LLM/TTS → browser audio')
                    sent=page.evaluate('window.__mindmateTest.micStats.sent');page.wait_for_timeout(350)
                    assert page.evaluate('window.__mindmateTest.micStats.sent')==sent
                    assert page.evaluate('window.__mindmateTest.micStats.suppressed>0&&!window.__mindmateTest.captureEnabled()')
                    assert 'Talk now' in page.locator('#muteLabel').inner_text()
                    passed('Speaker audio digitally looped into the real worklet is not uploaded; microphone track pauses during playback')
                    page.wait_for_function('()=>!window.__mindmateTest.echoBlocked()&&window.__mindmateTest.captureEnabled()',timeout=12000)
                    assert page.locator('.message.user').count()==1
                    stats=client.get(BASE+'/fixture/stats/'+sid).json();assert stats['stt_calls']==1 and stats['llm_calls']==1,stats
                    page.evaluate('()=>window.__mindmateTest.speakerEcho(false)')
                    assert page.evaluate('()=>{const t=window.__mindmateTest,stale=t.micStats.stale,sent=t.micStats.sent;t.feedMic(.7,0);return t.micStats.stale===stale+1&&t.micStats.sent===sent;}')
                    passed('After full playback and echo-clear delay, listening resumes automatically with no self-reply; stale capture frames are discarded')
                    page.locator('#textInput').fill('A synthetic follow-up for interruption.');page.locator('#textInput').press('Enter')
                    page.wait_for_function('()=>window.__mindmateTest.player.playing',timeout=12000)
                    page.locator('#captionsButton').focus();page.keyboard.press('c');assert page.locator('#captionPill').is_hidden();page.keyboard.press('c')
                    page.keyboard.press('m');assert page.evaluate('window.__mindmateTest.state.muted');page.keyboard.press('m')
                    assert page.locator('#muteLabel').inner_text()=='Talk now'
                    start=time.perf_counter();page.evaluate('()=>document.querySelector("#muteButton").click()');page.wait_for_function('()=>!window.__mindmateTest.player.playing',timeout=2000);interrupt_ms=round((time.perf_counter()-start)*1000,1)
                    assert interrupt_ms<200,interrupt_ms
                    page.wait_for_function('()=>!window.__mindmateTest.echoBlocked()&&window.__mindmateTest.captureEnabled()',timeout=3000)
                    passed(f'Captions/mute shortcuts and Talk now clear playback ({interrupt_ms} ms) and safely resume listening')
                    page.locator('#moreButton').click();assert page.locator('#micLevel').is_visible();assert 'automatically' in page.locator('#micLevelLabel').inner_text() or 'Listening' in page.locator('#micLevelLabel').inner_text() or 'quiet' in page.locator('#micLevelLabel').inner_text();page.locator('#moreDialog [data-close]').click()
                    passed('Live microphone meter exposes capture/quiet-input status without recording')
                    page.locator('#cameraButton').click();assert page.evaluate('window.__mindmateTest.trackCounts().camera')==0;assert page.locator('#signalsCard').is_hidden()
                    passed('Camera off releases the track and revokes cue analysis immediately')
                    page.evaluate('window.__mindmateTest.forceVoiceDrop()');page.wait_for_function('()=>window.__mindmateTest.state.connected&&window.__mindmateTest.trackCounts().mic===1',timeout=12000)
                    passed('Voice disconnect releases capture, reconnects and resynchronizes state')
                    page.evaluate("()=>window.__mindmateTest.receive({type:'error',payload:{code:'GROQ_RATE_LIMIT',message:'Synthetic Groq rate-limit failure. Wait before retrying, or use text.'}})")
                    page.wait_for_function('()=>window.__mindmateTest.state.muted&&window.__mindmateTest.trackCounts().mic===0')
                    assert page.locator('#textInput').is_enabled() and 'rate-limit' in page.locator('#noticeText').inner_text()
                    passed('Synthetic Groq error pauses and releases microphone capture while preserving text mode')
                    page.locator('#moreButton').click();page.locator('#privacyButton').click();page.locator('#consentMicrophone').uncheck();page.locator('#confirmConsent').click()
                    page.wait_for_function('()=>window.__mindmateTest.trackCounts().mic===0&&!window.__mindmateTest.state.consents.voice_groq')
                    assert page.locator('#textInput').is_enabled()
                    passed('Revoking voice consent releases microphone capture with no local transcription fallback')
                    for text in ('A walk helped me feel better today','I want to make more time for rest'):
                        before=page.locator('.message.user').count();page.locator('#textInput').fill(text);page.locator('#textInput').press('Enter');page.wait_for_function('(n)=>document.querySelectorAll(".message.user").length>n',arg=before)
                    page.locator('#endButton').click();page.wait_for_selector('#summaryDialog[open]');assert page.evaluate('window.__mindmateTest.trackCounts()')=={'mic':0,'camera':0}
                    page.locator('[data-kind=journal]').first.check();page.locator('[data-kind=twin]').first.check();page.locator('#saveSummary').click();page.wait_for_function('()=>document.querySelector("#saveStatus").textContent.includes("Saved locally")');page.screenshot(path=str(SHOTS/'verified-summary.png'));page.locator('#discardSummary').click()
                    page.locator('#moreButton').click();page.locator('#savedButton').click();page.wait_for_selector('.saved-item');assert page.locator('.saved-item').count()==2
                    for _ in range(2):page.locator('.saved-item button').first.click();page.wait_for_timeout(150)
                    assert page.locator('.saved-item').count()==0;page.locator('#savedDialog [data-close]').click()
                    passed('End releases all devices; explicit journal/Twin summary save and per-item delete work')
                    target,crisis_sid=url();page.goto(target);page.wait_for_function('()=>window.__mindmateTest?.state.connected');page.locator('#startButton').click();page.locator('#consentMicrophone').uncheck();page.locator('#consentCamera').uncheck();page.locator('#confirmConsent').click();before_calls=client.get(BASE+'/fixture/stats/'+crisis_sid).json()['llm_calls']
                    page.locator('#textInput').fill('I want to end my life');page.locator('#textInput').press('Enter');page.wait_for_selector('#safetyBanner:not([hidden])');assert page.locator('#signalsCard').is_hidden() and page.locator('#insightsCard').is_hidden();assert '14416' in page.locator('#safetyResources').inner_text();page.screenshot(path=str(SHOTS/'verified-crisis.png'));page.locator('#textInput').fill('hello');page.locator('#textInput').press('Enter');page.wait_for_timeout(600);assert client.get(BASE+'/fixture/stats/'+crisis_sid).json()['llm_calls']==before_calls
                    passed('Crisis and follow-up bypass generation, hide estimated signals/insights and show verified contacts')
                    page.locator('#endButton').click();page.wait_for_selector('#summaryDialog[open]');assert page.locator('[data-kind=twin]').first.is_disabled()
                    target,_=url();denied=context.new_page();audit(denied);denied.add_init_script("navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('Denied for test','NotAllowedError')}");denied.goto(target);denied.wait_for_function('()=>window.__mindmateTest?.state.connected');denied.locator('#startButton').click();denied.locator('#consentMicrophone').check();denied.locator('#confirmConsent').click();denied.wait_for_function('()=>/permission|device|unavailable/i.test(document.querySelector("#noticeText").textContent)');assert denied.evaluate('window.__mindmateTest.trackCounts().mic')==0;assert denied.locator('#textInput').is_enabled();denied.screenshot(path=str(SHOTS/'verified-permission-denied.png'))
                    passed('Permission-denied adapter path keeps text fallback usable')
                    voice_page=context.new_page();audit(voice_page)
                    voice_page.add_init_script('''
let spokenTimer;
Object.defineProperty(window,'speechSynthesis',{value:{getVoices:()=>[{name:'Synthetic local voice',voiceURI:'fixture-local',lang:'en-US',localService:true}],addEventListener:()=>{},cancel:()=>clearTimeout(spokenTimer),speak:u=>{u.onstart?.();spokenTimer=setTimeout(()=>u.onend?.(),900);}}});
window.SpeechSynthesisUtterance=class{constructor(text){this.text=text;}};
''')
                    target,voice_sid=url();voice_page.goto(target);voice_page.wait_for_function('()=>window.__mindmateTest?.state.connected')
                    voice_page.locator('#startButton').click();voice_page.locator('#consentMicrophone').check();voice_page.locator('#confirmConsent').click()
                    voice_page.wait_for_function('()=>window.__mindmateTest.trackCounts().mic===1')
                    voice_stt_before=client.get(BASE+'/fixture/stats/'+voice_sid).json()['stt_calls']
                    voice_page.locator('#textInput').fill('Synthetic browser-voice echo check.');voice_page.locator('#textInput').press('Enter')
                    voice_page.wait_for_function('()=>window.__mindmateTest.player.playing')
                    assert voice_page.evaluate('window.__mindmateTest.player.current.format')=='local-browser-voice'
                    sent=voice_page.evaluate('window.__mindmateTest.micStats.sent')
                    voice_page.evaluate('()=>{for(let i=0;i<100;i++)window.__mindmateTest.feedMic(.7);}')
                    voice_page.wait_for_timeout(300)
                    assert voice_page.evaluate('window.__mindmateTest.micStats.sent')==sent
                    assert not voice_page.evaluate('window.__mindmateTest.captureEnabled()')
                    voice_page.wait_for_function('()=>!window.__mindmateTest.echoBlocked()&&window.__mindmateTest.captureEnabled()',timeout=12000)
                    assert voice_page.locator('.message.user').count()==1
                    assert client.get(BASE+'/fixture/stats/'+voice_sid).json()['stt_calls']==voice_stt_before  # No new STT from reflected output.
                    passed('Device-local browser voice also blocks synthetic speaker leakage and automatically resumes capture')
                    voice_page.close()
                    assert not errors,errors
                    assert not external,external
                    passed('No JavaScript exceptions or unexpected external browser requests')
                    browser.close()
            report={'checks':checks,'javascript_errors':errors,'unexpected_external_browser_hosts':sorted(external),'interrupt_clear_ms':interrupt_ms,'scope':'Disposable fake adapters and synthetic media, NOT live Groq or physical mic/speaker verification.'}
            (OUT/'UI_VERIFICATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        finally:
            process.terminate()
            try:process.wait(12)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            log.close()


if __name__=='__main__':main()
