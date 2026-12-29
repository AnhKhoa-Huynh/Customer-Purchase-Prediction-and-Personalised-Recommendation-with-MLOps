"""End-to-end verification of the local static dashboard using Chromium.

This script is optional (install Playwright and Chromium). It is not a claim
of human user testing.
"""
from pathlib import Path
import json,subprocess,sys,time,urllib.request
from playwright.sync_api import sync_playwright
def run(root):
    port=8036
    proc=subprocess.Popen([sys.executable,"-m","http.server",str(port),"--bind","127.0.0.1","--directory",str(root/"docs")],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        base=f"http://127.0.0.1:{port}"
        for _ in range(40):
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(base,timeout=2):break
            except OSError:time.sleep(.25)
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,args=["--no-sandbox","--disable-dev-shm-usage"])
            errors=[]
            page=browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto(base,wait_until="networkidle")
            assert page.locator("#kpis .card").count()==3
            assert page.locator("#class tr").count()==2
            before=page.locator("#budgetrows").inner_text()
            page.locator("#budget").select_option("500")
            after=page.locator("#budgetrows").inner_text()
            assert before!=after and "£" in after
            imgs=page.locator("img").evaluate_all("(els) => els.map(e => ({src:e.getAttribute('src'),loaded:e.complete && e.naturalWidth>0}))")
            assert all(i["loaded"] for i in imgs),imgs
            page.screenshot(path=str(root/"docs/figures/dashboard-desktop.png"),full_page=False)
            page.set_viewport_size({"width":390,"height":844});page.reload(wait_until="networkidle")
            responsive=page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            assert responsive,"Mobile horizontal overflow"
            page.screenshot(path=str(root/"docs/figures/dashboard-mobile.png"),full_page=False)
            assert not errors,errors
            browser.close()
        out={"desktop":True,"mobile":True,"budget_selection_changes_table":True,"all_images_loaded":imgs,"no_javascript_errors":not errors,"mobile_no_page_overflow":responsive,"method":"automated local Chromium browser test, not participant testing"}
        (root/"artifacts/dashboard_test.json").write_text(json.dumps(out,indent=2))
    finally:proc.terminate();proc.wait(timeout=5)
if __name__=="__main__":run(Path(".").resolve())
