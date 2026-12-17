"""Automated browser tests for the dashboard prototype (12 test cases).
Setup:  pip install -r requirements-dev.txt && playwright install chromium
Run  :  python tests/run_dashboard_tests.py     (from the repo root)
Time is fast-forwarded with the dashboard's built-in demo.step() so each scenario settles quickly."""
import json, pathlib, sys
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
URL = (ROOT / "dashboard" / "index.html").as_uri()
results = []

def check(tc, name, expected, actual, ok):
    results.append({"id": tc, "case": name, "expected": expected, "actual": actual, "result": "PASS" if ok else "FAIL"})

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1200, "height": 700}); pg.goto(URL)
    g = lambda i: pg.inner_text("#" + i).strip()
    pg.evaluate("demo.pause()")
    # Report 1: display and simulation control
    tiles, canv = pg.locator(".kpis .card").count(), pg.locator("canvas").count()
    check("1.1", "Open dashboard", "5 status tiles, 4 sensor charts, simulated-data badge", f"{tiles} tiles, {canv} charts, badge '{pg.inner_text('.badge')}'", tiles == 5 and canv == 4)
    pg.evaluate("demo.set('normal'); demo.step(80)")
    check("1.2", "Normal scenario", "ACCEPTABLE, no alerts", f"{g('kCond')}, vibration {g('vV')}, alerts {g('kAl')}", g("kCond") == "ACCEPTABLE" and g("kAl") == "0")
    p2 = b.new_page(viewport={"width": 1200, "height": 700}); p2.goto(URL); p2.evaluate("demo.step(5)")
    p2.click("#pause"); a = (p2.inner_text("#vV"), p2.inner_text("#kTime")); p2.wait_for_timeout(2600)
    c = (p2.inner_text("#vV"), p2.inner_text("#kTime"))
    check("1.3", "Pause", "Readings stop updating", f"{a} -> {c}", a == c)
    p2.click("#pause"); p2.wait_for_timeout(2600); d = (p2.inner_text("#vV"), p2.inner_text("#kTime"))
    check("1.4", "Resume", "Readings update again", f"{c} -> {d}", d != c)
    # Report 2: condition levels
    pg.reload(); pg.evaluate("demo.pause(); demo.set('normal'); demo.step(80)")
    check("2.1", "Normal level", "ACCEPTABLE", f"{g('kCond')}, RUL {g('kRul')}", g("kCond") == "ACCEPTABLE")
    pg.evaluate("demo.set('degrading'); demo.step(60)")
    check("2.2", "Degrading level", "CRITICAL", f"{g('kCond')}, RUL {g('kRul')}, anomaly {g('kAn')}", g("kCond") == "CRITICAL")
    probs_c = pg.inner_text("#probs"); first = pg.locator("#alerts .pill").first.inner_text()
    check("3.1", "Critical alert raised", "CRITICAL alert row with Acknowledge button", f"newest alert {first}", first == "CRITICAL" and pg.locator("#alerts .btn").count() > 0)
    pg.evaluate("demo.set('fault'); demo.step(60)")
    check("2.3", "Fault level", "ALARM, RUL 0", f"{g('kCond')}, RUL {g('kRul')}", g("kCond") == "ALARM" and g("kRul").startswith("0"))
    probs_a = pg.inner_text("#probs"); pills = pg.locator("#alerts .pill").all_inner_texts()
    check("3.2", "Alarm alert raised", "ALARM alert added", f"alerts (newest first): {pills}", pills[0] == "ALARM")
    pg.evaluate("demo.ack()"); pg.wait_for_timeout(100)
    row = pg.locator("#alerts tr").first.inner_text(); log = pg.locator("#mlog tr").first.inner_text()
    check("3.3", "Acknowledge alert", "Status Acknowledged, maintenance log entry added", f"{' '.join(row.split())} | log: {' '.join(log.split())}", "Acknowledged" in row and "No maintenance" not in log)
    pg.evaluate("demo.set('normal'); demo.step(120)"); probs_n = pg.inner_text("#probs")
    check("2.4", "Return to normal", "ACCEPTABLE again", g("kCond"), g("kCond") == "ACCEPTABLE")
    check("3.4", "Predicted-problems panel", "Text changes with each level",
          "Acceptable / Critical / Alarm texts differ", "No abnormal" in probs_n and "Rising vibration" in probs_c and "Vibration above" in probs_a)
    b.close()

(ROOT / "docs").mkdir(exist_ok=True)
json.dump(results, open(ROOT / "docs" / "test_results.json", "w"), indent=2)
for r in results: print(f'{r["id"]:>4} {r["result"]}  {r["case"]}: {r["actual"]}')
passed = sum(r["result"] == "PASS" for r in results); print(f"\n{passed}/{len(results)} passed")
sys.exit(0 if passed == len(results) else 1)
