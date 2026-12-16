"""2025 top-up: annual HS6 imports of five buyers from their main suppliers, 2024 and 2025 (UN Comtrade, your key).
2024 is fetched too so 2025 can be chain-linked to BACI. ~10-20 requests. Output: data_episodes/annual_2024_2025.csv"""
import csv, json, os, time, urllib.request, urllib.parse, urllib.error
HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
OUT = os.path.join(HERE, "data", "episodes"); CACHE = os.path.join(OUT, "cache_annual"); os.makedirs(CACHE, exist_ok=True)
LOG = os.path.join(HERE, "get_2025_progress.txt")
BASE = "https://comtradeapi.un.org/data/v1/get/C/A/HS?"
PARTNERS = {"682": [0, 48, 56, 76, 124, 156, 250, 276, 356, 360, 372, 380, 392, 400, 410, 458, 490, 512, 528, 616, 643, 702, 704, 724, 752, 756, 764, 784, 792, 818, 826, 842], "410": [0, 36, 76, 124, 152, 156, 250, 276, 356, 360, 364, 368, 380, 392, 414, 458, 484, 490, 512, 528, 608, 634, 643, 682, 702, 704, 724, 756, 764, 784, 826, 842], "156": [0, 24, 36, 76, 124, 152, 250, 276, 344, 356, 360, 364, 368, 380, 392, 410, 414, 458, 490, 512, 604, 608, 643, 682, 702, 704, 710, 756, 764, 784, 826, 842], "634": [0, 36, 40, 48, 56, 76, 124, 156, 250, 276, 356, 360, 380, 392, 410, 414, 458, 484, 490, 512, 528, 682, 702, 704, 724, 752, 756, 764, 784, 792, 818, 826, 842], "12": [0, 32, 40, 48, 56, 76, 124, 156, 250, 276, 356, 360, 380, 392, 410, 528, 554, 616, 620, 643, 682, 724, 752, 756, 784, 788, 792, 804, 818, 826, 842, 858]}
def log(m):
    line = time.strftime("%H:%M:%S ") + m; print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")
def read_key():
    for n in ("comtrade_key.txt", "comtrade_key.txt.txt"):
        p = os.path.join(HERE, n)
        if os.path.exists(p):
            k = open(p, encoding="utf-8-sig").read().strip()
            if k: return k
    raise SystemExit("API key file not found")
def call(key, name, **params):
    path = os.path.join(CACHE, name + ".json")
    if os.path.exists(path):
        js = json.load(open(path, encoding="utf-8"))
        if js.get("data"): return js
    params.update(customsCode="C00", motCode=0, partner2Code=0, maxRecords=100000, includeDesc="false", flowCode="M", cmdCode="AG6")
    url = BASE + urllib.parse.urlencode(params)
    for k in range(6):
        try:
            req = urllib.request.Request(url, headers={"Ocp-Apim-Subscription-Key": key, "User-Agent": "research-data-pull/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r: js = json.loads(r.read().decode("utf-8"))
            json.dump(js, open(path, "w", encoding="utf-8")); time.sleep(1.5); return js
        except urllib.error.HTTPError as e:
            if e.code in (401, 403): raise SystemExit("Key rejected (HTTP %d)" % e.code)
            time.sleep(60 if e.code == 429 else 5 * (k + 1))
        except Exception: time.sleep(5 * (k + 1))
    log("FAILED " + name); return {"data": []}
def main():
    open(LOG, "w").close(); key = read_key(); rows = []
    for rep, parts in PARTNERS.items():
        chunks = [parts[i:i + 8] for i in range(0, len(parts), 8)]
        for y in (2024, 2025):
            for ci, ch in enumerate(chunks):
                js = call(key, "%s_%d_%d" % (rep, y, ci), reporterCode=rep, period=y, partnerCode=",".join(map(str, ch)))
                n = len(js.get("data") or [])
                for q in js.get("data") or []:
                    rows.append([q.get("reporterCode"), q.get("partnerCode"), q.get("period"), q.get("cmdCode"), q.get("primaryValue"), q.get("netWgt")])
                log("reporter %s %d chunk %d: %d rows%s" % (rep, y, ci, n, " (LIMIT HIT)" if n >= 100000 else ""))
    with open(os.path.join(OUT, "annual_2024_2025.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["reporter", "partner", "year", "hs6", "value_usd", "netwgt_kg"]); w.writerows(rows)
    log("rows: %d" % len(rows)); log("DONE")
if __name__ == "__main__":
    try: main()
    except SystemExit as e: log("STOPPED: %s" % e)
    except Exception as e: log("FATAL %r" % e); raise
