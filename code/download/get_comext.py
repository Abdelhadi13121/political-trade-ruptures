"""Monthly exports to Algeria by product chapter, from Eurostat Comext (no key, fast).
Spain and four other EU exporters to Algeria, plus Spain's exports to comparison destinations.
Standard library only; resumable. Output: data_alg_esp/comext_monthly.csv ; progress file ends with DONE."""
import csv, json, os, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
OUT = os.path.join(HERE, "data", "algeria"); CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
LOG = os.path.join(HERE, "get_comext_progress.txt")
BASE = "https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-045409?"
CH = ["%02d" % i for i in range(1, 98) if i != 77]
JOBS = []
for rep in ["ES", "FR", "IT", "PT", "DE"]:            # exporters to Algeria, by chapter
    JOBS += [(rep, "DZ", p) for p in CH + ["TOTAL"]]
for par in ["TN", "EG", "TR", "LY", "SA", "AE", "NG", "SN", "IL", "JO", "ZA", "MR"]:   # Spain's other destinations
    JOBS += [("ES", par, p) for p in CH + ["TOTAL"]]


def log(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(job):
    rep, par, prod = job
    path = os.path.join(CACHE, "%s_%s_%s.json" % (rep, par, prod))
    if os.path.exists(path):
        return job, json.load(open(path, encoding="utf-8"))
    q = dict(format="JSON", freq="M", reporter=rep, partner=par, product=prod, flow=2,
             indicators="VALUE_IN_EUROS", sinceTimePeriod="2017-01")
    url = BASE + urllib.parse.urlencode(q)
    for k in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-pull/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                js = json.loads(r.read().decode("utf-8"))
            json.dump(js, open(path, "w", encoding="utf-8"))
            return job, js
        except Exception as e:
            err = repr(e)
            time.sleep(2 * (k + 1))
    return job, {"error": err}


def main():
    open(LOG, "w").close()
    log("jobs: %d" % len(JOBS))
    rows, bad, n = [], 0, 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for (rep, par, prod), js in ex.map(fetch, JOBS):
            n += 1
            if "value" not in js:
                bad += 1
            else:
                idx = js["dimension"]["time"]["category"]["index"]
                inv = {v: k for k, v in idx.items()}
                for pos, val in js["value"].items():
                    rows.append([rep, par, prod, inv[int(pos)], val])
            if n % 100 == 0:
                log("%d/%d done, %d empty or failed" % (n, len(JOBS), bad))
    with open(os.path.join(OUT, "comext_monthly.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reporter", "partner", "product", "period", "value_eur"])
        w.writerows(rows)
    log("rows: %d, empty or failed requests: %d" % (len(rows), bad))
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log("FATAL %r" % e)
        raise
