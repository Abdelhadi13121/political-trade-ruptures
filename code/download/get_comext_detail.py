"""Stage 9 data pull: monthly exports by detailed product (HS6 and CN8), value and quantity,
for 8 EU exporters x 13 destinations (+ 3 intra-EU pairs for the re-routing test), Jan 2017 onward.
Source: Eurostat Comext DS-045409 (no key). One request returns all products for a pair.
Standard library only; resumable (one finished file per pair).
Output: data_alg_esp/detail/<REP>_<PAR>.csv.gz ; progress file ends with DONE."""
import csv, gzip, io, json, os, sys, time, urllib.request, urllib.parse, urllib.error
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
OUT = os.path.join(HERE, "data", "algeria", "detail")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(HERE, "get_comext_detail_progress.txt")
BASE = "https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-045409?"
REPORTERS = ["ES", "FR", "IT", "DE", "PT", "BE", "NL", "PL"]
PARTNERS = ["DZ", "TN", "EG", "TR", "LY", "SA", "AE", "NG", "SN", "IL", "JO", "ZA", "MR"]
PAIRS = [(r, p) for r in REPORTERS for p in PARTNERS] + [("ES", "PT"), ("ES", "FR"), ("ES", "IT")]
INDICATORS = ["VALUE_IN_EUROS", "QUANTITY_IN_100KG"]
YEARS = list(range(2017, 2027))


def log(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def http_json(params):
    url = BASE + urllib.parse.urlencode(params)
    last = None
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-pull/1.0", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding", "") == "gzip":
                    raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = "HTTP %s" % e.code
            if e.code in (400, 413, 416):      # request too large or malformed: do not retry
                break
            time.sleep(4 * (k + 1))
        except Exception as e:
            last = repr(e)
            time.sleep(4 * (k + 1))
    return {"error": last}


def decode(js):
    """JSON-stat -> list of (product, period, indicator, value). Keeps HS6 and CN8 numeric codes."""
    ids, size = js["id"], js["size"]
    inv = {}
    for d in ("product", "time", "indicators"):
        inv[d] = {v: k for k, v in js["dimension"][d]["category"]["index"].items()}
    stride, s = {}, 1
    for d, n in zip(reversed(ids), reversed(size)):
        stride[d] = s
        s *= n
    n_of = dict(zip(ids, size))
    out = []
    for key, val in js["value"].items():
        k = int(key)
        prod = inv["product"][(k // stride["product"]) % n_of["product"]]
        if not (prod.isdigit() and len(prod) in (6, 8)):
            continue
        per = inv["time"][(k // stride["time"]) % n_of["time"]]
        ind = inv["indicators"][(k // stride["indicators"]) % n_of["indicators"]]
        out.append((prod, per, ind, val))
    return out


def pull_pair(pair):
    rep, par = pair
    dst = os.path.join(OUT, "%s_%s.csv.gz" % (rep, par))
    if os.path.exists(dst):
        return pair, -1, 0
    rows, fails = [], 0
    for ind in INDICATORS:
        base = dict(format="JSON", freq="M", reporter=rep, partner=par, flow=2, indicators=ind)
        js = http_json(dict(base, sinceTimePeriod="2017-01"))
        if "value" in js:
            rows += decode(js)
            continue
        for y in YEARS:                           # fallback: one year per request
            js = http_json(dict(base, sinceTimePeriod="%d-01" % y, untilTimePeriod="%d-12" % y))
            if "value" in js:
                rows += decode(js)
            elif "id" not in js:
                fails += 1
    if fails == 0 or rows:
        tmp = dst + ".part"
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["reporter", "partner", "product", "period", "indicator", "value"])
            for prod, per, ind, val in rows:
                w.writerow([rep, par, prod, per, ind, val])
        os.replace(tmp, dst)
    return pair, len(rows), fails


def main():
    open(LOG, "w").close()
    log("pairs: %d" % len(PAIRS))
    n = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        for (rep, par), nrows, fails in ex.map(pull_pair, PAIRS):
            n += 1
            log("[%d/%d] %s->%s rows=%s failed_requests=%d" % (n, len(PAIRS), rep, par, "cached" if nrows < 0 else nrows, fails))
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log("FATAL %r" % e)
        raise
