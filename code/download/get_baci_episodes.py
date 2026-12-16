"""Download CEPII BACI HS02 (V202601) and keep only the flows needed for the 8 political-rupture episodes.
Output: data_baci/ep_<episode>.csv.gz  (columns t,i,j,k,v,q : year, exporter, importer, HS6, value kUSD, tonnes)
Resumable download. Progress in get_baci_progress.txt (ends with DONE)."""
import os, sys, time, zipfile, gzip, csv, io, urllib.request

HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
OUT = os.path.join(HERE, "data", "episodes"); os.makedirs(OUT, exist_ok=True)
ZIP = os.path.join(OUT, "BACI_HS02_V202601.zip")
URL = "https://www.cepii.fr/DATA_DOWNLOAD/baci/data/BACI_HS02_V202601.zip"
LOG = os.path.join(HERE, "get_baci_progress.txt")

# episode: (years, exporters kept (all their exports), importers kept (all their imports))
EP = {
    "DNK_cartoons":   (range(2002, 2011), {208}, {414, 682, 784, 634, 48, 512}),
    "CHN_NOR":        (range(2006, 2021), {579}, {156}),
    "RUS_TUR":        (range(2012, 2022), {792}, {643}),
    "QAT_blockade":   (range(2013, 2025), {682, 784, 634}, {634, 682, 784}),
    "SAU_TUR":        (range(2016, 2025), {792}, {682}),
    "CHN_AUS":        (range(2016, 2025), {36}, {156}),
    "JPN_KOR":        (range(2015, 2025), {392}, {410}),
    "DZA_ESP":        (range(2017, 2025), {724}, {12}),
}

def log(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")

def download():
    done = os.path.getsize(ZIP) if os.path.exists(ZIP) else 0
    req = urllib.request.Request(URL, headers={"User-Agent": "research-data-pull/1.0"})
    if done:
        req.add_header("Range", "bytes=%d-" % done)
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length", 0)) + done
        if done and r.status != 206:      # server ignored Range: restart
            done = 0; mode = "wb"
        else:
            mode = "ab"
        log("downloading %.0f MB (already have %.0f MB)" % (total / 1e6, done / 1e6))
        with open(ZIP, mode) as f:
            last = time.time()
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b); done += len(b)
                if time.time() - last > 30:
                    log("  %.0f / %.0f MB" % (done / 1e6, total / 1e6)); last = time.time()
    log("download finished")

def main():
    open(LOG, "w").close()
    ok = False
    if os.path.exists(ZIP):
        try:
            zipfile.ZipFile(ZIP).namelist(); ok = True
        except Exception:
            ok = False
    for k in range(5):
        if ok:
            break
        try:
            download()
            zipfile.ZipFile(ZIP).namelist(); ok = True
        except Exception as e:
            log("download problem (%r), retrying" % e); time.sleep(20)
    if not ok:
        raise SystemExit("could not download BACI")
    z = zipfile.ZipFile(ZIP)
    files = sorted(n for n in z.namelist() if n.startswith("BACI_HS02_Y") and n.endswith(".csv"))
    log("year files: %d" % len(files))
    outs = {e: gzip.open(os.path.join(OUT, "ep_%s.csv.gz" % e), "wt", newline="") for e in EP}
    ws = {e: csv.writer(f) for e, f in outs.items()}
    for w in ws.values():
        w.writerow(["t", "i", "j", "k", "v", "q"])
    for n in files:
        year = int(n.split("_Y")[1][:4])
        active = [(e, ex, im) for e, (yrs, ex, im) in EP.items() if year in yrs]
        if not active:
            continue
        cnt = dict.fromkeys([a[0] for a in active], 0)
        with z.open(n) as fh:
            rd = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            next(rd)
            for row in rd:
                i = int(row[1]); j = int(row[2])
                for e, ex, im in active:
                    if i in ex or j in im:
                        ws[e].writerow([row[0], i, j, row[3].strip(), row[4].strip(), row[5].strip()]); cnt[e] += 1
        log("%d done: %s" % (year, ", ".join("%s %d" % kv for kv in cnt.items())))
    for f in outs.values():
        f.close()
    log("DONE")

if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        log("STOPPED: %s" % e)
    except Exception as e:
        log("FATAL %r" % e); raise
