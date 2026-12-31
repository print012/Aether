"""Offline Night02 release checks. Python 3.9+, standard library only."""
from pathlib import Path
import csv, hashlib, json, statistics
from collections import Counter

HERE = Path(__file__).resolve().parent

def check(ok, message):
    if not ok:
        raise ValueError(message)

def digest(p):
    data = p.read_bytes()
    if p.suffix != ".mp4" and p.suffix != ".jpg":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()

def rows(name):
    with (HERE / "evidence" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def yes(r, field):
    check(r[field] in ("True", "False"), (field, r[field]))
    return r[field] == "True"

def main():
    pins = json.loads((HERE / "SHA256.json").read_bytes())
    for name, value in pins.items():
        check(digest(HERE / name) == value, name)
    print("Files checked:", len(pins))
    data = rows("stride")
    check(len(data) == 256, "Stride denominator")
    counts = dict(Main=29, Dash=29, Straight=29, Lane=27, Hard=20,
                  OldStraight=8, OldLane=2, OldHard=2)
    for arm, expected in counts.items():
        group = [r for r in data if r["arm"] == arm]
        check(Counter(r["uid"] for r in group) ==
              Counter(f"Stride{i:03d}_{s}" for i in range(16) for s in "LR"), arm)
        check(all(yes(r,"combined") == (not r["faults"]) for r in group), arm)
        n = sum(yes(r,"combined") for r in group)
        safe = sum(yes(r,"safeEnd") for r in group)
        check(n == expected, arm)
        print(f"{arm}: strict {n}/32, safe end {safe}/32")
        if arm == "Dash":
            speeds = [float(r["race"]) for r in group]
            print(f"Dash speed mean {statistics.mean(speeds):.4f}, min {min(speeds):.4f} m/s")
            check(safe == 32 and round(statistics.mean(speeds),3) == 2.029,"Dash")
    for name in ("33_Harbor","41_Abort"):
        meta = json.loads((HERE/"media"/(name+".json")).read_bytes())
        matches = [r for r in data if r["source"] == meta["plan"]["folder"]]
        check(len(matches) == 1, name)
        r = matches[0]
        check(meta["videoSHA"] == digest(HERE/"media"/(name+".mp4")), name)
        check((meta["model"],meta["raw"],meta["verification"]) ==
              (r["weight"],r["rawSHA"],r["proof"]),name)
        check(yes(r,"combined") == (name=="33_Harbor"),name)
    t = rows("trials")
    for group, arm, target in [("Growth","Full",63),("Growth","Scramble",0),
                              ("Transfer","A1",34),("Transfer","Bad1",30),("Transfer","D12",53)]:
        cases = [r for r in t if r["group"]==group and r["arm"]==arm]
        n = sum(yes(r,"passR2") and int(r["hits"])==16 for r in cases)
        check(len(cases)==64 and n==target, (group,arm,n))
        print(f"{group}/{arm}: {n}/64")
    for arm,expected in [("Full",236),("Scramble",0)]:
        cases = [r for r in rows("replicas") if r["algorithm"]==arm]
        n = sum(yes(r,"strict") for r in cases)
        check(len(cases)==256 and n==expected,arm)
        print(f"Replicas/{arm}: {n}/256")
    reg=rows("harbor_regression")
    check(len(reg)==32 and sum(yes(r,"current") for r in reg)==30,"Clear")
    print("Clear: 30/32. CSV and video references verified. No physics rerun.")

if __name__ == "__main__":
    main()
