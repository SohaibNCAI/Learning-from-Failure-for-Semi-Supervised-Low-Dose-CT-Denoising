"""Download paired full-dose / low-dose image series for 10 Mayo liver patients from TCIA (CC BY 4.0).

Run from anywhere: python get_ct.py <research folder>
"""
import json
import sys
import subprocess
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
series = json.loads((root / "downloads" / "ct" / "series.json").read_text())
wanted = {}
for s in series:
    desc = str(s.get("SeriesDescription", "")).lower()
    if s["PatientID"].startswith("L") and desc in ("full dose images", "low dose images"):
        wanted.setdefault(s["PatientID"], {})[desc.split()[0]] = s
patients = sorted(p for p, v in wanted.items() if len(v) == 2)[:10]
print("patients:", patients, flush=True)

manifest = []
for p in patients:
    for dose in ("full", "low"):
        s = wanted[p][dose]
        zpath = root / "downloads" / "ct" / f"{p}_{dose}.zip"
        out = root / "data" / "ct" / p / dose
        for attempt in range(6):
            if zpath.exists():
                if zipfile.is_zipfile(zpath):
                    with zipfile.ZipFile(zpath) as z:
                        if sum(n.endswith(".dcm") for n in z.namelist()) == int(s["ImageCount"]) and z.testzip() is None:
                            break
                print("damaged or incomplete, downloading again:", zpath.name, flush=True)
                zpath.unlink()
            url = ("https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
                   + s["SeriesInstanceUID"])
            tmp = zpath.with_suffix(".part")
            subprocess.run(["curl", "-sSL", "--fail", "--retry", "10", "--retry-delay", "15", "--retry-all-errors",
                            "--connect-timeout", "60", "-o", str(tmp), url], check=True)
            tmp.replace(zpath)
        else:
            raise RuntimeError("could not download " + zpath.name)
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
        n = len(list(out.glob("*.dcm")))
        print(p, dose, n, "slices (expected %s)" % s["ImageCount"], flush=True)
        manifest.append(dict(patient=p, dose=dose, series_uid=s["SeriesInstanceUID"], slices=n,
                             license=s.get("LicenseName")))
(root / "data" / "ct" / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("DONE")
