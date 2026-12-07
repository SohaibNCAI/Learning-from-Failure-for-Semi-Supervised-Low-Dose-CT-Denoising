"""Extract the 2016 AAPM-Mayo training images (3 mm, B30) into data/ct/{patient}/{full,low}/.

python -I tools/prepare_aapm.py <research folder>
"""
import json
import re
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
ct = root / "data" / "ct"
counts = {}
for name, key, tag in (("full_3mm", "full", "FD"), ("quarter_3mm", "low", "QD")):
    with zipfile.ZipFile(root / "downloads" / "aapm" / f"{name}.zip") as z:
        for i in z.infolist():
            m = re.fullmatch(rf"{name}/(L\d{{3}})/{name}/(L\d{{3}}_{tag}_3_[\w.]+)\.IMA", i.filename)
            if not m:
                continue
            patient, base = m.groups()
            out = ct / patient / key
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{base}.dcm").write_bytes(z.read(i))
            counts.setdefault(patient, {}).setdefault(key, 0)
            counts[patient][key] += 1
assert len(counts) == 10 and all(c["full"] == c["low"] for c in counts.values()), counts
(ct / "manifest.json").write_text(json.dumps(dict(
    source="2016 AAPM-Mayo Low Dose CT Grand Challenge, training cases, 3 mm B30",
    url="https://aapm.app.box.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h", slices=counts), indent=1))
print(counts, "total", sum(c["full"] for c in counts.values()))
