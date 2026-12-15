# Extract single-valued HOMO, LUMO and gap labels from AcQM ORCA logs.
# A log enters the label set when ORCA reports normal termination and an
# orbital energy block is present. Frontier orbitals are defined at the 0.5
# occupancy boundary, which is the rule required for calculations that used
# Fermi smearing: the HOMO is the highest orbital with occupation >= 0.5 and
# the LUMO is the lowest orbital with occupation < 0.5 within each spin
# channel. The single-valued label is HOMO = max over channels and
# LUMO = min over channels.
#
# Usage: extract_acqm_labels.py <log_dir> <out_csv>

import csv
import re
import sys
from pathlib import Path

EV_PER_HA = 27.211386245988
LINE = re.compile(r"\s*(\d+)\s+([\d.]+)\s+([-\d.]+)\s+([-\d.]+)")


def parse_block(block):
    occupied, virtual = [], []
    started = False
    for line in block.split("\n"):
        m = LINE.match(line)
        if not m:
            if started:
                break
            continue
        started = True
        occ = float(m.group(2))
        energy = float(m.group(4))
        if occ >= 0.5:
            occupied.append(energy)
        else:
            virtual.append(energy)
    if not occupied or not virtual:
        return None, None
    return max(occupied), min(virtual)


def parse_orbitals(text):
    if "SPIN UP ORBITALS" in text:
        markers = ["SPIN UP ORBITALS", "SPIN DOWN ORBITALS"]
        if any(marker not in text for marker in markers):
            return None
    else:
        markers = ["ORBITAL ENERGIES"]
    homos, lumos = [], []
    for marker in markers:
        idx = text.rfind(marker)
        if idx < 0:
            return None
        homo, lumo = parse_block(text[idx:idx + 200000])
        if homo is None:
            return None
        homos.append(homo)
        lumos.append(lumo)
    return max(homos), min(lumos)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: extract_acqm_labels.py <log_dir> <out_csv>")
    log_dir = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])
    logs = sorted(log_dir.glob("L1_*.log"))
    if not logs:
        raise SystemExit(f"no L1_*.log in {log_dir}")

    rows, failed = [], 0
    for path in logs:
        text = path.read_text(errors="replace")
        if "ORCA TERMINATED NORMALLY" not in text:
            failed += 1
            continue
        parsed = parse_orbitals(text)
        if parsed is None:
            failed += 1
            continue
        homo_ev, lumo_ev = parsed
        rows.append([
            path.stem,
            f"{homo_ev / EV_PER_HA:.10f}", f"{lumo_ev / EV_PER_HA:.10f}",
            f"{(lumo_ev - homo_ev) / EV_PER_HA:.10f}",
            f"{homo_ev:.6f}", f"{lumo_ev:.6f}", f"{lumo_ev - homo_ev:.6f}",
        ])

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "homo_Ha", "lumo_Ha", "gap_Ha",
                         "homo_eV", "lumo_eV", "gap_eV"])
        writer.writerows(rows)
    print(f"parsed {len(rows)} of {len(logs)} logs, {failed} failed")
    print("written", out_csv)


if __name__ == "__main__":
    main()
