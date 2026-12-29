"""Estimate normal restitution from one isolated vertical impact on a fixed plane."""
import argparse
import csv
import math

def estimate(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        data = [(float(r["time_s"]), float(r["vz_m_s"])) for r in csv.DictReader(f)]
    if len(data) < 2 or not all(math.isfinite(x) for row in data for x in row):
        raise ValueError("Need finite time and velocity samples")
    if any(a[0] >= b[0] for a, b in zip(data, data[1:])):
        raise ValueError("Time must increase strictly")
    # Window must include free fall before first impact and rebound, no second impact.
    i = min(range(len(data)), key=lambda k: data[k][1])
    j = max(range(i, len(data)), key=lambda k: data[k][1])
    incoming, outgoing = data[i][1], data[j][1]
    if not incoming < 0 < outgoing:
        raise ValueError("No resolved rebound; check sampling and vertical axis")
    return -outgoing / incoming

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    print(f"Estimated normal restitution: {estimate(parser.parse_args().csv):.5f}")
