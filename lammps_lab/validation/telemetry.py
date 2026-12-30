"""Run read-only against a local authorized 10 Hz index. Only print aggregate T70P statistics."""
import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def summarize(root):
    flights = pq.read_table(root/"flights_index.parquet", columns=["rid","parquet_shard"],
                            filters=[("op_bucket","=","spread"),("drone_type","=","T70P")],
                            use_threads=False).to_pandas()
    if flights.empty:
        raise ValueError("No T70P spread flights in this index")
    total = 0
    sampled, selected, hopper, groups = [], [], [], []
    for path, chunk in flights.groupby("parquet_shard"):
        df = pq.read_table(root/path, columns=["rid","t_s","spread_on","spread_rate",
                           "disc_rpm","spread_valve","vxy","hopper_g"], use_threads=False).to_pandas()
        a = df[df.rid.isin(chunk.rid)].rename(columns={
            "spread_rate":"rpm", "disc_rpm":"flow_g_s", "spread_valve":"feeder"})
        total += len(a)
        h = a.groupby("rid",sort=False)
        first = h.head(15).groupby("rid").hopper_g.median()
        last = h.tail(15).groupby("rid").hopper_g.median()
        hopper.append(pd.DataFrame(dict(dm=(first-last)/1000, elapsed=h.t_s.diff().groupby(a.rid).max(),
                                         proxy=h.flow_g_s.sum()/10000)))
        g = a[(a.spread_on==1)&(a.flow_g_s>0)&(a.rpm>0)].copy()
        sampled.append(g.groupby("rid").agg(n=("rpm","size"), rpm=("rpm","median"),
                        flow_g_s=("flow_g_s","median"), feeder=("feeder","median")))
        g["band"] = g.rpm.round(-2)
        g = g[(g.rpm-g.band).abs()<=20].copy()
        g["block"] = (g.rid.ne(g.rid.shift()) | g.band.ne(g.band.shift()) |
                      ~g.t_s.diff().between(.05,.15)).cumsum()
        times = g.groupby("block").t_s
        g = g[times.transform("max")-times.transform("min")>=4.99]
        groups.append(g.groupby("band").rid.nunique())
        subset = g[(g.band==1000)&g.flow_g_s.between(500,600)&g.vxy.between(3.5,4.5)&(g.feeder>0)]
        selected.append(subset.groupby("rid").agg(n=("rpm","size"),rpm=("rpm","median"),
                       flow_g_s=("flow_g_s","median"),feeder=("feeder","median"),v=("vxy","median")))
    a = pd.concat(sampled)
    print("T70P flights, frames, open positive frames",len(flights),total,a.n.sum())
    print("flights per stable rpm band", pd.concat(groups).groupby(level=0).sum().to_dict())
    print("open positive >=50 frames",len(a[a.n>=50]),a[a.n>=50].quantile([.1,.5,.9]))
    s = pd.concat(selected)
    print("matched flights, frames", len(s), s.n.sum(), s.quantile([.1,.25,.5,.75,.9]))
    print("matched >=10 frames",len(s[s.n>=10]), s[s.n>=10].median())
    j = pd.concat(hopper)
    j = j[(j.elapsed<.15)&(j.dm>10)&(j.proxy>1)]
    print("hopper check n, r, median absolute error kg",len(j),j.dm.corr(j.proxy),(j.dm-j.proxy).abs().median())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    summarize(parser.parse_args().tables)
