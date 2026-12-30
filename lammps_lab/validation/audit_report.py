"""Summarize V3.4 energy probes and draw the actual two diagnostic geometries."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"local"/"energy_v34"
DEST = ROOT/"local"/"summary"


def save(name, rows):
    with (DEST/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize():
    DEST.mkdir(parents=True,exist_ok=True)
    rows, by_speed, resolution = [],[],[]
    for mode in ("straight","off_matched","off","bend","bend_off_matched"):
        with np.load(OUT/(mode+".npz")) as f:
            e,log,names,pos = f["events"],f["work"],f["fields"],f["positions"]
            s=json.loads(str(f["stats"]))
        if mode.endswith("matched"):
            with np.load(OUT/("bend.npz" if mode.startswith("bend") else "straight.npz")) as ref:
                np.testing.assert_array_equal(pos,ref["positions"])
        v = np.linalg.norm(e[:,7:],axis=1)
        ids = e[:,1].astype(int)
        a = log[ids]
        err = a[:,1:3].sum(axis=1)-1.125-a[:,3:9].sum(axis=1)
        assert np.max(abs(err))<1e-7
        np.testing.assert_allclose(a[:,1],v*v/2,atol=1e-10,rtol=0)
        np.testing.assert_allclose(log[:,6],log[:,25:28].sum(axis=1),atol=1e-9,rtol=0)
        first = np.where(log[:,12:16]>0,log[:,12:16],np.inf)
        assert np.isfinite(first.min(axis=1)).all()
        counts = np.bincount(first.argmin(axis=1),minlength=4)
        rows.append(dict(mode=mode,input_n=len(log),exit_n=len(e),top=len(s["top_ids"]),
                         retained=len(s["retained_ids"]),mean_ms=v.mean(),median_ms=np.median(v),
                         p95_ms=np.percentile(v,95),gt15_pct=100*np.mean(v>15),
                         first_vane=counts[0],first_plate=counts[1],first_pair=counts[2],first_other=counts[3],
                         touched_vane_pct=100*np.mean(log[:,12]>0),
                         vane_delay_median_ms=np.median(log[log[:,12]>0,12])*1000,
                         rim_median_ms=np.median(a[:,21])*1000,rim_p95_ms=np.percentile(a[:,21],95)*1000,
                         max_error_J_kg=np.max(abs(err)),**{names[k]+"_J_kg":log[:,k].mean() for k in [3,4,5,6,7,8,9,10,25,26,27,28]}))
        for state,subset in (("all",a),("above15",a[v>15]),("at_most15",a[v<=15])):
            by_speed.append(dict(mode=mode,group=state,n=len(subset),
                                 long_exceeds_short_pct=100*np.mean(subset[:,25]>subset[:,26]+subset[:,27]),
                                 **{names[k]+"_J_kg":subset[:,k].mean() for k in [1,2,3,4,5,6,7,8,25,26,27]}))
    for p in sorted(OUT.glob("dt*.npz")):
        with np.load(p) as f:
            e = f["events"]
            v = np.linalg.norm(e[:,7:],axis=1)
            resolution.append(dict(case=p.stem,n=len(e),mean_ms=v.mean(),p95_ms=np.percentile(v,95)))
    # Compare exactly the same IDs, not just the two different exit sets.
    with np.load(OUT/"straight.npz") as f, np.load(OUT/"off_matched.npz") as control:
        on,off = f["work"],control["work"]
        mask = (on[:,0]==1)&(off[:,0]==1)
        pair_rows = []
        for mode,block in (("off",off),("on",on)):
            b = block[mask]
            contact = b[:,12]>0
            pair_rows.append(dict(mode=mode,matched=len(b),mean_m_s=np.sqrt(2*b[:,1]).mean(),
                                  first_radius_mm=1000*b[contact,16].mean(),
                                  last_radius_mm=1000*b[contact,17].mean(),
                                  vane_bursts=b[:,18].mean(),total_KE_J_kg=b[:,1:3].sum(axis=1).mean(),
                                  **{names[k]+"_J_kg":b[:,k].mean() for k in [1,2,3,4,5,6,7,8,25,26,27]}))
        save("matched.csv",pair_rows)
        delta = (on-off)[mask]
        np.testing.assert_allclose(delta[:,1:3].sum(axis=1),delta[:,3:9].sum(axis=1),atol=1.e-7,rtol=0)
    save("energy.csv",rows)
    save("by_speed.csv",by_speed)
    save("resolution.csv",resolution)
    for name in ("stock.csv","pair.csv","inlet_conflicts.csv"):
        (DEST/name).write_bytes((OUT/name).read_bytes())


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle
    mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei"],"axes.unicode_minus":False})
    from t100s_rotor.coaxial.geometry import rotor_kwargs
    from t100s_rotor.coaxial.slots import sections
    g = rotor_kwargs()
    with np.load(OUT/"guides.npz") as f:
        bent = f["bent"]
    stock = np.loadtxt(OUT/"stock.csv",delimiter=",",skiprows=1)
    navy,teal,orange="#19374A","#007C73","#BC5C2A"
    fig,axes=plt.subplots(1,2,figsize=(12,6.7))
    fig.subplots_adjust(top=.83,bottom=.13,wspace=.13,left=.04,right=.96)
    fig.text(.05,.92,"落料口在轴头上方，出盘位置在外缘",fontsize=20,weight="bold",color=navy)
    for i,ax in enumerate(axes):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set(xlim=(-117,117),ylim=(-117,117))
        for radius,color,ec in [(110,"#F2F6F8",navy),(99,"white","#BBCAD2"),(50,"#DAF2EB",teal),(17.6,"#A1B6C3",navy),(5.8,navy,navy)]:
            ax.add_patch(Circle((0,0),radius,fc=color,ec=ec,lw=1.2))
        for row in sections(g):
            a=row[:2]*1000
            b=a+row[2:4]*1000
            ax.plot(*np.array([a,b]).T,color=navy,lw=2.3,ls="--" if row[5] else "-")
        if not i:
            ax.scatter(stock[:,1]*1000,stock[:,2]*1000,s=9,color=orange,zorder=4)
        else:
            n=len(bent)//2
            for row in np.vstack((bent[:n-4],bent[n:2*n-4])):
                a=row[:2]*1000
                b=a+row[2:4]*1000
                ax.plot(*np.array([a,b]).T,color=orange,lw=3.4)
        ax.set_title(["停料 120 ms 后，盘内剩余 156 粒","长导片内端的转折对照"][i],fontsize=14,color=navy,weight="bold")
    fig.text(.058,.067,"绿圈为直径 100 mm 的落料范围，橙点为留盘颗粒。",fontsize=11,color=navy)
    fig.text(.058,.029,"最外侧 11 mm 的浅灰环带内仅有 7 粒。",fontsize=11,color=navy)
    fig.text(.535,.067,"深蓝为 V3.4 直片，橙色为带弯试算，虚线为镂空段。",fontsize=11,color=navy)
    fig.text(.535,.029,"两者保持相同端点，转折形状尚未用实物尺寸标定。",fontsize=11,color=navy)
    fig.savefig(DEST/"geometry.png",dpi=135)


if __name__=="__main__":
    import sys
    if "--plot" in sys.argv:
        plot()
    else:
        from .audit_energy import rounded,disc
        np.savez(OUT/"guides.npz",bent=rounded(disc.rotor_kwargs()))
        summarize()
