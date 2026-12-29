import json
import rasterio

OUT = "/data/bamboo_econ_20261103/out/sc_roads/"
for f in ("edt_stats.json", "sc_road_full_stats.json"):
    print("==", f, "==")
    print(open(OUT + f).read())
r = rasterio.open(OUT + "road_dist_z17s2_x4.tif")
print("== dist tif ==")
print(json.dumps({"crs": str(r.crs), "shape": [r.height, r.width],
                  "bounds": list(map(float, r.bounds)),
                  "res": [float(r.transform.a), float(r.transform.e)],
                  "nodata": r.nodata, "dtype": str(r.dtypes[0])}))
with open(OUT + "endpoint_road_dist.csv") as f:
    for i, line in enumerate(f):
        if i >= 3:
            break
        print(line.rstrip())
