set -eu
source ../.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p capsule/assets capsule/benchmark
cp -r final/src final/contracts capsule/
cp -r ../assets/uav capsule/assets/
cp -r scenes/R4210033698 capsule/scene
cp refs/R4210033698.npz capsule/reference.npz
cp final/main/R4210033698.json capsule/expected.json
cp final/main/R4210033698.npz capsule/expected.npz
cp reproduce.py tracks.py test_v3.py capsule/
cp prepare.py tracks.py simulate.py start.sh confirm.py run_final.sh evaluate.py figures.py transfer.py prior_eval.py historical.py history.sh extract_kml.py camera.py landscape.py foliage.py viewer.py viewer.html render.sh beauty.sh analyze.sh capsule/benchmark/
cp final/*.py final/freeze.sha256 capsule/benchmark/
pip freeze > capsule/requirements.txt
sed -i 's@UAV_ASSETS_DIR = Path("/data/bamboo_mujoco_sim/assets/uav")@UAV_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets/uav"@' capsule/src/physics/mesh_converter.py
sed -i 's@1.9188 kWh (1918.8 Wh)@1.93725 kWh (1937.25 Wh)@' capsule/src/physics/propulsion_battery.py
python - <<'PY'
import pandas as pd,json
row=pd.read_csv('validation_jobs.csv').query("record_id=='R4210033698'").iloc[0].to_dict()
json.dump(row,open('capsule/job.json','w'),indent=2)
PY
cd capsule
python test_v3.py
python reproduce.py
