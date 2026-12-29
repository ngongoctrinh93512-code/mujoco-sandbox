from pathlib import Path
p = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp2_cross_terrain_account/extract_10hz_laps.py")
txt = p.read_text()

old_block = """        if not np.any(np.isfinite(load_kg)) or not np.any(np.isfinite(soc)):
            continue"""
new_block = """        if not np.any(np.isfinite(load_kg)):
            continue
        fin_soc_idx = np.flatnonzero(np.isfinite(soc))
        has_soc = len(fin_soc_idx) >= 2
        if has_soc:
            soc_interp = np.interp(t_s, t_s[fin_soc_idx], soc[fin_soc_idx])
        else:
            soc_interp = np.full(n, np.nan, dtype=np.float64)"""
assert old_block in txt, "old_block not found"
txt = txt.replace(old_block, new_block, 1)

old_s2 = """        soc_flight_start = float(soc[0])
        soc_flight_end = float(soc[-1])
        flight_dur_s = float(t_s[-1] - t_s[0])

        for k, (uidx, didx) in enumerate(pairs):
            prev_end = takeoff_idx if k == 0 else pairs[k - 1][1]
            tau_s = float(t_s[didx] - t_s[prev_end])
            loaded_leg_s = float(t_s[didx] - t_s[uidx])
            unloaded_leg_s = float(t_s[uidx] - t_s[prev_end])

            soc_before = float(soc[prev_end])
            soc_after = float(soc[didx])
            soc_drop_pp = soc_before - soc_after"""
new_s2 = """        soc_flight_start = float(soc_interp[0]) if has_soc else float("nan")
        soc_flight_end = float(soc_interp[-1]) if has_soc else float("nan")
        flight_dur_s = float(t_s[-1] - t_s[0])

        for k, (uidx, didx) in enumerate(pairs):
            prev_end = takeoff_idx if k == 0 else pairs[k - 1][1]
            tau_s = float(t_s[didx] - t_s[prev_end])
            loaded_leg_s = float(t_s[didx] - t_s[uidx])
            unloaded_leg_s = float(t_s[uidx] - t_s[prev_end])

            soc_before = float(soc_interp[prev_end]) if has_soc else float("nan")
            soc_after = float(soc_interp[didx]) if has_soc else float("nan")
            soc_drop_pp = (soc_before - soc_after) if has_soc else float("nan")"""
assert old_s2 in txt, "old_s2 not found"
txt = txt.replace(old_s2, new_s2, 1)

p.write_text(txt)
print("Patched extract_10hz_laps.py cleanly.")
