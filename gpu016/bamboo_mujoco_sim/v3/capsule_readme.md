# Pingshan suspended-load simulation · v3

This self-contained test case uses the ground model for R4210033698, a reported T100S mission with a T100-family surrogate. It does not require access to the source database. Tested on Linux x86-64 with Python 3.10. Use a clean environment. No GPU or reinforcement learning is required.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_v3.py
python reproduce.py
```

The first command after installation exercises six geometric invariants. The second integrates one flight, writes prediction.npz, then and only then opens reference.npz to score it. Expected trajectory samples and scalar diagnostics are included. Compare completion, time in seconds and energy in Wh with expected.json. Numerical trajectories may vary with library and CPU. The reference has ordered horizontal positions and no measured altitude or point times. The three-dimensional payload pose is simulated.

Only reproduce.py is the portable entry point. The benchmark directory contains the experiment scripts for the original gpu016 environment. Full-batch regeneration requires the private catalog, KML archive, rasters, normalized mesh paths, and original directory layout. The older run_sim.py main CLI and its gates predate v3. They are included for library dependencies and must not be used to report v3 acceptance.

The archived geometry, identifiers and imagery are for internal use. Verify imagery and model redistribution terms and remove site identifiers before public release.
