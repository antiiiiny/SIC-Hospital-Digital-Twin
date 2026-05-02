# Hospital Digital Twin

This repository contains a working MVP for a 3-hospital digital twin.

Core capabilities:
- synthetic patient flow generation
- occupancy aggregation
- surge prediction with calibration
- inter-hospital transfer simulation
- FastAPI endpoints for downstream dashboard and 3D clients

## Run

Install dependencies first:

```powershell
python -m pip install -r requirements.txt
```

From the project root, start the API server:

```powershell
python -m uvicorn hospital_twin.main:app --app-dir src --host 127.0.0.1 --port 8000
```

Or run the local launcher script directly:

```powershell
python scripts/run_app.py
```

Or install the package and use the created launcher script on Windows:

```powershell
python -m pip install .
# This installs a Windows launcher such as Scripts\hospital-twin.exe
hospital-twin
```

Open these URLs:
- `http://127.0.0.1:8000/dashboard` for the live replay operations dashboard
- `http://127.0.0.1:8000/twin3d` for the interactive 3D ICU floor twin
- `http://127.0.0.1:8000/docs` for API exploration

The twin now simulates one ventilator and one infusion pump with room sensors for temperature, humidity, and CO₂.

Event-driven rule:
- If a ventilator moves from the ICU to the general ward without authorization AND ICU CO₂ > 800 ppm, a supervisor alert is triggered in the 3D view.

Part F IoT Pub/Sub demo script:

```powershell
python scripts/iot_pubsub_demo.py
```

Transfer trigger protocol document:
- `docs/transfer_trigger_protocol.md`
