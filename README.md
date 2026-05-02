# Hospital Digital Twin

This repository contains a working MVP for a 3-hospital digital twin.

Core capabilities:
- synthetic patient flow generation
- occupancy aggregation
- surge prediction with calibration
- inter-hospital transfer simulation
- FastAPI endpoints for downstream dashboard and 3D clients

## Run

Start the API server from the project root:

```powershell
& 'c:/Users/HP/Documents/Antony/Hospital/.venv/Scripts/python.exe' -m uvicorn hospital_twin.main:app --app-dir c:/Users/HP/Documents/Antony/Hospital/src --host 127.0.0.1 --port 8000 --reload
```

Open these URLs:
- `http://127.0.0.1:8000/dashboard` for the live replay operations dashboard
- `http://127.0.0.1:8000/twin3d` for the interactive 3D ICU floor twin
- `http://127.0.0.1:8000/docs` for API exploration

Part F IoT Pub/Sub demo script:

```powershell
& 'c:/Users/HP/Documents/Antony/Hospital/.venv/Scripts/python.exe' c:/Users/HP/Documents/Antony/Hospital/scripts/iot_pubsub_demo.py
```

Transfer trigger protocol document:
- `docs/transfer_trigger_protocol.md`
