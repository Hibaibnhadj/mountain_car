# Mountain Car web demo

Run these commands in PowerShell from the workspace root (`C:\models`). Python 3.11 and Node.js 22 are recommended. The API uses `models/best_agent.pkl` when present, otherwise the supplied root-level `best_agent.pkl`. Only load trusted pickle files.

## API

```powershell
cd C:\models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host localhost --port 8000
```

## Angular

In a second PowerShell window

```powershell
cd C:\models\web
npm install
npm start
```

Open http://localhost:4200. Start runs a greedy episode. Pause stops playback, Resume continues it, and Replay plays the same episode again. An empty seed selects a random start. Change the speed during playback.

## Test the API

```powershell
Invoke-RestMethod http://localhost:8000/agent
$episode = Invoke-RestMethod -Method Post -Uri http://localhost:8000/simulate -ContentType 'application/json' -Body '{"seed":42}'
$episode | Select-Object total_steps, terminated
```

Each step records the state before its action and the three Q-values in left, no-push, right order. The response also includes the final state. The notebook contains the Q-value expression inside `tabular_policy`; it has no separately named `tabular_q` function. The API uses that same expression to expose the values.
