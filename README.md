# Mountain Car: Q-Learning, SARSA and SARSA(λ)

ESPRIT Advanced Machine Learning, Project 3. A tabular reinforcement learning agent learns to drive an underpowered car to the flag in Gymnasium `MountainCar-v0`. The work reproduces and extends Chavali et al. (2022), following the TDSP methodology.

## Results

| Agent | Mean test score (higher is better) |
|---|---|
| Hand-written heuristic | −120.13 |
| Reference article (Q-learning) | −108 |
| Q-learning, 12×12 grid, ε = 0.1 | −100.90 |
| Q-learning, tile coding | −99.02 |

Scores of our learned agents are means over 5 seeds. The article used a different evaluation protocol, so that comparison is indicative.

## Files

| File | Content |
|---|---|
| `mountain_car_tdsp.ipynb` | Main notebook: data, training, evaluation, robustness, explainability |
| `pipeline.py` | MLflow pipeline: runs the notebook, tracks runs, registers and checks the best agent |
| `mlflow_demo-2.ipynb` | Colab demo: the registered agent drives the car |
| `web-demo/` | Web interface to watch the best agent drive |
| `Project Report MountainCar.pdf` | Project report |

## Installation

```bash
pip install "gymnasium[classic-control]" numpy pandas matplotlib scipy scikit-learn "mlflow>=3.5" papermill nbformat ipykernel pillow
```

## Run on Google Colab

Notebook only: open `mountain_car_tdsp.ipynb` in Colab and choose **Run all**.

Full pipeline:

```
!git clone https://github.com/Hibaibnhadj/mountain_car
%cd mountain_car
!pip install -q "gymnasium[classic-control]" "mlflow>=3.5" papermill
!python pipeline.py --quick    # quick check: 1 seed, small budgets
!python pipeline.py            # full run: trains all 75 runs
```

To reuse runs already saved on Google Drive, mount Drive first, then use `--reuse-drive`:

```
from google.colab import drive; drive.mount('/content/drive')
!python pipeline.py --reuse-drive
```

## Demo

`mlflow_demo-2.ipynb` expects `pipeline.py` and `mountain_car_tdsp.ipynb` in `MyDrive/mountain_car_runs/`. Its first cells explain the setup.

## Web demo

A web page that replays the best agent (Q-learning with tile coding) and shows its position, velocity, action and Q-values at each step. Built with FastAPI and Angular, in `web-demo/`.

Requires Python and Node.js. Commands are for Windows PowerShell.

Terminal 1 (API), from the repository folder:

```powershell
cd web-demo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host localhost --port 8000
```

Terminal 2 (web page), from the repository folder:

```powershell
cd web-demo\web
npm install
npm start
```

Then open http://localhost:4200.

## Dataset

There is no external dataset. The agent generates its own data by interacting with the environment.

## References

- Chavali et al. (2022), *Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning with Tabular Discretization*. https://doi.org/10.1109/MysuruCon55714.2022.9972352
- Gymnasium Mountain Car: https://gymnasium.farama.org/environments/classic_control/mountain_car/
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed.
