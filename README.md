# Mountain Car: Q-learning, SARSA and DQN (TDSP)

ESPRIT AML project 3: reinforcement learning on Gymnasium `MountainCar-v0`. The work reproduces and improves Chavali et al. (2022, IEEE MysuruCon), which used tabular Q-learning.

| File | Content |
|---|---|
| `mountain_car_tdsp.ipynb` | Main notebook, organized by the TDSP stages: Business Understanding, Data, Modeling, Evaluation, Deployment |
| `pipeline.py` | MLflow pipeline. It runs the notebook (papermill), tracks the runs, registers the best agent and tests it |

## Run on Colab
```
!pip install -q mlflow papermill
!python pipeline.py --reuse-drive   # full run, reusing the training runs saved on Google Drive
!python pipeline.py --quick         # quick check
```
