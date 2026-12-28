"""MLflow pipeline for the Mountain Car project.
Steps: execute notebook -> data gate -> track -> package -> model gate + register -> deployment check + gate, then alias "champion".

    python pipeline.py --quick          # smoke test (1 seed, small budgets)
    python pipeline.py                  # full run
    python pipeline.py --reuse-drive    # Colab, Google Drive already mounted

A full run without --reuse-drive retrains all runs (about 75 for the full setting).
--quick always uses its own folder (runs_quick), even with --reuse-drive.
"""
import argparse, glob, json, os, pickle, sys

import gymnasium as gym
import mlflow
import nbformat
import numpy as np
import pandas as pd
import papermill as pm
from mlflow.entities import Metric

THRESHOLD = -110          # model and deployment gates: the score must be better than this
MODEL_NAME = "mountaincar-agent"

# Code of the packaged model: {agent_code} is filled with the notebook cells tagged "agent"
MODEL_TEMPLATE = '''import math, pickle, random, time
import gymnasium as gym
import mlflow
import numpy as np

_env = gym.make("MountainCar-v0"); _u = _env.unwrapped
(PMIN, VMIN), (PMAX, VMAX) = [[round(float(x), 6) for x in b]
    for b in (_env.observation_space.low, _env.observation_space.high)]
GOAL, FORCE, GRAVITY, MAX_STEPS = _u.goal_position, _u.force, _u.gravity, _env.spec.max_episode_steps
VAL_SEED = 50_000

{agent_code}

class Agent(mlflow.pyfunc.PythonModel):
    """Input: columns position, velocity. Output: action 0 (left), 1 (none) or 2 (right)."""
    def load_context(self, context):
        with open(context.artifacts["agent"], "rb") as f:
            a = pickle.load(f)
        cfg, m = a["cfg"], a["model"]
        self.policy = tabular_policy(m, TileCoder(cfg["cells"], cfg.get("tilings", 1)))

    def predict(self, context, model_input, params=None):
        return np.array([self.policy((p, v)) for p, v in model_input[["position", "velocity"]].values])

mlflow.models.set_model(Agent())
'''


def execute(notebook, args, run_dir):
    """Step 1: run the notebook with the pipeline's parameters."""
    params = {"USE_DRIVE": False, "RUN_DIR": run_dir}
    if args.quick:
        params.update(SEEDS=[0], N_EPISODES=500, TILE_EPISODES=200, N_TEST=10)
    pm.execute_notebook(notebook, "executed_notebook.ipynb", parameters=params, kernel_name="python3")
    return params


def data_gate():
    """Step 2: stop if any data quality rule is violated."""
    with open("data/quality.json") as f:
        quality = json.load(f)
    mlflow.log_metric("data_violations", sum(quality.values()))
    bad = {k: v for k, v in quality.items() if v}
    if bad:
        sys.exit(f"Data gate failed: {bad}")


def track(run_dir):
    """Step 3: one nested MLflow run per (configuration, seed), with its learning curve."""
    history = {}
    for path in glob.glob(f"{run_dir}/*.pkl"):
        with open(path, "rb") as f:
            r = pickle.load(f)
        history[(r["seed"], round(r["time"], 6))] = r["hist"]

    runs = pd.read_csv("models/runs.csv")
    metrics = ["validation", "test", "episodes", "steps", "time"]
    client = mlflow.MlflowClient()
    for _, row in runs.iterrows():
        with mlflow.start_run(run_name=f"{row['config']} | seed {row['seed']}", nested=True) as child:
            mlflow.log_params(row.drop(metrics + ["config"]).dropna().to_dict())
            mlflow.set_tag("config", row["config"])
            mlflow.log_metrics({f"final_{m}": float(row[m]) for m in metrics})
            curve = [Metric("validation_score", float(v), 0, int(ep))
                     for ep, v, _ in history.get((row["seed"], round(row["time"], 6)), [])]
            for i in range(0, len(curve), 1000):
                client.log_batch(child.info.run_id, metrics=curve[i:i + 1000])

    mlflow.log_artifact("models/runs.csv")
    mlflow.log_artifacts("figures", "figures")
    mlflow.log_artifact("executed_notebook.ipynb")
    n_runs, n_configs = len(runs), runs["config"].nunique()
    print(f"Tracked {n_runs} runs of {n_configs} configurations")
    return n_runs, n_configs


def package(notebook):
    """Step 4: build an MLflow model from the best agent and the 'agent' cells."""
    cells = nbformat.read(notebook, as_version=4).cells
    code = "\n\n".join(c.source for c in cells if "agent" in c.metadata.get("tags", []))
    if not code:
        sys.exit("No cell tagged 'agent' in the notebook")
    with open("agent_model.py", "w", encoding="utf-8") as f:
        f.write(MODEL_TEMPLATE.replace("{agent_code}", code))
    example = pd.DataFrame({"position": [-0.5], "velocity": [0.0]})
    return mlflow.pyfunc.log_model(
        name="agent", python_model="agent_model.py", artifacts={"agent": "models/best_agent.pkl"},
        input_example=example, pip_requirements=["mlflow", "gymnasium", "numpy", "pandas"])


def register(info, quick):
    """Step 5: model gate, then Model Registry (no alias yet). A smoke test uses a separate name and no gate."""
    with open("models/best_agent.pkl", "rb") as f:
        best = pickle.load(f)
    runs = pd.read_csv("models/runs.csv")
    row = runs[(runs.config == best["name"]) & (runs.seed == best["seed"])].iloc[0]
    score = float(row["test"])
    mlflow.log_metrics({"best_test_score": score, "best_validation_score": float(row["validation"])})
    if not quick and score <= THRESHOLD:
        sys.exit(f"Model gate failed: test score {score:.1f} is not better than {THRESHOLD}")
    name = MODEL_NAME + ("-smoketest" if quick else "")
    version = mlflow.register_model(info.model_uri, name).version
    return f"models:/{name}/{version}"


def deployment_check(uri, quick, episodes=20):
    """Step 6: load the new version from the registry, drive new episodes, gate, then set "champion"."""
    model, env, scores = mlflow.pyfunc.load_model(uri), gym.make("MountainCar-v0"), []
    for i in range(episodes):
        s, _ = env.reset(seed=900_000 + i)
        score, done = 0, False
        while not done:
            a = int(model.predict(pd.DataFrame([s], columns=["position", "velocity"], dtype=float))[0])
            s, r, terminated, truncated, _ = env.step(a)
            score, done = score + r, terminated or truncated
        scores.append(score)
    mlflow.log_metrics({"deploy_mean_score": float(np.mean(scores)),
                        "deploy_success_rate": float(np.mean(np.array(scores) > -200))})
    print(f"Deployment check: mean score {np.mean(scores):.1f} over {episodes} episodes")
    if not quick and np.mean(scores) <= THRESHOLD:
        sys.exit(f"Deployment gate failed: mean score {np.mean(scores):.1f} is not better than {THRESHOLD}; "
                 f"alias 'champion' not set on {uri}")
    name, version = uri.removeprefix("models:/").split("/")
    mlflow.MlflowClient().set_registered_model_alias(name, "champion", version)
    print(f"Alias 'champion' set on {uri}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", help="default: mountain_car_tdsp*.ipynb next to this script")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reuse-drive", action="store_true")
    args = ap.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    found = sorted(glob.glob("mountain_car_tdsp*.ipynb"))
    notebook = args.notebook or (found[0] if found else sys.exit("Notebook not found"))
    run_dir = "runs_quick" if args.quick else "runs"
    if args.reuse_drive and not args.quick:
        if not os.path.isdir("/content/drive/MyDrive"):
            sys.exit("Mount Drive first, in a Colab cell: from google.colab import drive; drive.mount('/content/drive')")
        run_dir = "/content/drive/MyDrive/mountain_car_runs"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("mountain-car")
    with mlflow.start_run(run_name="pipeline-quick" if args.quick else "pipeline-full"):
        print("1/6 Execute notebook"); mlflow.log_params(execute(notebook, args, run_dir))
        print("2/6 Data gate");        data_gate()
        print("3/6 Track runs");       track(run_dir)
        print("4/6 Package agent");    info = package(notebook)
        print("5/6 Register");         uri = register(info, args.quick)
        print("6/6 Deployment check"); deployment_check(uri, args.quick)


if __name__ == "__main__":
    main()
