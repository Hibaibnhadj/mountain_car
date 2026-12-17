"""
MLflow pipeline - Mountain Car (TDSP Deployment stage)
=======================================================
The pipeline CONSUMES the notebook (the notebook never calls the pipeline):

  1. execute   run the notebook with papermill, with parameters injected into its "parameters" cell
  2. check     data quality gate: every check of the notebook (data/quality.json) must show 0 violations
  3. track     log every training run of the notebook to MLflow (parameters, metrics, files)
  4. package   build an MLflow model from the best agent, using the agent code taken from the notebook
  5. register  quality gate (test score better than the reward threshold), then register the model
  6. deploy    load the registered model from the registry and drive the car in Gymnasium

Usage (Google Colab, after running the notebook once):
    !pip install -q mlflow papermill
    !python pipeline.py --reuse-drive        # reuses the runs saved on Google Drive: no retraining
    !python pipeline.py --quick              # short smoke test (1 seed, small budgets)
    !python pipeline.py --notebook path/to/mountain_car_tdsp.ipynb --reuse-drive
    !mlflow ui --backend-store-uri sqlite:///mlflow.db   # optional: browse the results
"""
import argparse
import importlib
import json
import os
import pickle
import sys
import time

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import papermill as pm

NOTEBOOK = "mountain_car_tdsp.ipynb"
EXECUTED = "outputs/mountain_car_tdsp_executed.ipynb"
EXPERIMENT = "mountain-car-rl"
MODEL_NAME = "mountain-car-agent"
AGENT_CODE = "outputs/agent_code.py"
DRIVE_RUNS = "/content/drive/MyDrive/mountain_car_runs"
THRESHOLD = -110.0          # reward threshold of MountainCar-v0 (quality gate)

FULL = {"SEEDS": [0, 1, 2, 3, 4], "N_EPISODES": 50_000, "TILE_EPISODES": 20_000, "DQN_EPISODES": 1_000, "N_TEST": 100}
QUICK = {"SEEDS": [0, 1], "N_EPISODES": 5_000, "TILE_EPISODES": 3_000, "DQN_EPISODES": 300, "N_TEST": 20}


def set_notebook(path):
    global NOTEBOOK
    if not os.path.exists(path):
        raise SystemExit(f"Notebook not found: {path} (run the pipeline in the folder that contains it, or use --notebook)")
    NOTEBOOK = path


def log(step, message):
    print(f"[{time.strftime('%H:%M:%S')}] {step:<9} {message}", flush=True)


# ----------------------------------------------------------------------------------------------
# 1. execute: the notebook is the source of truth; the pipeline only runs it with parameters
# ----------------------------------------------------------------------------------------------
def execute_notebook(params):
    os.makedirs("outputs", exist_ok=True)
    t0 = time.perf_counter()
    pm.execute_notebook(NOTEBOOK, EXECUTED, parameters=params, kernel_name="python3", progress_bar=False)
    return time.perf_counter() - t0


# ----------------------------------------------------------------------------------------------
# 2. check: data quality gate
# ----------------------------------------------------------------------------------------------
def check_data():
    with open("data/quality.json") as f:
        quality = json.load(f)
    failed = {k: v for k, v in quality.items() if v != 0}
    if failed:
        raise SystemExit(f"Data quality gate failed: {failed}")
    return quality


# ----------------------------------------------------------------------------------------------
# 3. track: one MLflow run per (configuration, seed) trained in the notebook
# ----------------------------------------------------------------------------------------------
HYPERPARAMETERS = ["method", "cells", "tilings", "alpha", "gamma", "epsilon", "decay", "lam", "check",
                   "hidden", "lr", "batch", "buffer", "train_every", "target_every", "eps_end", "eps_steps"]


def track_runs():
    runs = pd.read_csv("models/runs.csv")
    for _, r in runs.iterrows():
        with mlflow.start_run(run_name=f"{r['config']} | seed {r['seed']}", nested=True):
            mlflow.set_tags({"config": r["config"], "method": r["method"]})
            mlflow.log_params({"seed": int(r["seed"]),
                               **{p: r[p] for p in HYPERPARAMETERS if p in r and pd.notna(r[p])}})
            mlflow.log_metrics({"validation_score": float(r["validation"]), "test_score": float(r["test"]),
                                "episodes": float(r["episodes"]), "steps": float(r["steps"]),
                                "training_time_s": float(r["time"])})
    summary = (runs.groupby("config", sort=False)
                   .agg(method=("method", "first"), test_score=("test", "mean"), test_std=("test", "std"),
                        validation=("validation", "mean"), episodes=("episodes", "mean"), time_s=("time", "mean"))
                   .round(2))
    summary.to_csv("outputs/summary_by_config.csv")
    return runs, summary


# ----------------------------------------------------------------------------------------------
# 4. package: the agent code is taken from the notebook cells tagged "agent"
# ----------------------------------------------------------------------------------------------
HEADER = '''# Generated by pipeline.py from the cells tagged "agent" in mountain_car_tdsp.ipynb - do not edit
import math, random, time
import numpy as np
import gymnasium as gym
_env = gym.make("MountainCar-v0")
(PMIN, VMIN), (PMAX, VMAX) = [[round(float(x), 6) for x in b] for b in (_env.observation_space.low, _env.observation_space.high)]
GOAL, FORCE, GRAVITY, MAX_STEPS = _env.unwrapped.goal_position, _env.unwrapped.force, _env.unwrapped.gravity, _env.spec.max_episode_steps
VAL_SEED = 50_000
'''


def export_agent_code():
    with open(NOTEBOOK) as f:
        nb = json.load(f)
    cells = ["".join(c["source"]) for c in nb["cells"]
             if c["cell_type"] == "code" and "agent" in c.get("metadata", {}).get("tags", [])]
    if not cells:
        raise SystemExit('No notebook cell is tagged "agent".')
    with open(AGENT_CODE, "w") as f:
        f.write(HEADER + "\n\n".join(cells) + "\n")
    sys.path.insert(0, os.path.dirname(os.path.abspath(AGENT_CODE)))    # importable now (signature inference)
    importlib.invalidate_caches()
    return len(cells)


class MountainCarAgent(mlflow.pyfunc.PythonModel):
    """MLflow model: input = rows (position, velocity); output = action (0 left, 1 no push, 2 right)."""

    def load_context(self, context):
        import agent_code                                    # shipped with the model (code_paths)
        with open(context.artifacts["agent"], "rb") as f:
            agent = pickle.load(f)
        cfg, model = agent["cfg"], agent["model"]
        if cfg["method"] == "DQN":
            self.policy = agent_code.dqn_policy(model)
        else:
            self.policy = agent_code.tabular_policy(model, agent_code.TileCoder(cfg["cells"], cfg.get("tilings", 1)))

    def predict(self, context, model_input, params=None):
        states = np.asarray(model_input[["position", "velocity"]], dtype=float)
        return np.array([self.policy(s) for s in states])


# ----------------------------------------------------------------------------------------------
# 5. register: quality gate, then MLflow Model Registry
# ----------------------------------------------------------------------------------------------
def register_best(runs):
    with open("models/best_agent.pkl", "rb") as f:
        agent = pickle.load(f)
    row = runs[(runs["config"] == agent["name"]) & (runs["seed"] == agent["seed"])].iloc[0]
    mlflow.set_tags({"best_config": agent["name"], "best_seed": int(agent["seed"])})
    mlflow.log_metrics({"best_validation_score": float(row["validation"]), "best_test_score": float(row["test"])})
    if row["test"] < THRESHOLD:
        raise SystemExit(f"Model gate failed: test score {row['test']:.1f} is below the threshold {THRESHOLD}.")
    kwargs = dict(python_model=MountainCarAgent(), artifacts={"agent": "models/best_agent.pkl"}, code_paths=[AGENT_CODE],
                  input_example=pd.DataFrame({"position": [-0.5], "velocity": [0.0]}), registered_model_name=MODEL_NAME)
    try:
        info = mlflow.pyfunc.log_model(name="agent", **kwargs)              # MLflow 3
    except TypeError:
        info = mlflow.pyfunc.log_model(artifact_path="agent", **kwargs)     # MLflow 2
    return agent, row, info


# ----------------------------------------------------------------------------------------------
# 6. deploy: the registered model drives the car in Gymnasium (episodes never used before)
# ----------------------------------------------------------------------------------------------
def deployment_check(info, n_episodes=20):
    import gymnasium as gym
    try:
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/latest")
        source = f"models:/{MODEL_NAME}/latest"
    except Exception:                                       # older MLflow versions: load by run URI
        model, source = mlflow.pyfunc.load_model(info.model_uri), info.model_uri
    env, scores = gym.make("MountainCar-v0"), []
    for i in range(n_episodes):
        s, _ = env.reset(seed=900_000 + i)
        score, done = 0, False
        while not done:
            a = int(model.predict(pd.DataFrame({"position": [float(s[0])], "velocity": [float(s[1])]}))[0])
            s, r, terminated, truncated, _ = env.step(a)
            score, done = score + r, terminated or truncated
        scores.append(score)
    return source, float(np.mean(scores)), float(np.mean(np.array(scores) > -200))


# ----------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="1 seed and small budgets (smoke test)")
    parser.add_argument("--reuse-drive", action="store_true", help="reuse the runs saved on Google Drive")
    parser.add_argument("--skip-execute", action="store_true", help="use the outputs of the last notebook run")
    parser.add_argument("--notebook", default=NOTEBOOK, help="path of the notebook to run")
    args = parser.parse_args()
    set_notebook(args.notebook)

    params = dict(QUICK if args.quick else FULL, USE_DRIVE=False,
                  RUN_DIR=DRIVE_RUNS if args.reuse_drive and os.path.isdir(DRIVE_RUNS) else ("runs_quick" if args.quick else "runs"))
    mlflow.set_tracking_uri("sqlite:///" + os.path.abspath("mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=f"pipeline {'quick' if args.quick else 'full'} {time.strftime('%Y-%m-%d %H:%M')}"):
        mlflow.log_params({k: str(v) for k, v in params.items()})

        if args.skip_execute:
            log("execute", "skipped (outputs of the last run are used)")
        else:
            log("execute", f"running {NOTEBOOK} with {params}")
            seconds = execute_notebook(params)
            mlflow.log_metric("notebook_time_s", seconds)
            mlflow.log_artifact(EXECUTED)
            log("execute", f"done in {seconds:.0f} s")

        quality = check_data()
        mlflow.log_artifact("data/quality.json")
        log("check", f"data quality gate passed ({len(quality)} checks, 0 violations)")

        runs, summary = track_runs()
        mlflow.log_artifact("outputs/summary_by_config.csv")
        mlflow.log_artifact("models/runs.csv")
        if os.path.isdir("figures"):
            mlflow.log_artifacts("figures", artifact_path="figures")
        log("track", f"{len(runs)} training runs logged ({runs['config'].nunique()} configurations)")
        print(summary.to_string())

        n = export_agent_code()
        mlflow.log_artifact(AGENT_CODE)
        log("package", f"agent code exported from {n} notebook cells tagged 'agent'")

        agent, row, info = register_best(runs)
        log("register", f"{agent['name']} (seed {agent['seed']}) registered as '{MODEL_NAME}' "
                        f"(validation {row['validation']:.1f}, test {row['test']:.1f})")

        source, score, success = deployment_check(info)
        mlflow.log_metrics({"deployment_score": score, "deployment_success_rate": success})
        log("deploy", f"model loaded from {source}: mean score {score:.1f}, success {success:.0%} on 20 new episodes")
        if score < THRESHOLD:
            raise SystemExit(f"Deployment gate failed: {score:.1f} < {THRESHOLD}")
    log("done", "pipeline finished")


if __name__ == "__main__":
    main()
