from contextlib import asynccontextmanager
from pathlib import Path
import pickle

import gymnasium as gym
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .agent_code import TileCoder, tabular_policy

ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = ROOT / "models" / "best_agent.pkl"
    if not path.exists():
        path = ROOT / "best_agent.pkl"
    with path.open("rb") as f:
        agent = pickle.load(f)
    cfg = agent["cfg"]
    if cfg["method"] == "DQN":
        raise ValueError("This demo expects a tabular agent.")
    app.state.agent = agent
    app.state.coder = TileCoder(cfg["cells"], cfg.get("tilings", 1))
    app.state.policy = tabular_policy(agent["model"], app.state.coder)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:4200"],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class SimulationRequest(BaseModel):
    seed: int | None = Field(default=None, ge=0)


@app.get("/agent")
def get_agent():
    agent = app.state.agent
    return {"name": agent["name"], "seed": agent["seed"], "cfg": agent["cfg"]}


@app.post("/simulate")
def simulate(request: SimulationRequest):
    env = gym.make("MountainCar-v0")
    steps = []
    try:
        state, _ = env.reset(seed=request.seed)
        while True:
            action = int(app.state.policy(state))
            f = app.state.coder(state)
            W = app.state.agent["model"]
            q = [float(sum(W[3 * x + a] for x in f)) for a in (0, 1, 2)]
            steps.append({"position": float(state[0]), "velocity": float(state[1]),
                          "action": action, "q_values": q})
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                return {"steps": steps, "total_steps": len(steps), "terminated": bool(terminated),
                        "final_position": float(state[0]), "final_velocity": float(state[1])}
    finally:
        env.close()
