# TileCoder and tabular_policy extracted verbatim from notebook agent cells.
import gymnasium as gym

_env = gym.make("MountainCar-v0")
(PMIN, VMIN), (PMAX, VMAX) = [[round(float(x), 6) for x in b] for b in (_env.observation_space.low, _env.observation_space.high)]
GOAL, FORCE, GRAVITY, MAX_STEPS = _env.unwrapped.goal_position, _env.unwrapped.force, _env.unwrapped.gravity, _env.spec.max_episode_steps
_env.close()
VAL_SEED = 50_000

class TileCoder:
    """k uniform n x n grids shifted by a fraction of a cell (k = 1: the article's grid); Q = sum over the k cells."""
    def __init__(self, n, k=1):
        self.k, self.n1, self.ip, self.iv = k, n + 1, n / (PMAX - PMIN), n / (VMAX - VMIN)
        self.size = k * self.n1 ** 2
        self.shifts = [(t / k / self.ip, (3 * t / k) % 1 / self.iv) for t in range(k)]
    def __call__(self, s):
        p, v = s[0] - PMIN, s[1] - VMIN
        return [(t * self.n1 + int((p + sp) * self.ip)) * self.n1 + int((v + sv) * self.iv)
                for t, (sp, sv) in enumerate(self.shifts)]

def tabular_policy(W, coder):
    def policy(s):
        f = coder(s); q = [sum(W[3 * x + a] for x in f) for a in (0, 1, 2)]
        return q.index(max(q))
    return policy
