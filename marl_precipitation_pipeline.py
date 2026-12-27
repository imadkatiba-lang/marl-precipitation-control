#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-agent reinforcement learning for counterfactual precipitation control over the Moroccan Atlantic
domain, based on ERA5 hourly data.

Steps: K-means clusters and climatic regimes, gradient-boosted rainfall surrogate, PPO agents (one per
cluster and action budget), evaluation on January 2026, baselines, ablations, equal-budget test, day-block
bootstrap, GATv2 with Integrated Gradients, tables and figures.

Input (ERA5 hourly data on single levels, https://doi.org/10.24381/cds.adbb2d47), in the folder --base:
    <year>/data_stream-oper_stepType-instant.nc
    <year>/data_stream-oper_stepType-accum.nc

Usage:
    python marl_precipitation_pipeline.py --base /path/to/ERA5 --out /path/to/results
    python marl_precipitation_pipeline.py --base /path/to/ERA5 --out /path/to/test --quick
"""
import argparse, json, os, sys, textwrap, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.patches
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler
from stable_baselines3 import PPO

# =====================================================================================================
# 1. SETTINGS
# =====================================================================================================
_p = argparse.ArgumentParser(description="MARL precipitation pipeline")
_p.add_argument("--base", default=os.environ.get("MARL_BASE_DIR", "."), help="folder with the ERA5 files")
_p.add_argument("--out", default=os.environ.get("MARL_OUT_DIR", ""), help="output folder")
_p.add_argument("--jobs", type=int, default=int(os.environ.get("MARL_JOBS", 0)), help="training processes (0 = automatic)")
_p.add_argument("--quick", action="store_true", default=os.environ.get("MARL_QUICK", "0") == "1",
                help="short functional test on a small sample")
_p.add_argument("--force", action="store_true", help="train again the agents already saved")
_p.add_argument("--figures-only", action="store_true", help="redraw Figs. 2 to 4 from the saved tables")
ARGS, _ = _p.parse_known_args()          # parse_known_args: also works inside a notebook
BASE, QUICK = ARGS.base, ARGS.quick
OUT = ARGS.out or os.path.join(BASE, "RESULTS_PIPELINE" + ("_QUICK" if QUICK else ""))

SEED = 42
TRAIN_YEARS, VAL_YEARS, TEST_YEARS = [2010, 2022], [2024], [2026]
FEATURES = ["u10", "v10", "d2m", "t2m", "msl", "tcc", "blh", "tcwv", "wind_speed",
            "month_sin", "month_cos", "hour_sin", "hour_cos"]         # order of the agents' input
RAW_VARS = ["u10", "v10", "d2m", "t2m", "msl", "tcc", "blh", "tcwv", "tp"]

# Controlled variables (levers): feature name and sign of the shift
LEVERS = {"TCWV": ("tcwv", +1.0), "TCC": ("tcc", +1.0), "BLH": ("blh", -1.0), "MSLP": ("msl", -1.0)}
LEVER_COL = np.array([FEATURES.index(f) for f, _ in LEVERS.values()])
SIGN = np.array([s for _, s in LEVERS.values()])

# Maximum shift, for an action a = 1 (kg m-2, fraction, m, hPa). The three variants are independent PPO
# agents that differ only by this budget (low, medium, high): the LITE variants use neither the centralised
# critic of MAPPO nor the sequential update of HAPPO.
BUDGET = {"IPPO":       np.array([0.012, 0.008,  6.0, 5.0]),
          "MAPPO_LITE": np.array([0.016, 0.012,  8.0, 7.0]),
          "HAPPO_LITE": np.array([0.020, 0.016, 10.0, 9.0])}
VARIANTS = list(BUDGET)

# Intervention cost C = sum_j w_j |shift_j|, about one unit per natural standard deviation
COST_W = np.array([0.1758, 2.5524, 0.00232, 0.1700])

# Reward.  asymmetric (main): rainy state  dP + 0.20 dp_rain - 0.02 C - 0.01 R
#                             other state                    - 0.01 C - 0.01 R
#          symmetric (ablation): the first line on every state.
W_PRAIN, W_COST_RAINY, W_COST_DRY, W_OOD = 0.20, 0.02, 0.01, 0.01
REWARDS = ["asymmetric", "symmetric"]
MAIN_REWARD = "asymmetric"
RAIN_CENTRE, RAIN_SHARPNESS = 0.01, 5.0                               # p_rain = sigmoid(5 (P - 0.01))
RAINY = 0.05                                                          # rain-favourable: P_hat > 0.05 mm/h
EVENT = 0.10                                                          # observed event for F1 / CSI (mm/h)

N_CLUSTERS, KMEANS_INIT = 12, 20
SURROGATE = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.01)
SURROGATE_ROWS = 800_000
AGENT_ROWS, PPO_STEPS = 60_000, 15_000
PPO_KW = dict(learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=5, gamma=0.95, gae_lambda=0.9,
              ent_coef=0.01, vf_coef=0.5, clip_range=0.2, max_grad_norm=0.5)   # policy: 2 x 64 tanh
AGENT_SEEDS = [int(q) for q in os.environ.get("MARL_SEEDS", "42,43,44,45,46").split(",")]   # 42 = main run

K_SIGMA, K_REF = [0.05, 0.10, 0.25, 0.50, 1.00], 0.25
N_BOOT = 1000
MIN_RAINY_HOURS, MIN_EFFECT = 5, 1e-3                                 # per cell; mm/h
GAT = dict(k=8, hidden=64, heads=4, dropout=0.10, lr=1e-3, weight_decay=1e-4, epochs=600, patience=60,
           ig_steps=48, block_deg=1.0, w_ig=0.6, w_occ=0.4)

if QUICK:
    SURROGATE_ROWS, AGENT_ROWS, PPO_STEPS, AGENT_SEEDS, N_BOOT = 60_000, 3_000, 1_024, [42, 43], 100
    GAT.update(epochs=30, ig_steps=8)

DIRS = {k: os.path.join(OUT, k) for k in ("agents", "tables", "figures", "models")}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def choose_jobs():
    """Training processes that fit in the free memory (Linux, WSL); all the cores elsewhere."""
    cores = os.cpu_count() or 1
    try:
        with open("/proc/meminfo") as fh:
            free = next(int(q.split()[1]) for q in fh if q.startswith("MemAvailable")) / 1024 ** 2
    except (OSError, StopIteration):
        return ARGS.jobs or cores
    fit = max(1, min(cores, int((free - 2.0) / 0.6)))
    log(f"{free:.1f} GB of free memory, {cores} cores, {ARGS.jobs or fit} training processes")
    if free < 3.0 and not QUICK:
        raise MemoryError("less than 3 GB of free memory: close other programs, or raise the memory of WSL "
                          "in C:\\Users\\<name>\\.wslconfig ([wsl2] memory=6GB), then run wsl --shutdown")
    return ARGS.jobs or fit


def save_table(df, name):
    df.to_csv(os.path.join(DIRS["tables"], name + ".csv"), index=False)
    return df


# =====================================================================================================
# 2. DATA
# =====================================================================================================
def load_era5():
    """Hourly fields as {variable: (time, cell) float32} in degC, hPa, mm, plus hours, years and grid."""
    years = TRAIN_YEARS + VAL_YEARS + TEST_YEARS
    parts, times = {v: [] for v in RAW_VARS}, []
    for y in years:
        f = [os.path.join(BASE, str(y), f"data_stream-oper_stepType-{s}.nc") for s in ("instant", "accum")]
        for q in f:
            if not os.path.exists(q):
                raise FileNotFoundError(f"{q} not found (see Input at the top of this file)")
        a, b = xr.open_dataset(f[0]).load(), xr.open_dataset(f[1]).load()
        if not np.array_equal(a["valid_time"].values, b["valid_time"].values):
            raise ValueError(f"{y}: instantaneous and accumulated files have different hours")
        for v in RAW_VARS:
            parts[v].append((b if v == "tp" else a)[v].values)
        times.append(pd.DatetimeIndex(a["valid_time"].values))
        lat, lon = a["latitude"].values, a["longitude"].values
    fields = {v: np.concatenate(p) for v, p in parts.items()}
    times = times[0].append(times[1:])
    for v in ("d2m", "t2m"):
        fields[v] = fields[v] - np.float32(273.15)      # K -> degC
    fields["msl"] = fields["msl"] / np.float32(100)     # Pa -> hPa
    fields["tp"] = fields["tp"] * np.float32(1000)      # m -> mm
    fields = {v: a.reshape(len(times), -1).astype(np.float32) for v, a in fields.items()}
    if any(not np.isfinite(a).all() for a in fields.values()):
        raise ValueError("missing values in the ERA5 fields")
    fields["wind_speed"] = np.hypot(fields["u10"], fields["v10"])
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return fields, times, la.ravel(), lo.ravel()


def feature_matrix(fields, times, mask):
    """Rows ordered by hour, then by cell."""
    n = fields["tp"].shape[1]
    t = times[mask]
    ang = {"month": 2 * np.pi * t.month.values / 12, "hour": 2 * np.pi * t.hour.values / 24}
    X = np.empty((mask.sum() * n, len(FEATURES)), dtype=np.float32)
    for j, f in enumerate(FEATURES):
        if f in fields:
            X[:, j] = fields[f][mask].ravel()
        else:
            name, fun = f.split("_")
            X[:, j] = np.repeat(getattr(np, fun)(ang[name]), n)
    return X, fields["tp"][mask].ravel()


# =====================================================================================================
# 3. CLIMATIC CLUSTERS AND REGIMES
# =====================================================================================================
def label_regimes(stats):
    """Quantile rules on the cluster means, applied in this order."""
    q = lambda c, p: stats[c].quantile(p)
    humid = (stats.tp_mean >= q("tp_mean", .65)) & (stats.tcwv_mean >= q("tcwv_mean", .50))
    dry = (stats.tp_mean <= q("tp_mean", .35)) & (stats.tcwv_mean <= q("tcwv_mean", .50))
    windy = stats.wind_speed_mean >= q("wind_speed_mean", .65)
    deep = stats.blh_mean >= q("blh_mean", .75)
    return np.select([humid, windy, dry, deep],
                     ["humid_rain_favorable", "windy_transport", "dry_limited", "deep_boundary_layer"],
                     "transition")


def make_clusters(fields, times, lat, lon):
    # descriptors use the training years only
    m = np.isin(times.year, TRAIN_YEARS)
    d = pd.DataFrame({"latitude": lat, "longitude": lon, "tp_mean": fields["tp"][m].mean(0, dtype=float),
                      "tp_std": fields["tp"][m].std(0, dtype=float, ddof=1)})
    for v in ("tcwv", "tcc", "wind_speed", "blh", "msl", "t2m"):
        d[v + "_mean"] = fields[v][m].mean(0, dtype=float)
    lab = KMeans(N_CLUSTERS, n_init=KMEANS_INIT, random_state=SEED).fit_predict(StandardScaler().fit_transform(d))
    order = d.groupby(lab)["tp_mean"].mean().sort_values(ascending=False).index    # 0 = wettest cluster
    d["cluster_id"] = pd.Series(range(N_CLUSTERS), index=order)[lab].values
    d.insert(0, "cell_id", np.arange(len(d)))
    st = d.groupby("cluster_id").agg(n_cells=("cell_id", "size"), **{
        c: (c, "mean") for c in d.columns if c.endswith("_mean") or c in ("latitude", "longitude")}).reset_index()
    st["regime"] = label_regimes(st)
    d["regime"] = st.set_index("cluster_id")["regime"].loc[d["cluster_id"]].values
    save_table(d, "clusters_by_cell"), save_table(st, "cluster_stats")
    return d, st


# =====================================================================================================
# 4. FROZEN RAINFALL SURROGATE
# =====================================================================================================
class RainSurrogate:
    """Robust scaling + gradient-boosted trees. The scaler also standardises the agents' observations."""

    def __init__(self, scaler, model):
        self.scaler, self.model = scaler, model
        trees = [p[0].nodes for p in model._predictors]     # flat copy for fast one-row predictions
        n = max(len(t) for t in trees)
        pad = lambda k, dt: np.stack([np.pad(t[k].astype(dt), (0, n - len(t))) for t in trees])
        self.leaf, self.feat = pad("is_leaf", bool), pad("feature_idx", np.int64)
        self.thr, self.val = pad("num_threshold", float), pad("value", float)
        self.kids = np.stack([pad("right", np.int64), pad("left", np.int64)], -1)
        self.row, self.base = np.arange(len(trees)), float(np.ravel(model._baseline_prediction)[0])

    def scale(self, X):
        return (X - self.scaler.center_) / self.scaler.scale_

    def predict(self, X, chunk=1_000_000):
        return np.concatenate([np.maximum(self.model.predict(self.scale(X[i:i + chunk].astype(np.float64))), 0.0)
                               for i in range(0, len(X), chunk)]) if len(X) else np.empty(0)

    def predict_shifted(self, X, shifts, chunk=500_000):
        """Rainfall after the lever shifts, by blocks to limit the memory."""
        return np.concatenate([self.predict(shift_state(X[i:i + chunk], shifts[i:i + chunk]))
                               for i in range(0, len(X), chunk)])

    def predict_one(self, x):
        z, r, node = (x - self.scaler.center_) / self.scaler.scale_, self.row, np.zeros(len(self.row), np.int64)
        while not self.leaf[r, node].all():
            go_left = (z[self.feat[r, node]] <= self.thr[r, node]).astype(np.int64)
            node = np.where(self.leaf[r, node], node, self.kids[r, node, go_left])
        return max(self.base + self.val[r, node].sum(), 0.0)


def rain_probability(p):
    return 1.0 / (1.0 + np.exp(-RAIN_SHARPNESS * (np.asarray(p) - RAIN_CENTRE)))


def skill(y, p):
    y, p = y.astype(float), p.astype(float)
    r = np.corrcoef(y, p)[0, 1]
    o, f = y >= EVENT, p >= EVENT
    hit, fa, miss = (o & f).sum(), (~o & f).sum(), (o & ~f).sum()
    return {"RMSE": np.sqrt(np.mean((y - p) ** 2)), "MAE": np.abs(y - p).mean(), "R2": r2_score(y, p),
            "KGE": 1 - np.sqrt((r - 1) ** 2 + (p.std() / y.std() - 1) ** 2 + (p.mean() / y.mean() - 1) ** 2),
            "F1": 2 * hit / (2 * hit + fa + miss), "CSI": hit / (hit + fa + miss),
            "mean_observed": y.mean(), "mean_predicted": p.mean(), "share_rain_favourable": (p > RAINY).mean()}


def fit_surrogate(X, y):
    idx = np.sort(np.random.default_rng(SEED).choice(len(X), min(SURROGATE_ROWS, len(X)), replace=False))
    scaler = RobustScaler().fit(X[idx].astype(np.float64))
    model = HistGradientBoostingRegressor(random_state=SEED, **SURROGATE).fit(
        scaler.transform(X[idx].astype(np.float64)), y[idx])
    s = RainSurrogate(scaler, model)
    ref = s.predict(X[:200])
    if np.abs(np.array([s.predict_one(x.astype(float)) for x in X[:200]]) - ref).max() > 1e-9:
        raise RuntimeError("the one-row tree evaluation does not match scikit-learn")
    joblib.dump({"scaler": scaler, "model": model, "features": FEATURES}, os.path.join(DIRS["models"], "surrogate.joblib"))
    return s


# =====================================================================================================
# 5. ENVIRONMENT, REWARD AND AGENTS
# =====================================================================================================
def shift_state(X, shifts):
    """Add the lever shifts and keep the state physical."""
    Z = np.array(X, dtype=np.float64)
    Z[..., LEVER_COL] += shifts
    Z[..., FEATURES.index("tcc")] = np.clip(Z[..., FEATURES.index("tcc")], 0, 1)
    for v in ("blh", "tcwv"):
        Z[..., FEATURES.index(v)] = np.maximum(Z[..., FEATURES.index(v)], 0)
    return Z


def ood_penalty(Z, mean, sd):
    """R: mean excess of |z| above 3 over the input features (z-scores of the training years)."""
    return np.maximum(np.abs((Z - mean) / sd) - 3.0, 0).mean(-1)


def reward_fn(kind, p0, p1, shifts, ood):
    cost = np.abs(shifts) @ COST_W
    gain = (p1 - p0) + W_PRAIN * (rain_probability(p1) - rain_probability(p0)) - W_COST_RAINY * cost
    if kind == "asymmetric":
        gain = np.where(p0 > RAINY, gain, -W_COST_DRY * cost)
    return gain - W_OOD * ood


class RainControlEnv(gym.Env):
    """One cluster. Each step is one real cell-hour of the training years, in shuffled order: a shift
    changes the rainfall of its own hour only, the next state does not depend on it. The action space is
    [0, 1]^4 and the task is continuing (no terminal state)."""

    def __init__(self, X, surrogate, budget, reward, zstat, seed):
        self.X, self.s, self.budget, self.kind, self.zstat = X, surrogate, budget, reward, zstat
        self.obs = np.clip(surrogate.scale(X.astype(np.float64)), -10, 10).astype(np.float32)
        self.p0 = surrogate.predict(X)
        self.observation_space = gym.spaces.Box(-10, 10, (len(FEATURES),), np.float32)
        self.action_space = gym.spaces.Box(0, 1, (4,), np.float32)
        self.order, self.t = np.random.default_rng(seed).permutation(len(X)), 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.obs[self.order[self.t]], {}

    def step(self, action):
        i = self.order[self.t]
        shifts = np.clip(action, 0, 1) * self.budget * SIGN
        z = shift_state(self.X[i], shifts)
        r = float(reward_fn(self.kind, self.p0[i], self.s.predict_one(z), shifts, ood_penalty(z, *self.zstat)))
        self.t = (self.t + 1) % len(self.order)
        return self.obs[self.order[self.t]], r, False, False, {}


def agent_path(reward, seed, variant, cluster):
    return os.path.join(DIRS["agents"], f"{reward}_seed{seed}_{variant}_cluster{cluster:02d}.zip")


def train_agent(path, X, surrogate, budget, reward, zstat, seed):
    torch.set_num_threads(1)
    env = RainControlEnv(X, surrogate, budget, reward, zstat, seed)
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **PPO_KW)
    model.learn(PPO_STEPS)
    tmp = path[:-4] + ".part.zip"
    model.save(tmp)
    os.replace(tmp, path)       # an interrupted run never leaves a truncated agent
    return path


def policy_actions(path, obs):
    model = PPO.load(path, device="cpu")
    with torch.no_grad():
        return np.concatenate([model.policy._predict(torch.as_tensor(obs[i:i + 500_000]), deterministic=True).numpy()
                               for i in range(0, len(obs), 500_000)]).clip(0, 1)


# =====================================================================================================
# 6. STATISTICS
# =====================================================================================================
class DayBootstrap:
    """Resamples whole days, because the hours of a day are strongly dependent. Every quantity uses the
    same resampled days, so that differences are paired."""

    def __init__(self, day):
        self.day, self.nd = day, int(day.max()) + 1
        self.draw = np.random.default_rng(SEED).integers(0, self.nd, (N_BOOT, self.nd))

    def means(self, x, sel=None):
        d, v = (self.day, x) if sel is None else (self.day[sel], x[sel])
        s, c = np.bincount(d, v, self.nd), np.bincount(d, minlength=self.nd).astype(float)
        return s[self.draw].sum(1) / np.maximum(c[self.draw].sum(1), 1)

    def ci(self, x, sel=None):
        lo, hi = np.percentile(self.means(x, sel), [2.5, 97.5])
        return {"mean": float(np.mean(x if sel is None else x[sel])), "ci_lo": float(lo), "ci_hi": float(hi)}


# =====================================================================================================
# 7. GRAPH ATTENTION SURROGATE AND ATTRIBUTIONS
# =====================================================================================================
class GATv2Layer(nn.Module):
    """GATv2 (Brody et al., 2022): e_ij = a . LeakyReLU(W_l x_j + W_r x_i)."""

    def __init__(self, d_in, d_out, heads, dropout):
        super().__init__()
        self.h, self.d, self.p = heads, d_out, dropout
        self.wl, self.wr = nn.Linear(d_in, heads * d_out, bias=False), nn.Linear(d_in, heads * d_out, bias=False)
        self.att, self.bias = nn.Parameter(torch.empty(heads, d_out)), nn.Parameter(torch.zeros(heads * d_out))
        for w in (self.wl.weight, self.wr.weight, self.att):
            nn.init.xavier_uniform_(w)

    def forward(self, x, edges):
        src, dst, n = edges[0], edges[1], x.size(0)
        xl, xr_ = self.wl(x).view(n, self.h, self.d), self.wr(x).view(n, self.h, self.d)
        e = (F.leaky_relu(xl[src] + xr_[dst], 0.2) * self.att).sum(-1)
        top = torch.full((n, self.h), -1e30, dtype=e.dtype).scatter_reduce(
            0, dst[:, None].expand_as(e), e.detach(), reduce="amax")
        w = torch.exp(e - top[dst])
        w = w / (torch.zeros(n, self.h, dtype=e.dtype).index_add(0, dst, w)[dst] + 1e-16)
        w = F.dropout(w, self.p, self.training)
        out = torch.zeros(n, self.h, self.d, dtype=x.dtype).index_add(0, dst, xl[src] * w[..., None])
        return out.reshape(n, -1) + self.bias


class GATv2Net(nn.Module):
    def __init__(self, d_in, hidden, heads, dropout):
        super().__init__()
        d = hidden * heads
        self.p = dropout
        self.g1, self.n1 = GATv2Layer(d_in, hidden, heads, dropout), nn.LayerNorm(d)
        self.g2, self.n2 = GATv2Layer(d, hidden, heads, dropout), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, edges):
        h = F.dropout(F.gelu(self.n1(self.g1(x, edges))), self.p, self.training)
        return self.mlp(F.gelu(self.n2(self.g2(h, edges)))).squeeze(-1)


def graph_attribution(variant, X, y, lon, lat, n_state):
    """Learn the cell response y from mean state and mean shifts, then attribute it to the four levers.
    The baseline is the true no-action state (shifts = 0)."""
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // len(VARIANTS)))
    _, nb = NearestNeighbors(n_neighbors=GAT["k"] + 1).fit(np.c_[lon, lat]).kneighbors(np.c_[lon, lat])
    i, j, me = np.repeat(np.arange(len(X)), GAT["k"]), nb[:, 1:].ravel(), np.arange(len(X))
    edges = torch.tensor(np.unique(np.c_[[i, j], [j, i], [me, me]], axis=1), dtype=torch.long)
    # whole 1-degree blocks go to train / validation / test, to limit spatial leakage
    blk = pd.factorize(pd.Series(np.floor(lon / GAT["block_deg"]) * 1000 + np.floor(lat / GAT["block_deg"])))[0]
    perm = np.random.default_rng(SEED).permutation(blk.max() + 1)[blk] / (blk.max() + 1)
    tr, va, te = perm < 0.70, (perm >= 0.70) & (perm < 0.85), perm >= 0.85
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    ym, ys = y[tr].mean(), y[tr].std() + 1e-8
    xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor((y - ym) / ys, dtype=torch.float32)
    net = GATv2Net(X.shape[1], GAT["hidden"], GAT["heads"], GAT["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=GAT["lr"], weight_decay=GAT["weight_decay"])
    trt, vat, best, state, bad = torch.tensor(tr), torch.tensor(va), np.inf, None, 0
    for _ in range(GAT["epochs"]):
        net.train(), opt.zero_grad()
        F.smooth_l1_loss(net(xt, edges)[trt], yt[trt]).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), net.eval()
        with torch.no_grad():
            v = F.mse_loss(net(xt, edges)[vat], yt[vat]).item()
        if v < best:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= GAT["patience"]:
                break
    net.load_state_dict(state), net.eval()
    torch.save({"state_dict": state, "mean": mu, "std": sd, "y_mean": ym, "y_std": ys, "config": GAT},
               os.path.join(DIRS["models"], f"gatv2_{variant}.pt"))
    f = lambda z: net(z, edges)
    cols = [n_state + k for k in range(4)]
    base = xt.clone()
    base[:, cols] = torch.tensor(-mu[cols] / sd[cols], dtype=torch.float32)
    diff, ig, occ = xt - base, np.zeros((len(X), 4)), np.zeros((len(X), 4))
    with torch.no_grad():
        pred = f(xt).numpy() * ys + ym
        none = f(base).numpy() * ys + ym
    for k, c in enumerate(cols):
        v = torch.zeros_like(xt)
        v[:, c] = diff[:, c]
        for s in range(GAT["ig_steps"]):                    # midpoint rule, Jacobian-vector products
            z = base + (s + 0.5) / GAT["ig_steps"] * diff
            ig[:, k] += torch.autograd.functional.jvp(f, z, v)[1].detach().numpy() * ys / GAT["ig_steps"]
        with torch.no_grad():
            z = xt.clone()
            z[:, c] = base[:, c]
            occ[:, k] = pred - (f(z).numpy() * ys + ym)
    info = {"variant": variant, "n_cells": len(X), "test_R2": r2_score(y[te], pred[te]),
            "test_RMSE": float(np.sqrt(np.mean((y[te] - pred[te]) ** 2))),
            "ig_completeness_mean_abs_error": float(np.abs(ig.sum(1) - (pred - none)).mean()),
            "mean_abs_effect": float(np.abs(pred - none).mean())}
    return ig, occ, info


def dominant(score):
    """Lever with the largest positive effect, or 'none' below MIN_EFFECT."""
    s = np.maximum(score, 0)
    return np.where(s.max(1) < MIN_EFFECT, "none", np.array(list(LEVERS))[s.argmax(1)])


# =====================================================================================================
# 8. FIGURES
# =====================================================================================================
LEVER_COLOR = {"TCWV": "#2c6fbb", "TCC": "#2a9d8f", "BLH": "#e9a03b", "MSLP": "#b2182b"}
VARIANT_COLOR = {"IPPO": "#4C72B0", "MAPPO_LITE": "#DD8452", "HAPPO_LITE": "#55A868"}
REGIME_COLOR = {"humid_rain_favorable": "#1f78b4", "windy_transport": "#33a02c", "transition": "#ff7f00",
                "dry_limited": "#e6c27a", "deep_boundary_layer": "#6a3d9a"}
_MAP = {"tried": False, "outline": None}


def set_style():
    from matplotlib import font_manager
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    if os.path.isdir(os.path.join(here, "fonts")):
        for f in os.listdir(os.path.join(here, "fonts")):
            if f.endswith(".ttf"):
                font_manager.fontManager.addfont(os.path.join(here, "fonts", f))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Lato", "Arial", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "legend.frameon": False, "pdf.fonttype": 42, "font.size": 7, "axes.titlesize": 7,
                         "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "mathtext.fontset": "custom",
                         "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold"})
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def save_figure(fig, name, tight=True):
    """PNG and PDF; with MARL_TIFF=1 also a 1000 dpi TIFF."""
    box = "tight" if tight else None
    fig.savefig(os.path.join(DIRS["figures"], name + ".png"), dpi=300, bbox_inches=box, facecolor="white")
    fig.savefig(os.path.join(DIRS["figures"], name + ".pdf"), dpi=600, bbox_inches=box, facecolor="white")
    if os.environ.get("MARL_TIFF", "0") == "1":
        fig.savefig(os.path.join(DIRS["figures"], name + ".tif"), dpi=1000, bbox_inches=box, facecolor="white",
                    pil_kwargs={"compression": "tiff_lzw"})
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)


def map_geometries():
    """Coastline and outer contour of Morocco (Natural Earth, public domain, downloaded once).
    The maps are drawn without them when the download is impossible."""
    if not _MAP["tried"]:
        _MAP["tried"] = True
        try:
            import urllib.request
            from shapely.geometry import shape
            from shapely.ops import unary_union
            geo = {}
            for name in ("ne_50m_coastline", "ne_50m_admin_0_countries"):
                q = os.path.join(OUT, "map_data", name + ".geojson")
                if not os.path.exists(q):
                    os.makedirs(os.path.dirname(q), exist_ok=True)
                    url = f"https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{name}.geojson"
                    urllib.request.urlretrieve(url, q)
                with open(q, encoding="utf-8") as fh:
                    geo[name] = json.load(fh)["features"]
            mar = unary_union([shape(f["geometry"]) for f in geo["ne_50m_admin_0_countries"]
                               if f["properties"]["ADM0_A3"] in ("MAR", "SAH")]).buffer(0.02).buffer(-0.02)
            rings = [g.exterior for g in getattr(mar, "geoms", [mar])]
            _MAP["outline"] = [shape(f["geometry"]) for f in geo["ne_50m_coastline"]] + rings
        except Exception as e:
            log(f"maps drawn without coastline ({type(e).__name__}: {e})")
    return _MAP["outline"]


def draw_map(ax, lon, lat):
    ext = [lon.min() - .2, lon.max() + .2, lat.min() - .2, lat.max() + .2]
    for g in map_geometries() or []:
        for line in getattr(g, "geoms", [g]):
            x, y = np.array(line.coords)[:, :2].T
            if x.max() > ext[0] and x.min() < ext[1] and y.max() > ext[2] and y.min() < ext[3]:
                ax.plot(x, y, color="#1d1d1d", lw=0.8, zorder=10)
    ax.set_xlim(ext[:2]), ax.set_ylim(ext[2:])
    ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean()))), ax.set_facecolor("#f2efe8")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4)), ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.spines[["top", "right"]].set_visible(True), ax.grid(lw=.25, color="#9a9a9a", alpha=.6, ls=":")
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):g}°W"), ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}°N")


def smooth_field(lon, lat, val, factor=6, sigma=1.5):
    """Continuous rendering of a cell field. NaN cells stay blank."""
    ulon, ulat = np.unique(lon), np.unique(lat)
    Z = np.full((len(ulat), len(ulon)), np.nan)
    Z[np.searchsorted(ulat, lat), np.searchsorted(ulon, lon)] = val
    ok = np.isfinite(Z)
    near = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    up = ndimage.gaussian_filter(ndimage.zoom(Z[tuple(near)], factor, order=1, mode="nearest"), sigma)
    up[ndimage.zoom(ok.astype(float), factor, order=1, mode="nearest") < 0.5] = np.nan
    return np.linspace(ulon[0], ulon[-1], up.shape[1]), np.linspace(ulat[0], ulat[-1], up.shape[0]), up


def figure_architecture(cstats, n_cells, n_hours):
    """Fig. 1, drawn from one layout (printed points, 372 pt wide): an editable .drawio file, an .svg with
    real text and a vector .pdf. Markup in the labels: _{subscript}, ^{superscript}."""
    import re
    from xml.sax.saxutils import escape
    from matplotlib.patches import FancyBboxPatch
    names = {"humid_rain_favorable": "humid", "windy_transport": "windy", "transition": "transition",
             "dry_limited": "dry-limited", "deep_boundary_layer": "deep BLH"}
    reg = textwrap.fill(", ".join(names[r] for r in names if r in set(cstats.regime)), 16, break_on_hyphens=False)
    layers = [
        ("1. Data layer", "#2E86C1", "#e3eef8", [
            "Hourly reanalysis\nJanuaries 2010,\n2022, 2024, 2026",
            f"{n_cells:,} cells at 0.25°\n{n_cells * n_hours / 1e6:.1f} M cell-hours",
            "8 predictors + W_{10}\n+ hour of day\ntarget: P",
            "Chronological split\ntrain 2010, 2022\nval 2024\ntest 2026"]),
        ("2. Regime layer", "#1E8449", "#e4f4ea", [
            "10 descriptors\nper cell\n(train years only)", f"K-means, K = {N_CLUSTERS}\n{N_CLUSTERS} climatic\nclusters",
            f"Quantile rules\n{cstats.regime.nunique()} regimes:\n" + reg]),
        ("3. Surrogate layer", "#B9770E", "#fcf0dc", [
            "HistGradient-\nBoosting\nP\u0302 = f_{\u03b8}(x)", "Frozen during\ncontrol, shared\nby all agents",
            "Rain-favourable\nstate:\nP\u0302 > 0.05 mm h^{\u22121}"]),
        ("4. Control layer", "#A04000", "#fbebe1", [
            "4 actions in [0, 1]\n+TCWV, +TCC\n\u2212BLH, \u2212MSLP\nreward only on\nrain-favourable\nstates",
            *(f"{v.replace('_LITE', '-lite')}\n{b} budget\n{N_CLUSTERS} PPO agents"
              for v, b in zip(VARIANTS, ("low", "medium", "high"))),
            "one agent per cluster,\nsame observations,\nsurrogate and reward"]),
        ("5. Evaluation layer", "#7D3C98", "#f2e8f6", [
            "Held-out test 2026\n\u0394P, \u0394p_{rain}, cost\nrainy vs dry", "Baselines and\nreward ablation",
            "Attribution\nGATv2 + IG\n+ occlusion", "Validation by\ndirect occlusion\nof the frozen\nsurrogate",
            "Ablation and\nequal-budget test\n(shifts in \u03c3)"])]
    W, H, lh, ink, line = 372.0, 302.0, 1.22, "#111820", "#4a5a68"
    colw = (W - 1.6 - 4 * 3.6) / 5
    boxes, links = [], []       # box: id, x, y, w, h, text, fill, stroke, size, colour, italic
    boxes.append(("root", .8, 1.0, W - 1.6, 27.0, "Climate-regime multi-agent RL framework\nbounded counterfactual "
                  "control of hourly precipitation over the Moroccan Atlantic domain", "#273746", "#273746", 8.2, "#ffffff", False))
    for k, (title, stroke, fill, leaves) in enumerate(layers):
        x, prev = .8 + k * (colw + 3.6), f"L{k + 1}"
        boxes.append((prev, x, 44.0, colw, 17.0, title, stroke, stroke, 7.6, "#ffffff", False))
        links.append(("root", prev))
        hs = [t.count("\n") * 7.2 * lh + 16.2 for t in leaves]
        gap, y = (H - 1 - 69 - sum(hs)) / (len(leaves) - 1), 69.0
        for j, (h, t) in enumerate(zip(hs, leaves)):
            note = t.startswith("one agent")
            boxes.append((f"L{k + 1}_{j + 1}", x, y, colw, h, t, "none" if note else "#ffffff" if "PPO" in t else fill,
                          "none" if note else stroke, 7.2, "#4a3a2a" if note else ink, note))
            if not note:
                links.append((prev, f"L{k + 1}_{j + 1}"))
            prev, y = f"L{k + 1}_{j + 1}", y + h + gap
    at = {b[0]: b for b in boxes}
    seg = [(W / 2, 28, W / 2, 36), (.8 + colw / 2, 36, W - .8 - colw / 2, 36)]
    for a, b in links:
        x = at[b][1] + colw / 2
        seg.append((x, 36 if a == "root" else at[a][2] + at[a][4], x, at[b][2]))
    marks = re.compile(r"([_^])\{([^}]*)\}")

    fig = plt.figure(figsize=(W / 72, H / 72))              # vector PDF
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(H, 0), ax.axis("off")
    for s in seg:
        ax.plot(s[::2], s[1::2], color=line, lw=.9, zorder=1)
    texts = []
    for cid, x, y, w, h, text, fill, stroke, fs, col, ital in boxes:
        if fill != "none":
            ax.add_patch(FancyBboxPatch((x + 3.5, y + 3.5), w - 7, h - 7, boxstyle="round,pad=3.5,rounding_size=3.5",
                                        fc=fill, ec=stroke, lw=.9, zorder=2))
        rows = text.split("\n")
        for i, r in enumerate(rows):
            r = marks.sub(lambda m: f"${m[1]}{{\\mathregular{{{m[2]}}}}}$", r)
            r = r.replace("P\u0302", r"$\mathbf{\hat{P}}$")
            texts.append((cid, w, ax.text(x + w / 2, y + h / 2 + (i - (len(rows) - 1) / 2) * fs * lh, r, fontsize=fs, color=col,
                          ha="center", va="center_baseline", style="italic" if ital else "normal",
                          fontweight="normal" if ital else "bold", zorder=3)))
    fig.canvas.draw()
    for cid, w, t in texts:
        if t.get_window_extent().width * 72 / fig.dpi > w - 3:
            log(f"Fig. 1: text wider than its box in {cid}")
    save_figure(fig, "Fig1_architecture", tight=False)

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    svg += [f'<line x1="{a:.2f}" y1="{b:.2f}" x2="{c:.2f}" y2="{d:.2f}" stroke="{line}" stroke-width="0.9"/>' for a, b, c, d in seg]
    mx = [f'<mxfile host="app.diagrams.net"><diagram id="fig1" name="Fig1"><mxGraphModel grid="0" page="1" pageWidth="{W:.0f}" '
          f'pageHeight="{H:.0f}"><root><mxCell id="0"/><mxCell id="1" parent="0"/>']
    for cid, x, y, w, h, text, fill, stroke, fs, col, ital in boxes:
        rows, look = text.split("\n"), 'font-style="italic"' if ital else 'font-weight="bold"'
        if fill != "none":
            svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="3.5" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>')
        svg.append(f'<text font-family="Lato, Arial" font-size="{fs}" {look} fill="{col}" text-anchor="middle">')
        for i, r in enumerate(rows):
            r = marks.sub(lambda m: f'<tspan font-size="{fs * .72:.1f}" baseline-shift="{"-22%" if m[1] == "_" else "45%"}">{m[2]}</tspan>', escape(r))
            svg.append(f'<tspan x="{x + w / 2:.2f}" y="{y + h / 2 + (i - (len(rows) - 1) / 2) * fs * lh + .36 * fs:.2f}">{r}</tspan>')
        svg.append("</text>")
        label = "<br>".join(marks.sub(lambda m: f"<su{'b' if m[1] == '_' else 'p'}>{m[2]}</su{'b' if m[1] == '_' else 'p'}>", escape(r)) for r in rows)
        mx.append(f'<mxCell id="{cid}" value="{escape(label, {chr(34): "&quot;"})}" style="rounded=1;arcSize=10;whiteSpace=wrap;html=1;'
                  f'fontFamily=Lato;fontSize={fs};fontStyle={2 if ital else 1};fontColor={col};fillColor={fill};strokeColor={stroke};" '
                  f'vertex="1" parent="1"><mxGeometry x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" as="geometry"/></mxCell>')
    for i, (a, b) in enumerate(links):
        mx.append(f'<mxCell id="e{i}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=none;strokeColor={line};exitX=0.5;exitY=1;'
                  f'entryX=0.5;entryY=0;" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')
    for ext, body in (("svg", svg + ["</svg>"]), ("drawio", mx + ["</root></mxGraphModel></diagram></mxfile>"])):
        with open(os.path.join(DIRS["figures"], "Fig1_architecture." + ext), "w", encoding="utf-8") as fh:
            fh.write("\n".join(body))


# Figs. 2 to 4 are drawn at their printed size (text width of 372 pt).
PRINT_W = 372 / 72.27


def figure_clusters(cells, stats):
    fig, ax = plt.subplots(figsize=(0.5 * PRINT_W, 3.05), layout="constrained")
    lon, lat = cells.longitude.values, cells.latitude.values
    stack = [smooth_field(lon, lat, (cells.cluster_id == c).values.astype(float), 8, 4) for c in stats.cluster_id]
    x, y = stack[0][:2]
    lab = np.argmax([s[2] for s in stack], 0)
    names = [r for r in REGIME_COLOR if r in set(stats.regime)]
    code = np.array([names.index(r) for r in stats.regime])[lab]
    ax.pcolormesh(x, y, code, cmap=matplotlib.colors.ListedColormap([REGIME_COLOR[r] for r in names]),
                  vmin=-.5, vmax=len(names) - .5, alpha=.85, shading="auto", rasterized=True)
    for c in stats.cluster_id:
        ax.contour(x, y, (lab == c).astype(float), [0.5], colors="white", linewidths=.7)
        s = cells[cells.cluster_id == c]
        k = ((s.longitude - s.longitude.median()) ** 2 + (s.latitude - s.latitude.median()) ** 2).idxmin()
        ax.text(s.longitude[k], s.latitude[k], str(c), ha="center", va="center", fontsize=7, fontweight="bold",
                zorder=12, bbox=dict(boxstyle="circle,pad=.2", fc="white", ec="#333", lw=.5))
    draw_map(ax, lon, lat)
    ax.legend(handles=[matplotlib.patches.Patch(color=REGIME_COLOR[r], label=r.replace("_", " ")) for r in names],
              loc="upper center", bbox_to_anchor=(.5, -.07), ncol=2, handlelength=1.2, columnspacing=1)
    save_figure(fig, "Fig2_clusters_regimes", tight=False)


def figure_levers(ablation, equal, used):
    from matplotlib.lines import Line2D
    fig, (a, b) = plt.subplots(1, 2, figsize=(PRINT_W, 2.3), layout="constrained")
    for k, v in enumerate(VARIANTS):
        s = ablation[ablation.variant == v].set_index("lever").loc[list(LEVERS), "share_of_gain_lost_pct"].values
        x = np.arange(4) + (k - 1) * .27
        a.bar(x, np.abs(s), .27, label=v, facecolor=[VARIANT_COLOR[v] if q >= 0 else "white" for q in s],
              edgecolor=VARIANT_COLOR[v], lw=.6, hatch=["" if q >= 0 else "////" for q in s])
        for xi, q in zip(x, s):
            a.text(xi, max(abs(q), 1e-3) * 1.4, f"{q:.2g}" if abs(q) < 10 else f"{q:.1f}", ha="center", va="bottom",
                   rotation=90, fontsize=7)
    a.set_yscale("log"), a.set_ylim(1e-3, 3e4), a.set_xticks(range(4)), a.set_xticklabels(LEVERS)
    a.yaxis.set_major_locator(matplotlib.ticker.LogLocator(10, numticks=10)), a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    a.set_ylabel("|Share of rainy gain lost| (%)"), a.set_title("(a) Leave-one-lever-out ablation", fontweight="bold")
    a.grid(axis="y", which="major", lw=.3, alpha=.5), a.set_axisbelow(True)
    a.legend(loc="upper left", ncol=3, handlelength=1, columnspacing=.8, handletextpad=.4)
    b.axvspan(*used, color=LEVER_COLOR["MSLP"], alpha=.08, lw=0)
    b.text(np.sqrt(used[0] * used[1]), .98, "MSLP shift\nused by agents", transform=b.get_xaxis_transform(), ha="center",
           va="top", fontsize=7, color="#7f1d1d")
    for norm, ls in (("pooled", "-"), ("per_cell", "--")):
        for L in LEVERS:
            s = equal[(equal.normalisation == norm) & (equal.lever == L)]
            b.plot(s.k_sigma, s["mean"], ls, marker="o", ms=2.5, lw=1, color=LEVER_COLOR[L])
            b.fill_between(s.k_sigma, s.ci_lo, s.ci_hi, color=LEVER_COLOR[L], alpha=.15 if norm == "pooled" else .07, lw=0)
    b.axhline(0, color="#777", lw=.6), b.set_xscale("log"), b.set_xticks(K_SIGMA), b.minorticks_off()
    b.set_xticklabels([f"{k:g}" for k in K_SIGMA])
    b.set_xlabel("Same shift for every lever (σ)")
    b.set_ylabel("Mean ΔP (mm/h)"), b.set_title("(b) Equal-budget test", fontweight="bold")
    b.grid(axis="y", lw=.3, alpha=.5)
    h = [Line2D([], [], color=LEVER_COLOR[L], lw=1.2, label=L) for L in LEVERS] + \
        [Line2D([], [], color="#444", lw=1, ls=q, label=n) for q, n in (("-", "pooled σ"), ("--", "per-cell σ"))]
    b.legend(handles=h, loc="upper left", bbox_to_anchor=(0, .86), handlelength=1.6, labelspacing=.3)
    save_figure(fig, "Fig3_ablation_equal_budget", tight=False)


def figure_sensitivity(occl):
    levels = np.linspace(0, max(np.nanpercentile(occl["max_loss"], 98), 1e-6), 25)
    fig, axes = plt.subplots(1, 3, figsize=(PRINT_W, 2.65), sharey=True)
    fig.subplots_adjust(left=.075, right=.99, top=.88, bottom=.31, wspace=.06)
    for ax, v in zip(axes, VARIANTS):
        s = occl[occl.variant == v]
        x, y, Z = smooth_field(s.longitude.values, s.latitude.values, s.max_loss.values, sigma=2.4)
        im = ax.contourf(x, y, Z, levels=levels, cmap="YlGnBu", extend="max", zorder=3)
        ax.contour(x, y, Z, levels=levels[4::4], colors="#2b3a47", linewidths=.2, alpha=.45, zorder=4)
        draw_map(ax, s.longitude.values, s.latitude.values)
        ax.set_title(f"{v}\nmedian {s.max_loss.median():.3f}, P90 {s.max_loss.quantile(.9):.3f} mm/h",
                     fontweight="bold", color="#243746", pad=3)
    cb = fig.colorbar(im, cax=fig.add_axes([.30, .15, .40, .03]), orientation="horizontal",
                      label="Rainfall lost when the dominant lever is removed (mm/h)")
    cb.locator = matplotlib.ticker.MaxNLocator(6)
    cb.update_ticks()
    fig.legend(handles=[matplotlib.patches.Patch(fc="#f2efe8", ec="#999", lw=.4,
                                                 label="fewer than 5 rain-\nfavourable hours")],
               loc="lower left", bbox_to_anchor=(.74, .1), handlelength=1.2, handletextpad=.4)
    save_figure(fig, "Fig4_sensitivity_three_variants", tight=False)


def redraw_figures():
    """--figures-only: Figs. 2 to 4 from the tables of a finished run (no data, training or computation)."""
    tab = lambda n: pd.read_csv(os.path.join(DIRS["tables"], n + ".csv"))
    set_style()
    cells, stats = tab("clusters_by_cell"), tab("cluster_stats")
    abl, budget = tab("lever_ablation"), tab("action_budgets")
    used = budget[budget.lever == "MSLP"].mean_abs_shift_in_sigma
    figure_clusters(cells, stats)
    figure_levers(abl[abl.group == "all"], tab("equal_budget"), (used.min(), used.max()))
    figure_sensitivity(tab("lever_by_cell"))
    log(f"Figs. 2 to 4 redrawn in {DIRS['figures']}")


# =====================================================================================================
# 9. PIPELINE
# =====================================================================================================
def main():
    t0, n_jobs = time.time(), choose_jobs()
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)
    set_style()
    summary = {"quick_test": QUICK, "main_reward": MAIN_REWARD, "agent_seeds": AGENT_SEEDS}

    # ---------------------------------------------------------------- data, clusters, surrogate
    log("reading ERA5")
    fields, times, lat, lon = load_era5()
    n_cells = len(lat)
    cells, cstats = make_clusters(fields, times, lat, lon)
    cl_of, reg_of = cells.cluster_id.values, cells.regime.values
    log("clusters:\n" + cstats[["cluster_id", "n_cells", "tp_mean", "tcwv_mean", "wind_speed_mean", "latitude", "regime"]]
        .round(3).to_string(index=False))
    Xtr, ytr = feature_matrix(fields, times, np.isin(times.year, TRAIN_YEARS))
    Xte, yte = feature_matrix(fields, times, np.isin(times.year, TEST_YEARS))
    if QUICK:       # first ten days of the test month
        Xte, yte = Xte[:240 * n_cells], yte[:240 * n_cells]
    Xva, yva = feature_matrix(fields, times, np.isin(times.year, VAL_YEARS))
    log("training the rainfall surrogate")
    S = fit_surrogate(Xtr, ytr)
    p0 = S.predict(Xte)
    skills = pd.DataFrame([{"split": n, **skill(y, p)} for n, y, p in
                           (("train", ytr, S.predict(Xtr)), ("validation", yva, S.predict(Xva)), ("test", yte, p0))])
    save_table(skills, "surrogate_skill")
    log("surrogate:\n" + skills.round(4).to_string(index=False))
    del Xva, yva
    zstat = np.array([[Xtr[:, j].mean(dtype=float), Xtr[:, j].std(dtype=float)] for j in range(len(FEATURES))]).T
    zstat[1][zstat[1] < 1e-6] = 1.0         # the month is constant (January only)

    # ---------------------------------------------------------------- agents
    cell_tr, jobs = np.tile(np.arange(n_cells), len(Xtr) // n_cells), []
    rows_of = {c: np.flatnonzero(cl_of[cell_tr] == c) for c in range(N_CLUSTERS)}
    for seed in AGENT_SEEDS:
        for c in range(N_CLUSTERS):
            r = rows_of[c]      # the same training rows for every variant and reward: paired comparisons
            r = np.random.default_rng([seed, c]).choice(r, min(AGENT_ROWS, len(r)), replace=False)
            for reward in REWARDS:
                for v in VARIANTS:
                    q = agent_path(reward, seed, v, c)
                    if ARGS.force or not os.path.exists(q):
                        jobs.append((q, r, BUDGET[v], reward, seed))
    log(f"training {len(jobs)} agents on {n_jobs} processes")
    if jobs:
        t = time.time()
        joblib.Parallel(n_jobs=n_jobs, verbose=5, max_nbytes=None)(
            joblib.delayed(train_agent)(q, Xtr[r], S, b, reward, zstat, seed) for q, r, b, reward, seed in jobs)
        log(f"agents trained in {(time.time() - t) / 60:.1f} min")
    del Xtr, ytr, cell_tr, rows_of

    # ---------------------------------------------------------------- evaluation on the test year
    log("evaluating the policies on the test year")
    obs = np.empty_like(Xte)
    for i in range(0, len(Xte), 500_000):
        obs[i:i + 500_000] = np.clip(S.scale(Xte[i:i + 500_000].astype(np.float64)), -10, 10)
    n_h = len(Xte) // n_cells
    cell = np.tile(np.arange(n_cells), n_h)
    day = np.repeat(np.arange(n_h) // 24, n_cells)
    cl = cl_of[cell]
    idx_cl = [np.flatnonzero(cl == c) for c in range(N_CLUSTERS)]
    rainy = p0 > RAINY
    Xr, p0r, clr, cellr = Xte[rainy], p0[rainy], cl[rainy], cell[rainy]
    boot = DayBootstrap(day[rainy])
    acts, gains, rows = {}, {}, []
    for reward in REWARDS:
        for seed in AGENT_SEEDS:
            for v in VARIANTS:
                A = np.empty((len(Xte), 4), np.float32)
                for c in range(N_CLUSTERS):
                    A[idx_cl[c]] = policy_actions(agent_path(reward, seed, v, c), obs[idx_cl[c]])
                sh = A * BUDGET[v] * SIGN
                dP = S.predict_shifted(Xte, sh) - p0
                cost = np.abs(sh) @ COST_W
                g = dP[rainy]
                rows.append({"reward": reward, "seed": seed, "variant": v, "mean_dP_rainy": g.mean(),
                             "median_dP_rainy": np.median(g), "positive_share_rainy": (g > 0).mean(),
                             "cost_rainy": cost[rainy].mean(), "mean_dP_dry": dP[~rainy].mean(),
                             "cost_dry": cost[~rainy].mean(),
                             "cost_ratio_dry_rainy": cost[~rainy].mean() / cost[rainy].mean(),
                             "gain_per_cost": g.mean() / cost[rainy].mean(),
                             **{f"mean_action_{L}": A[rainy, k].mean() for k, L in enumerate(LEVERS)},
                             **{f"dP_cluster_{c}": g[clr == c].mean() for c in range(N_CLUSTERS)}})
                if seed == SEED and reward == MAIN_REWARD:
                    acts[v], gains[v] = sh, g
    runs = save_table(pd.DataFrame(rows), "all_runs")
    main_runs = runs[(runs.reward == MAIN_REWARD) & (runs.seed == SEED)]
    glob = main_runs.drop(columns=[c for c in runs if c.startswith("dP_cluster")])
    glob = pd.concat([glob.reset_index(drop=True), pd.DataFrame([
        {k: q for k, q in boot.ci(gains[v]).items() if k != "mean"} for v in VARIANTS])], axis=1)
    save_table(glob, "table1_global")
    sel = ["mean_dP_rainy", "positive_share_rainy", "cost_rainy", "mean_dP_dry", "cost_dry", "cost_ratio_dry_rainy"]
    seeds = runs.groupby(["reward", "variant"], sort=False)[sel].agg(["mean", "min", "max"])
    seeds.columns = ["_".join(c) for c in seeds.columns]
    save_table(seeds.reset_index(), "seeds_and_reward_ablation")
    log("main run:\n" + glob.drop(columns=["reward", "seed"]).round(4).T.to_string())
    log("all seeds, both rewards:\n" + seeds.round(4).T.to_string())

    np.savez_compressed(os.path.join(OUT, "test_controls_main_run.npz"), tp_before=p0.astype(np.float32),
                        cluster_id=cl_of, **{f"shifts_{v}": acts[v].astype(np.float32) for v in VARIANTS})

    # ---------------------------------------------------------------- clusters, regimes, variant ranking
    rows = []
    for name, ids in [("all", None)] + [(f"cluster_{c}", clr == c) for c in range(N_CLUSTERS)] + \
                     [(f"regime_{r}", reg_of[cellr] == r) for r in sorted(set(reg_of))]:
        b = {v: boot.means(gains[v], ids) for v in VARIANTS}
        d = b["HAPPO_LITE"] - b["IPPO"]
        pick = slice(None) if ids is None else ids
        rows.append({"group": name, "regime": cstats.regime[int(name[8:])] if name.startswith("cluster") else "",
                     "n_states": len(p0r) if ids is None else int(ids.sum()),
                     **{f"dP_{v}": gains[v][pick].mean() for v in VARIANTS},
                     "HAPPO_minus_IPPO_lo": np.percentile(d, 2.5), "HAPPO_minus_IPPO_hi": np.percentile(d, 97.5),
                     "P_order_I_M_H": np.mean((b["IPPO"] < b["MAPPO_LITE"]) & (b["MAPPO_LITE"] < b["HAPPO_LITE"]))})
    groups = save_table(pd.DataFrame(rows), "gains_by_group")
    log("gains by group:\n" + groups.round(4).to_string(index=False))

    # ---------------------------------------------------------------- simple baselines
    rng, rows = np.random.default_rng(SEED), []
    for v in VARIANTS:
        sh = acts[v][rainy]
        only = lambda x: np.c_[np.zeros((len(sh), 3)), x]
        cmean = np.array([sh[clr == c, 3].mean() for c in range(N_CLUSTERS)])
        policies = {"learned": sh, "random": rng.random(sh.shape) * BUDGET[v] * SIGN,
                    "maximum": np.tile(BUDGET[v] * SIGN, (len(sh), 1)),
                    "constant_pressure": only(np.full(len(sh), sh[:, 3].mean())),
                    "constant_pressure_by_cluster": only(cmean[clr])}
        for name, q in policies.items():
            Z = shift_state(Xr, q)
            p1 = S.predict(Z)
            rows.append({"variant": v, "policy": name, "mean_dP": (p1 - p0r).mean(),
                         "mean_reward": reward_fn(MAIN_REWARD, p0r, p1, q, ood_penalty(Z, *zstat)).mean(),
                         "cost": (np.abs(q) @ COST_W).mean(), "mean_pressure_shift_hPa": q[:, 3].mean(),
                         "learned_over_policy": gains[v].mean() / (p1 - p0r).mean(),
                         **{"learned_minus_" + k: q_ for k, q_ in boot.ci(gains[v] - (p1 - p0r)).items()}})
    bases = save_table(pd.DataFrame(rows), "baselines")
    log("baselines:\n" + bases.round(4).to_string(index=False))

    # ---------------------------------------------------------------- lever ablation and direct occlusion
    abl, occl = [], []
    hours = np.bincount(cellr, minlength=n_cells)
    keep = hours >= MIN_RAINY_HOURS
    per_cell = lambda x: np.bincount(cellr, x, n_cells)[keep] / hours[keep]
    for v in VARIANTS:
        sh, p1, loss = acts[v][rainy], gains[v] + p0r, []
        for k, L in enumerate(LEVERS):
            q = sh.copy()
            q[:, k] = 0
            loss.append(p1 - S.predict_shifted(Xr, q))
            for name, ids in [("all", slice(None))] + [(r, reg_of[cellr] == r) for r in sorted(set(reg_of))]:
                abl.append({"group": name, "variant": v, "lever": L, "gain_lost": loss[-1][ids].mean(),
                            "share_of_gain_lost_pct": 100 * loss[-1][ids].mean() / gains[v][ids].mean(),
                            "mean_abs_action": np.abs(sh[ids][:, k]).mean() / BUDGET[v][k]})
        L_ = np.stack([per_cell(x) for x in loss], 1)
        o = cells.loc[keep, ["cell_id", "latitude", "longitude", "cluster_id", "regime"]].assign(variant=v)
        o[[f"loss_{L}" for L in LEVERS]] = L_
        occl.append(o.assign(max_loss=np.maximum(L_, 0).max(1), dominant=dominant(L_)))
    abl, occl = save_table(pd.DataFrame(abl), "lever_ablation"), pd.concat(occl, ignore_index=True)
    log("ablation:\n" + abl[abl.group == "all"].round(4).to_string(index=False))

    # ---------------------------------------------------------------- equal-budget test, two normalisations
    lev = Xte[:, LEVER_COL].astype(float)
    sig = {"pooled": np.tile(lev.std(0), (len(Xr), 1)),
           "per_cell": lev.reshape(n_h, n_cells, 4).std(0)[cellr]}
    equal, ranks = [], []
    for norm, sd in sig.items():
        for k in K_SIGMA:
            resp = {}
            for j, L in enumerate(LEVERS):
                q = np.zeros((len(Xr), 4))
                q[:, j] = SIGN[j] * k * sd[:, j]
                resp[L] = S.predict_shifted(Xr, q) - p0r
                equal.append({"normalisation": norm, "k_sigma": k, "lever": L, **boot.ci(resp[L])})
            R = np.stack(list(resp.values()), 1)
            best = lambda ids: list(LEVERS)[R[ids].mean(0).argmax()]
            top = pd.Series([best(clr == c) for c in range(N_CLUSTERS)])
            ranks.append({"normalisation": norm, "k_sigma": k,
                          **{f"clusters_led_by_{L}": int((top == L).sum()) for L in LEVERS},
                          **{f"states_led_by_{L}": (R.argmax(1) == j).mean() for j, L in enumerate(LEVERS)},
                          **{"TCWV_minus_MSLP_" + a: b for a, b in boot.ci(resp["TCWV"] - resp["MSLP"]).items()},
                          **{f"regime_{r}": best(reg_of[cellr] == r) for r in sorted(set(reg_of))}})
    equal, ranks = save_table(pd.DataFrame(equal), "equal_budget"), save_table(pd.DataFrame(ranks), "equal_budget_ranking")
    log("equal budget:\n" + equal.round(4).to_string(index=False) + "\n" + ranks.round(3).T.to_string())
    budget = pd.DataFrame([{"variant": v, "lever": L, "budget": BUDGET[v][j], "budget_in_sigma": BUDGET[v][j] / lev.std(0)[j],
                            "mean_abs_shift_in_sigma": np.abs(acts[v][rainy][:, j]).mean() / lev.std(0)[j]}
                           for v in VARIANTS for j, L in enumerate(LEVERS)])
    save_table(budget, "action_budgets")

    # ---------------------------------------------------------------- observed correlations
    ix = {f: Xte[:, i] for i, f in enumerate(FEATURES)}
    ix.update(tcwv_x_tcc=ix["tcwv"] * ix["tcc"], dew_point_depression=ix["t2m"] - ix["d2m"])
    wet = yte >= EVENT
    save_table(pd.DataFrame([{"variable": f, "spearman_all_hours": spearmanr(ix[f], yte)[0],
                              "spearman_wet_hours": spearmanr(ix[f][wet], yte[wet])[0]}
                             for f in ("tcwv_x_tcc", "tcwv", "tcc", "dew_point_depression", "msl", "blh", "wind_speed")]),
               "observed_correlations")

    # ---------------------------------------------------------------- GATv2, IG and agreement with occlusion
    log("graph attribution")
    jobs = []
    for v in VARIANTS:
        sh = acts[v][rainy]
        G = np.stack([per_cell(Xr[:, j].astype(float)) for j in range(len(FEATURES))] +
                     [per_cell(sh[:, j]) for j in range(4)], 1)
        jobs.append((v, G, per_cell(gains[v] + p0r), lon[keep], lat[keep], len(FEATURES)))
    res = joblib.Parallel(n_jobs=min(n_jobs, 3), max_nbytes=None)(joblib.delayed(graph_attribution)(*j) for j in jobs)
    info = []
    for v, (ig, oc, inf) in zip(VARIANTS, res):
        s = occl.variant == v
        dom = dominant(GAT["w_ig"] * np.maximum(ig, 0) + GAT["w_occ"] * np.maximum(oc, 0))
        both = (ig.max(1) >= MIN_EFFECT) & (oc.max(1) >= MIN_EFFECT)
        occl.loc[s, "gatv2_dominant"] = dom
        occl.loc[s, [f"ig_{L}" for L in LEVERS]] = ig
        inf.update(ig_vs_graph_occlusion_agreement=(ig.argmax(1) == oc.argmax(1))[both].mean(),
                   gatv2_vs_direct_occlusion_agreement=(dom == occl.loc[s, "dominant"].values).mean(),
                   **{f"direct_dominant_{L}": (occl.loc[s, "dominant"] == L).mean() for L in [*LEVERS, "none"]})
        info.append(inf)
    info = save_table(pd.DataFrame(info), "graph_attribution")
    save_table(occl, "lever_by_cell")
    log("attribution:\n" + info.round(5).T.to_string())

    # ---------------------------------------------------------------- figures and summary
    log("figures")
    figure_architecture(cstats, n_cells, len(times))
    figure_clusters(cells, cstats)
    used = budget[budget.lever == "MSLP"].mean_abs_shift_in_sigma
    figure_levers(abl[abl.group == "all"], equal, (used.min(), used.max()))
    figure_sensitivity(occl)
    summary.update(n_test_states=len(Xte), n_rain_favourable=int(rainy.sum()),
                   surrogate_test=skills.iloc[2].drop("split").to_dict(),
                   gains={v: boot.ci(gains[v]) for v in VARIANTS},
                   versions={m.__name__: m.__version__ for m in (np, pd, torch, gym)} |
                            {k: __import__(k).__version__ for k in ("sklearn", "stable_baselines3")},
                   minutes=round((time.time() - t0) / 60, 1))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    show = lambda title, d: f"\n## {title}\n" + d.to_csv(index=False, float_format="%.4g")
    with open(os.path.join(OUT, "SUMMARY.txt"), "w", encoding="utf-8") as fh:     # compact, for quick reading
        fh.write(json.dumps({k: summary[k] for k in ("quick_test", "agent_seeds", "n_test_states", "n_rain_favourable",
                                                     "minutes", "versions")}) + "\n")
        fh.write(show("clusters", cstats[["cluster_id", "n_cells", "latitude", "longitude", "tp_mean", "regime"]]))
        fh.write(show("surrogate", skills) + show("main run", glob.drop(columns=["reward", "seed"])))
        fh.write(show("seeds and rewards", seeds.reset_index()) + show("gains by group", groups))
        fh.write(show("baselines", bases) + show("lever ablation", abl[abl.group == "all"]))
        fh.write(show("budgets", budget) + show("equal budget", equal) + show("equal budget ranking", ranks))
        fh.write(show("graph attribution", info))
    log(f"done in {summary['minutes']} min, results in {OUT}")


if __name__ == "__main__":
    redraw_figures() if ARGS.figures_only else main()
