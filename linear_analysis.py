import torch
import numpy as np

from pitching_env_dqn import BaseballPitchingEnv, EnvConfig
from q4_linear_torch import Linear
from configs.config_train_baseball_linear import config

import pandas as pd

hitters_data = pd.read_excel('Game7_Dodgers_BlueJays_Starters_Ordered.xlsx')

hitters_data['1B%'] = hitters_data['singles'] / hitters_data['pa']
hitters_data['2B%'] = hitters_data['doubles'] / hitters_data['pa']
hitters_data['3B%'] = hitters_data['triples'] / hitters_data['pa']
hitters_data['HR%'] = hitters_data['hrs'] / hitters_data['pa']
hitters_data['BB%'] = hitters_data['bb'] / hitters_data['pa']
hitters_data['Out%'] = 1 - (hitters_data['1B%']+hitters_data['2B%']+hitters_data['3B%']+hitters_data['HR%']+hitters_data['BB%'])

tor_hitters = hitters_data[hitters_data['Team'] == 'Blue Jays']
la_hitters = hitters_data[hitters_data['Team'] == 'Dodgers']

pitchers_data = pd.read_excel('Game7_Dodgers_BlueJays_Pitchers_Filtered_Ordered.xlsx')

pitchers_data['1B%'] = pitchers_data['singles'] / pitchers_data['pa']
pitchers_data['2B%'] = pitchers_data['doubles'] / pitchers_data['pa']
pitchers_data['3B%'] = pitchers_data['triples'] / pitchers_data['pa']
pitchers_data['HR%'] = pitchers_data['hrs'] / pitchers_data['pa']
pitchers_data['BB%'] = pitchers_data['bb'] / pitchers_data['pa']
pitchers_data['Out%'] = 1 - (pitchers_data['1B%']+pitchers_data['2B%']+pitchers_data['3B%']+pitchers_data['HR%']+pitchers_data['BB%'])

tor_pitchers = pitchers_data[pitchers_data['Team'] == 'Blue Jays']
la_pitchers = pitchers_data[pitchers_data['Team'] == 'Dodgers']


EVENT_COLS = ["Out%", "BB%", "1B%", "2B%", "3B%", "HR%"]

def row_to_probs(row):
    p = row[EVENT_COLS].to_numpy(dtype=float)
    p = np.clip(p, 0.0, None)
    return p / p.sum()

# Dodgers batters vs Blue Jays pitchers (your stated goal)
la_hitters = la_hitters.reset_index(drop=True)
batters = [row_to_probs(la_hitters.loc[i]) for i in range(9)]

tor_pitchers = tor_pitchers.reset_index(drop=True)
pitchers = {pid: row_to_probs(tor_pitchers.loc[pid]) for pid in range(tor_pitchers.shape[0])}
n_relievers = len(pitchers) - 1   


env = BaseballPitchingEnv(
    EnvConfig(
        n_relievers= n_relievers,
        max_inning_runs=10,
        obs_as_image=True,
    ),
    rng_seed=None,
    batters= batters,
    pitchers=pitchers
)

model = Linear(env, config)

state_dict = torch.load(config.model_output, map_location="cpu")
model.q_network.load_state_dict(state_dict)
model.q_network.eval()


W = model.q_network.weight.detach().cpu().numpy()
b = model.q_network.bias.detach().cpu().numpy()

feature_names = [
  "outs","on1","on2","on3","score_clip","current_pitcher","batter_index","bf_clip",
  "inning_norm","batter_strength_now","batter_strength_next"
]

pitcher_names = tor_pitchers["player_name"].tolist()

action_labels = [f"keep_pitcher ({pitcher_names[0]})"] + [
    f"reliever_{i} ({pitcher_names[i]})"
    for i in range(1, n_relievers + 1)
]

action_names = action_labels


for a, action in enumerate(action_names):
    print(f"\nAction: {action}")
    for f, fname in enumerate(feature_names):
        print(f"  {fname:15s}: {W[a, f]:+.3f}")
