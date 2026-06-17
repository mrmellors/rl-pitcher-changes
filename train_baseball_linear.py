"""train_baseball_linear.py

Mirror of q6_train_atari_linear.py, but for your baseball pitching environment.

How to use:
    python train_baseball_linear.py

Notes:
- This uses the *Linear* DQN (q4_linear_torch.Linear), which is the right starter
  for your 7-feature state.
- Your baseball env is wrapped to look like a MinAtar env (it provides num_actions()
  and state_shape()).

If you want to tune hyperparameters, do it in your config file in configs/.
"""
import numpy as np
import pandas as pd

import logging

from q3_schedule import LinearExploration, LinearSchedule
from q4_linear_torch import Linear

from utils.general import export_mean_plot


from configs.config_train_baseball_linear import config


from pitching_env_dqn import BaseballPitchingEnv, EnvConfig

import os
os.makedirs(config.output_path, exist_ok=True)

from utils.general import export_histogram, export_plot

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



if __name__ == "__main__":
    logging.getLogger("matplotlib.font_manager").disabled = True

    # Build the baseball environment.
    # obs_as_image=True makes obs shape (1,1,7) so your Linear network works unchanged.
    env = BaseballPitchingEnv(
        EnvConfig(
            n_relievers= n_relievers,
            max_inning_runs=10,
            obs_as_image=True,
        ),
        rng_seed=None,
        batters = batters,
        pitchers = pitchers
    )

    num_runs = getattr(config, "num_runs", 3)

    for i in range(num_runs):
        # exploration strategy (epsilon-greedy)
        exp_schedule = LinearExploration(env, config.eps_begin, config.eps_end, config.eps_nsteps)

        # learning rate schedule
        lr_schedule = LinearSchedule(config.lr_begin, config.lr_end, config.lr_nsteps)

        # train model
        model = Linear(env, config)
        model.run(exp_schedule, lr_schedule, run_idx=i + 1)
    
    
    export_plot(
        model.eval_runs_allowed,
        "Runs Allowed per Game",
        f"{config.output_path}/runs_allowed.png"
    )

    export_plot(
        model.eval_pitching_changes,
        "Pitching Changes per Game",
        f"{config.output_path}/pitching_changes.png"
    )

    export_histogram(
        model.eval_runs_allowed,
        xlabel="Runs Allowed per Game",
        filename=f"{config.output_path}/runs_allowed_hist.png"
    )

    export_histogram(
        model.eval_pitching_changes,
        xlabel="Pitching Changes per Game",
        filename=f"{config.output_path}/pitching_changes_hist.png"
)



    # Optional: if you used export_mean_plot in your Atari script, you can keep it here too.
    # from utils.general import export_mean_plot
    # export_mean_plot("Scores", config.plot_output, config.output_path)
