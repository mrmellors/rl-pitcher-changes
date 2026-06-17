"""
pitching_env_dqn.py

A DQN-friendly baseball pitching substitution environment.

Key changes vs your original pitching_env.py:
- No hard-coded pandas/Excel reads at import time (pass data in instead).
- Adds MinAtar-like API methods used by your DQN code: num_actions(), state_shape(), seed().
- Optionally returns observations in (H, W, C) format (default: 1x1x7) so your Linear DQN works
  without changing the network code.
- Removes debug prints inside the sampler (important for training speed).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


Event = str  # "out" | "bb" | "1b" | "2b" | "3b" | "hr"


@dataclass
class EnvConfig:
    n_relievers: int = 3
    max_inning_runs: int = 10


    score_clip: int = 5
    obs_as_image: bool = True  # if True -> (1,1,7); else -> (7,)

    innings_per_episode: int = 9  # 9 defensive half-innings in a "game"

    invalid_action_penalty: float = 5.0  
    # penalty for trying to re-use a pitcher 
    # this isn't possible in a real game and once you sub out a pitcher they can't go back in the game
    # have a fixed action space so we have to do this to get the agent to not take an action twice




class BaseballPitchingEnv:
    """
    Simple RL environment for pitcher substitution decisions
    in a single defensive half-inning.

    Events: ["out", "bb", "1b", "2b", "hr"]

    Observation (raw 7-vector):
        [outs, on1, on2, on3, score_clip, current_pitcher, batter_index]

    Actions:
        0 = keep current pitcher
        1..n_relievers = switch to that reliever id (also sets current_pitcher = action)
    """

    def __init__(
        self,
        config: EnvConfig = EnvConfig(),
        pitchers: Optional[Dict[int, np.ndarray]] = None,
        batters: Optional[List[np.ndarray]] = None,
        rng_seed: Optional[int] = None,
    ):
        self.config = config
        self.n_relievers = int(config.n_relievers)
        self.max_inning_runs = int(config.max_inning_runs)

        # Default toy probabilities if none provided.
        # Format: [out, bb, 1b, 2b, hr]
        self.pitchers: Dict[int, np.ndarray] = pitchers or {
            0: np.array([0.94, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=float),  # starter
            1: np.array([0.68, 0.10, 0.13, 0.05, 0.01, 0.03], dtype=float),  # reliever 1
            2: np.array([0.72, 0.07, 0.11, 0.06, 0.01, 0.03], dtype=float),  # reliever 2
            3: np.array([0.65, 0.11, 0.14, 0.05, 0.01, 0.04], dtype=float),  # reliever 3
        }

        self.batters: List[np.ndarray] = batters or [
            np.array([0.65, 0.08, 0.17, 0.05, 0.01, 0.04], dtype=float) for _ in range(9)
        ]

        base_dim = 11

        extra = self.n_relievers + 1  # this is for 

        self._obs_dim = base_dim + extra

        self.seed(rng_seed)
        self.reset()

    # ---------------------------------------------------------------------
    # MinAtar-like helpers expected by your DQN code
    # ---------------------------------------------------------------------
    def num_actions(self) -> int:
        """Total number of discrete actions."""
        return self.n_relievers + 1

    def state_shape(self) -> Tuple[int, int, int]:
        """
        Shape of an observation in (H, W, C).
        We encode the 7 raw features as channels in a 1x1 "image".
        """
        return (1, 1, self._obs_dim)

    def seed(self, seed: Optional[int] = None) -> None:
        """Set RNG seed for reproducibility."""
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)

    # ---------------------------------------------------------------------
    # Core env API
    # ---------------------------------------------------------------------

    def _reset_half_inning(self) -> None:
        self.outs = 0
        self.runners = [0, 0, 0]
        self.runs_allowed_this_half = 0
    
    def _switch_penalty(self, bf: int) -> float:
        p_max = 0.50   # penalty at bf=0
        p_min = 0.02   # penalty after "a while"
        k = 0.35
        return -(p_min + (p_max - p_min) * np.exp(-k * bf))
    
    def _batter_strength(self, batter_probs: np.ndarray) -> float:
        """
        Simple bounded 'danger' score from batter event probs.
        Uses expected bases per PA, clipped to [0, 2] then normalized to [0,1].
        """
        # batter_probs order: [out, bb, 1b, 2b, 3b, hr]
        p_out, p_bb, p_1b, p_2b, p_3b, p_hr = batter_probs

        exp_bases = 1*p_1b + 2*p_2b + 3*p_3b + 4*p_hr
        # clip and normalize so it stays stable for learning/plots
        exp_bases = float(np.clip(exp_bases, 0.0, 2.0))
        return exp_bases / 2.0


    def reset(self):
        # game/episode trackers
        self.half_inning = 1  # 1..9 (defensive half-innings)
        self.total_runs_allowed = 0

        # pitcher state persists across the whole game
        self.current_pitcher = 0
        self.bf_since_change = 0
        self.pitching_changes = 0
        self.pitching_changes_by_id = {}

        self.used_pitchers = set([self.current_pitcher])

        # lineup continues across the game
        self.batter_index = 0

        # score_diff is just "negative runs allowed" in this toy setup
        self.score_diff = 0

        # half-inning state
        self._reset_half_inning()

        return self._format_obs(self._get_obs_raw())

    
    

    def step(self, action: int):
        # --- make action robust to torch tensors / numpy scalars ---
        try:
            if hasattr(action, "item"):
                action = int(action.item())
            else:
                action = int(action)
        except Exception:
            raise ValueError(f"Action must be convertible to int, got {type(action)}: {action}")

        # NEW: initialize reward
        reward = 0.0

        # ----------------------------
        # NEW: handle pitcher switching
        # ----------------------------
        if action != 0:
            if not (1 <= action <= self.n_relievers):
                raise ValueError(f"Invalid action {action}. Expected 0..{self.n_relievers}.")

            # NEW: disallow re-entry (can't go back to a pitcher already used)
            if action in self.used_pitchers:
                # invalid: stay with current pitcher + big penalty
                reward -= float(self.config.invalid_action_penalty)
            elif action != self.current_pitcher:
                # valid new pitcher: apply decaying switch penalty + switch
                reward += float(self._switch_penalty(self.bf_since_change))
                self.current_pitcher = action
                self.bf_since_change = 0
                self.used_pitchers.add(action)

                # (optional) count pitching changes here if you’re tracking them
                self.pitching_changes += 1

        # ----------------------------
        # Simulate the plate appearance
        # ----------------------------
        batter_probs = self.batters[self.batter_index]
        pitcher_probs = self.pitchers[self.current_pitcher]

        event = self._sample_event_product(batter_probs, pitcher_probs)

        runs_scored = 0
        if event == "out":
            self.outs += 1
        elif event == "bb":
            runs_scored = self._advance_runners(walk=True)
        elif event == "1b":
            runs_scored = self._advance_runners(single=True)
        elif event == "2b":
            runs_scored = self._advance_runners(double=True)
        elif event == "3b":
            runs_scored = self._advance_runners(triple=True)
        elif event == "hr":
            runs_scored = self._advance_runners(homer=True)

        # NEW: this batter was faced by the current pitcher
        self.bf_since_change += 1

                # ... after you compute runs_scored, update runners/outs, etc.

        self.total_runs_allowed += runs_scored
        self.runs_allowed_this_half += runs_scored
        self.score_diff -= runs_scored

        reward -= float(runs_scored)

        self.batter_index = (self.batter_index + 1) % len(self.batters)

        # --- check if half-inning is over ---
        half_over = (self.outs >= 3) or (self.runs_allowed_this_half >= self.max_inning_runs)

        done = False
        if half_over:
            self.half_inning += 1

            if self.half_inning > self.config.innings_per_episode:
                done = True
            else:
                # start next defensive half-inning
                self._reset_half_inning()

        obs = self._format_obs(self._get_obs_raw())
        info = {
            "event": event,
            "runs_scored": runs_scored,
            "half_inning": self.half_inning,
            "total_runs_allowed": self.total_runs_allowed,
            "pitching_changes": getattr(self, "pitching_changes", 0),
        }
        return obs, reward, done, info

    # ---------------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------------
    def _format_obs(self, obs_raw: np.ndarray) -> np.ndarray:
        """Return obs as either (7,) or (1,1,7) depending on config."""
        if self.config.obs_as_image:
            return obs_raw.reshape(1, 1, self._obs_dim).astype(np.float32)
        return obs_raw.astype(np.float32)

    def _sample_event_product(self, batter_probs: np.ndarray, pitcher_probs: np.ndarray) -> Event:
        """
        Simple combiner: elementwise product then renormalize.
        (Good baseline; you can replace later with log-odds combining.)
        """
        alpha = .6
        p = alpha * batter_probs + (1-alpha) * pitcher_probs
        p = p / p.sum()

        return random.choices(["out", "bb", "1b", "2b", "3b", "hr"], weights=p, k=1)[0]


    def _advance_runners(self, walk=False, single=False, double=False, triple=False, homer=False):
        runs = 0
        on1, on2, on3 = self.runners

        # --- tuneable runner-advancement probabilities ---
        p_2nd_scores_on_1b = 0.55     # runner from 2nd scores on a single
        p_1st_to_3rd_on_1b = 0.30     # runner from 1st goes to 3rd on a single
        p_1st_scores_on_2b = 0.45     # runner from 1st scores on a double

        if walk:
            # forced-walk chain
            if on1 and on2 and on3:
                runs += 1
            if on1 and on2:
                on3 = 1
            if on1:
                on2 = 1
            on1 = 1

        elif single:
            # 3rd always scores
            if on3:
                runs += 1
                on3 = 0

            # 2nd: score with prob, else to 3rd
            if on2:
                if random.random() < p_2nd_scores_on_1b:
                    runs += 1
                    on2 = 0
                else:
                    on2 = 0
                    on3 = 1

            # 1st: to 3rd with prob, else to 2nd
            if on1:
                on1 = 0
                if random.random() < p_1st_to_3rd_on_1b:
                    if on3 == 0:
                        on3 = 1
                    else:
                        on2 = 1
                else:
                    on2 = 1

            # batter to 1st
            on1 = 1

        elif double:
            # 3rd and 2nd always score
            if on3:
                runs += 1
                on3 = 0
            if on2:
                runs += 1
                on2 = 0

            # 1st: score with prob, else to 3rd
            if on1:
                on1 = 0
                if random.random() < p_1st_scores_on_2b:
                    runs += 1
                else:
                    on3 = 1

            # batter to 2nd
            on2 = 1

        elif triple:
            # On a triple, everyone scores and batter ends on 3rd
            runs += on1 + on2 + on3
            on1, on2, on3 = 0, 0, 1

        elif homer:
            runs += on1 + on2 + on3 + 1
            on1, on2, on3 = 0, 0, 0

        self.runners = [on1, on2, on3]
        return runs


    def _get_obs_raw(self) -> np.ndarray:
        on1, on2, on3 = self.runners
        score_clip = float(np.clip(self.score_diff, -self.config.score_clip, self.config.score_clip))

        # --- NEW: inning context (normalized 0..1) ---
        # self.half_inning is 1..innings_per_episode+1 in your code; clip safely
        inning = min(max(self.half_inning, 1), self.config.innings_per_episode)
        inning_norm = (inning - 1) / max(1, (self.config.innings_per_episode - 1))  # this is to make sure gradients aren't skewed

        # --- NEW: batter strength now/next (0..1) ---
        batter_probs_now = self.batters[self.batter_index]
        batter_strength_now = self._batter_strength(batter_probs_now)

        next_idx = (self.batter_index + 1) % len(self.batters)
        batter_probs_next = self.batters[next_idx]
        batter_strength_next = self._batter_strength(batter_probs_next)

        # --- IMPORTANT: clip bf so it doesn't grow huge and wreck scaling ---
        bf_clip = float(np.clip(self.bf_since_change, 0, 30))  # 0..30 is plenty

        feats = [
            float(self.outs),
            float(on1),
            float(on2),
            float(on3),
            float(score_clip),
            float(self.current_pitcher),
            float(self.batter_index),
            bf_clip,                 # clipped batters faced since change

            inning_norm,             # NEW
            batter_strength_now,     # NEW
            batter_strength_next,    # NEW
        ]

        # used-pitchers mask (starter + relievers)
        for pitcher in range(self.n_relievers + 1):
            feats.append(1.0 if pitcher in self.used_pitchers else 0.0)

        return np.array(feats, dtype=np.float32)


    def state(self):
        """
        Required for evaluation() in core/q_learning.py.
        Returns the current observation without advancing the environment.
        """
        return self._format_obs(self._get_obs_raw())
    
    def act(self, action: int):

        _, reward, done, _ = self.step(action)
        return reward, done



if __name__ == "__main__":
    # quick test
    env = BaseballPitchingEnv(EnvConfig(n_relievers=3, obs_as_image=True), rng_seed=None)
    obs = env.reset()
    done = False
    steps = 0

    while not done and steps < 50:
        action = random.randrange(env.num_actions())
        obs, reward, done, info = env.step(action)
        steps += 1
        print(
            f"Step {steps}: action={action}, event={info['event']}, runs={info['runs_scored']}, inning ={info['half_inning']} "
            f"reward={reward:.2f}, outs={env.outs}, runners={env.runners}, pitching changes = {env.pitching_changes}"
        )

    print("Inning over. Total runs allowed:", env.total_runs_allowed)
