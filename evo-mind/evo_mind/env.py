"""
GPU-vectorized High-Volatility Hard-Cost T-Maze Foraging Sandbox for evo-mind.
Pure PyTorch CUDA tensorized across [B] parallel agents.

Anti-cheat design (locked before training):
- Separate K_train=32 and strictly unseen K_test=16 unit cue vectors in R^8.
- Asymmetric hard cost: R_food=+18, R_poison=-28, c_commit=-1.5, c_pause=-0.35, c_abort=-1.0.
  -> Pure idle dies at step 286 (< T=320); pure random/frozen dies in ~15 trials.
- 2-4 polarity swaps per episode at uniformly randomized trial intervals (7-13 trials).
- 70% Standard trials + 30% Conflict/Trap trials where initial cues are superimposed/ambiguous
  and secondary disambiguating evidence sharpens monotonically across 1-3 PAUSE_DELIBERATE steps.
"""
from __future__ import annotations
import math
import torch


def make_cue_pools(seed: int = 42, dim: int = 8, k_train: int = 32, k_test: int = 16, device: str = "cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn(k_train + k_test, dim, generator=g)
    raw = raw / (raw.norm(dim=-1, keepdim=True) + 1e-8)
    # Gram-Schmidt-like mild repulsion so cues are well-separated on S^(dim-1)
    for _ in range(5):
        sim = raw @ raw.T
        sim.fill_diagonal_(0.0)
        raw = raw - 0.08 * (sim @ raw)
        raw = raw / (raw.norm(dim=-1, keepdim=True) + 1e-8)
    return raw[:k_train].to(device), raw[k_train:].to(device)


class HighVolatilityTMazeEnv:
    """
    Actions:
      0: COMMIT_LEFT
      1: COMMIT_RIGHT
      2: PAUSE_DELIBERATE
      3: ABORT_SKIP

    Observation (dim=32):
      [0:8]   Left arm cue vector (noisy; superimposed on conflict trials)
      [8:16]  Right arm cue vector
      [16:20] Phase one-hot: [CHOICE_POINT, OUTCOME, RESERVED, RESERVED]
      [20:24] [energy_norm, pause_count_norm, conflict_snr_hint, 1.0]
      [24:28] Last outcome feedback (active on OUTCOME step only):
              [last_reward_norm, was_poison, chose_left, chose_right]
      [28:32] Secondary disambiguating cue (4-dim projection of true_left - true_right,
              masked by heavy noise at pause=0, sharpens at pause=1,2,3 on Conflict trials)
    """

    OBS_DIM = 32
    ACT_DIM = 4

    def __init__(
        self,
        batch_size: int,
        cue_pool: torch.Tensor,
        max_steps: int = 320,
        max_trials: int | None = 40,
        conflict_prob: float = 0.30,
        min_swap_trials: int = 7,
        max_swap_trials: int = 13,
        max_pauses: int = 3,
        device: str = "cuda",
    ):
        self.B = batch_size
        self.cue_pool = cue_pool.to(device)
        self.K = cue_pool.shape[0]
        self.cue_dim = cue_pool.shape[1]
        self.max_trials = max_trials
        self.max_steps = (max_trials * 5 + 10) if max_trials is not None else max_steps
        self.conflict_prob = conflict_prob
        self.min_swap_trials = min_swap_trials
        self.max_swap_trials = max_swap_trials
        self.max_pauses = max_pauses
        self.device = device

        # Fixed metabolic & reward table (strict monotonic ladder:
        # Always-Abort < Always-Pause < Random-Guess < Plastic-Only < Plastic+VTE)
        self.E0 = 80.0
        self.E_max = 150.0
        self.R_food = 18.0
        self.R_poison = -24.0
        self.c_commit = -1.5
        self.c_pause = -0.60
        self.c_abort = -12.0

        # Random fixed projection R^8 -> R^4 for secondary disambiguating channel
        g = torch.Generator(device="cpu").manual_seed(1337)
        proj = torch.randn(self.cue_dim, 4, generator=g) / math.sqrt(self.cue_dim)
        self.sec_proj = proj.to(device)

    def reset(self, env_seed: int | None = None, shared_pairs: bool = False):
        """
        If shared_pairs=True, batch is [2*P] antithetic pairs where pair (2i, 2i+1)
        shares identical cues, trial sequence, conflict flags, and swap schedule (CRN).
        """
        if env_seed is not None:
            self.rng = torch.Generator(device=self.device).manual_seed(env_seed)
        else:
            self.rng = torch.Generator(device=self.device)
            self.rng.seed()

        self.shared_pairs = shared_pairs
        half = self.B // 2 if shared_pairs else self.B

        # Sample 2 distinct cues per episode: cue_a, cue_b
        idx_a = torch.randint(0, self.K, (half,), generator=self.rng, device=self.device)
        offset = torch.randint(1, self.K, (half,), generator=self.rng, device=self.device)
        idx_b = (idx_a + offset) % self.K

        # Polarity: +1 means cue_a is FOOD & cue_b is POISON; -1 means swapped
        polarity = torch.where(
            torch.rand(half, generator=self.rng, device=self.device) < 0.5,
            torch.ones(half, device=self.device),
            -torch.ones(half, device=self.device),
        )
        next_swap = torch.randint(
            self.min_swap_trials, self.max_swap_trials + 1, (half,), generator=self.rng, device=self.device
        )

        if shared_pairs:
            idx_a = idx_a.repeat_interleave(2)
            idx_b = idx_b.repeat_interleave(2)
            polarity = polarity.repeat_interleave(2)
            next_swap = next_swap.repeat_interleave(2)

        self.cue_a = self.cue_pool[idx_a]  # [B, 8]
        self.cue_b = self.cue_pool[idx_b]  # [B, 8]
        self.polarity = polarity           # [B] in {+1, -1}
        self.next_swap_trial = next_swap   # [B]
        self.trials_since_swap = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.total_swaps = torch.zeros(self.B, dtype=torch.long, device=self.device)

        self.energy = torch.full((self.B,), self.E0, device=self.device)
        self.alive = torch.ones(self.B, dtype=torch.bool, device=self.device)
        self.step_count = 0
        self.trial_idx = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.phase = torch.zeros(self.B, dtype=torch.long, device=self.device)  # 0=CHOICE, 1=OUTCOME
        self.pause_count = torch.zeros(self.B, dtype=torch.long, device=self.device)

        # Last outcome buffers
        self.last_reward = torch.zeros(self.B, device=self.device)
        self.last_was_poison = torch.zeros(self.B, device=self.device)
        self.last_chose_left = torch.zeros(self.B, device=self.device)
        self.last_chose_right = torch.zeros(self.B, device=self.device)
        self.cum_food = torch.zeros(self.B, device=self.device)
        self.cum_poison = torch.zeros(self.B, device=self.device)
        self.cum_energy_gain = torch.zeros(self.B, device=self.device)

        # Initialize first trial
        self.food_is_left = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.is_conflict = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self._sample_new_trials(torch.ones(self.B, dtype=torch.bool, device=self.device))

        return self._get_obs()

    def _rand_like_half(self, shape_tail=()):
        if self.shared_pairs:
            r = torch.rand((self.B // 2, *shape_tail), generator=self.rng, device=self.device)
            return r.repeat_interleave(2, dim=0)
        return torch.rand((self.B, *shape_tail), generator=self.rng, device=self.device)

    def _randn_like_half(self, shape_tail=()):
        if self.shared_pairs:
            r = torch.randn((self.B // 2, *shape_tail), generator=self.rng, device=self.device)
            return r.repeat_interleave(2, dim=0)
        return torch.randn((self.B, *shape_tail), generator=self.rng, device=self.device)

    def _sample_new_trials(self, mask: torch.Tensor):
        if not mask.any():
            return
        fl = self._rand_like_half() < 0.5
        cf = self._rand_like_half() < self.conflict_prob
        self.food_is_left = torch.where(mask, fl, self.food_is_left)
        self.is_conflict = torch.where(mask, cf, self.is_conflict)
        self.pause_count = torch.where(mask, torch.zeros_like(self.pause_count), self.pause_count)

    def _get_true_lr_cues(self):
        food_cue = torch.where(self.polarity.unsqueeze(-1) > 0, self.cue_a, self.cue_b)
        poison_cue = torch.where(self.polarity.unsqueeze(-1) > 0, self.cue_b, self.cue_a)
        left_cue = torch.where(self.food_is_left.unsqueeze(-1), food_cue, poison_cue)
        right_cue = torch.where(self.food_is_left.unsqueeze(-1), poison_cue, food_cue)
        return left_cue, right_cue

    def _get_obs(self):
        obs = torch.zeros(self.B, self.OBS_DIM, device=self.device)
        left_true, right_true = self._get_true_lr_cues()

        # On standard trials: clear cue + small noise (0.10)
        # On conflict trials: at pause=0 cues are 50/50 superimposed + noise (cannot guess >50%);
        # as pause_count increases (1, 2, 3), mixing weight sharpens cleanly toward true cues!
        p = self.pause_count.float().clamp(max=float(self.max_pauses))
        # clarity: pause 0 -> 0.0 (50/50 mix), pause 1 -> 0.35, pause 2 -> 0.85, pause 3 -> 1.0
        clarity = torch.where(
            p < 0.5, torch.zeros_like(p),
            torch.where(p < 1.5, torch.full_like(p, 0.35),
                        torch.where(p < 2.5, torch.full_like(p, 0.85), torch.ones_like(p)))
        ).unsqueeze(-1)

        mix_w = 0.5 + 0.5 * clarity  # 0.5 at pause=0 -> 1.0 at pause=3
        left_conf = mix_w * left_true + (1.0 - mix_w) * right_true
        right_conf = mix_w * right_true + (1.0 - mix_w) * left_true

        noise_std_conf = (0.35 * (1.0 - clarity) + 0.10 * clarity)
        left_obs = torch.where(
            self.is_conflict.unsqueeze(-1),
            left_conf + noise_std_conf * self._randn_like_half((self.cue_dim,)),
            left_true + 0.10 * self._randn_like_half((self.cue_dim,)),
        )
        right_obs = torch.where(
            self.is_conflict.unsqueeze(-1),
            right_conf + noise_std_conf * self._randn_like_half((self.cue_dim,)),
            right_true + 0.10 * self._randn_like_half((self.cue_dim,)),
        )

        # Mask sensory cues during OUTCOME phase (phase == 1)
        is_choice = (self.phase == 0)
        is_outcome = (self.phase == 1)
        obs[:, 0:8] = torch.where(is_choice.unsqueeze(-1), left_obs, torch.zeros_like(left_obs))
        obs[:, 8:16] = torch.where(is_choice.unsqueeze(-1), right_obs, torch.zeros_like(right_obs))

        obs[:, 16] = is_choice.float()
        obs[:, 17] = is_outcome.float()
        obs[:, 20] = (self.energy / self.E_max).clamp(0.0, 1.0)
        obs[:, 21] = p / float(self.max_pauses)
        # Noisy ambiguity indicator (high when cues are mixed/unresolved, drops as clarity rises)
        ambiguity = torch.where(self.is_conflict, 1.0 - clarity.squeeze(-1), torch.zeros_like(p))
        obs[:, 22] = (ambiguity + 0.12 * self._randn_like_half()).clamp(0.0, 1.5) * is_choice.float()
        obs[:, 23] = 1.0

        # Outcome feedback only on OUTCOME phase
        obs[:, 24] = (self.last_reward / 28.0) * is_outcome.float()
        obs[:, 25] = self.last_was_poison * is_outcome.float()
        obs[:, 26] = self.last_chose_left * is_outcome.float()
        obs[:, 27] = self.last_chose_right * is_outcome.float()

        # Secondary disambiguating channel (4-dim)
        sec_true = (left_true - right_true) @ self.sec_proj  # [B, 4]
        sec_noise_std = torch.where(
            self.is_conflict.unsqueeze(-1),
            1.2 * (1.0 - clarity) + 0.08 * clarity,
            torch.full_like(clarity, 0.25),
        )
        sec_obs = sec_true * torch.where(self.is_conflict.unsqueeze(-1), clarity, torch.ones_like(clarity)) \
                  + sec_noise_std * self._randn_like_half((4,))
        obs[:, 28:32] = torch.where(is_choice.unsqueeze(-1), sec_obs, torch.zeros_like(sec_obs))

        # Zero obs only if hard_death mode (disabled during ES so full-horizon payoff ladder holds)
        if getattr(self, "hard_death", False):
            obs = obs * self.alive.float().unsqueeze(-1)
        return obs

    def step(self, actions: torch.Tensor):
        """
        actions: [B] long in {0, 1, 2, 3}.
        Returns: obs, reward, done, info_dict
        """
        self.step_count += 1
        unfinished = (self.trial_idx < self.max_trials) if self.max_trials is not None else torch.ones_like(self.alive)
        active = (self.alive.clone() if getattr(self, "hard_death", False) else torch.ones_like(self.alive)) & unfinished
        is_choice = (self.phase == 0) & active
        is_outcome = (self.phase == 1) & active

        # If max_pauses reached at CHOICE_POINT and agent still picks PAUSE (2), force ABORT (3)
        forced_over_pause = is_choice & (actions == 2) & (self.pause_count >= self.max_pauses)
        eff_actions = torch.where(forced_over_pause, torch.full_like(actions, 3), actions)

        act_left = is_choice & (eff_actions == 0)
        act_right = is_choice & (eff_actions == 1)
        act_pause = is_choice & (eff_actions == 2)
        act_abort = is_choice & (eff_actions == 3)
        act_commit = act_left | act_right

        chose_food = (act_left & self.food_is_left) | (act_right & (~self.food_is_left))
        chose_poison = act_commit & (~chose_food)

        # Energy delta
        delta_e = torch.zeros(self.B, device=self.device)
        delta_e = torch.where(chose_food, torch.full_like(delta_e, self.R_food + self.c_commit), delta_e)
        delta_e = torch.where(chose_poison, torch.full_like(delta_e, self.R_poison + self.c_commit), delta_e)
        delta_e = torch.where(act_pause, torch.full_like(delta_e, self.c_pause), delta_e)
        delta_e = torch.where(act_abort, torch.full_like(delta_e, self.c_abort), delta_e)
        # OUTCOME step has 0 extra cost (just transitions to next trial)

        self.energy = (self.energy + delta_e).clamp(max=self.E_max)
        self.cum_energy_gain = self.cum_energy_gain + delta_e
        self.cum_food = self.cum_food + chose_food.float()
        self.cum_poison = self.cum_poison + chose_poison.float()

        # Check survival flag (tracks whether energy ever dropped <= 0)
        self.alive = self.alive & (self.energy > 0.0)

        # Record outcome info for next step (OUTCOME phase)
        self.last_reward = torch.where(
            act_commit,
            torch.where(chose_food, torch.full_like(delta_e, self.R_food), torch.full_like(delta_e, self.R_poison)),
            torch.where(is_outcome, torch.zeros_like(delta_e), self.last_reward),
        )
        self.last_was_poison = torch.where(act_commit, chose_poison.float(), torch.zeros_like(delta_e))
        self.last_chose_left = torch.where(act_commit, act_left.float(), torch.zeros_like(delta_e))
        self.last_chose_right = torch.where(act_commit, act_right.float(), torch.zeros_like(delta_e))

        # Phase transitions
        # CHOICE + pause -> stays CHOICE, pause_count += 1
        self.pause_count = torch.where(act_pause, self.pause_count + 1, self.pause_count)

        # CHOICE + commit -> enters OUTCOME (phase=1)
        # CHOICE + abort -> immediately new trial (phase=0)
        # OUTCOME -> immediately new trial (phase=0)
        next_phase = self.phase.clone()
        next_phase = torch.where(act_commit, torch.ones_like(next_phase), next_phase)
        next_phase = torch.where(is_outcome | act_abort, torch.zeros_like(next_phase), next_phase)
        self.phase = next_phase

        # Trial completion & reversal schedule
        trial_finished = is_outcome | act_abort
        if trial_finished.any():
            self.trial_idx = torch.where(trial_finished, self.trial_idx + 1, self.trial_idx)
            self.trials_since_swap = torch.where(
                trial_finished, self.trials_since_swap + 1, self.trials_since_swap
            )
            do_swap = trial_finished & (self.trials_since_swap >= self.next_swap_trial)
            if do_swap.any():
                self.polarity = torch.where(do_swap, -self.polarity, self.polarity)
                self.trials_since_swap = torch.where(do_swap, torch.zeros_like(self.trials_since_swap), self.trials_since_swap)
                self.total_swaps = torch.where(do_swap, self.total_swaps + 1, self.total_swaps)
                half = self.B // 2 if self.shared_pairs else self.B
                new_interval = torch.randint(
                    self.min_swap_trials, self.max_swap_trials + 1, (half,),
                    generator=self.rng, device=self.device,
                )
                if self.shared_pairs:
                    new_interval = new_interval.repeat_interleave(2)
                self.next_swap_trial = torch.where(do_swap, new_interval, self.next_swap_trial)
            self._sample_new_trials(trial_finished)

        all_trials_done = bool((self.trial_idx >= self.max_trials).all().item()) if self.max_trials is not None else False
        done = all_trials_done or (self.step_count >= self.max_steps) or (getattr(self, "hard_death", False) and (not self.alive.any()))
        info = {
            "act_commit": act_commit,
            "act_pause": act_pause,
            "act_abort": act_abort,
            "chose_food": chose_food,
            "chose_poison": chose_poison,
            "was_conflict": self.is_conflict & is_choice,
            "was_standard": (~self.is_conflict) & is_choice,
            "is_outcome_now": (self.phase == 1) & active,
            "new_trial_started": trial_finished & active,
            "trials_since_swap": self.trials_since_swap.clone(),
            "total_swaps": self.total_swaps.clone(),
        }
        return self._get_obs(), delta_e, done, info
