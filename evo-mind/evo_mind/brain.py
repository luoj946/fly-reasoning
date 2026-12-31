"""
evo-mind v0.2: 64-Neuron 4-in-1 Dale-Law Plastic Micro-Brain (GPU-Vectorized PyTorch).

Combines all 4 upgrades without any external Python soft-routing:
1. Hard Dale's Law (52 E / 12 I = 81.25% / 18.75% exact column sign preservation).
2. Bilateral Mushroom-Body ON/OFF 3-Factor Plasticity:
   Lossless non-negative ON/OFF cue encoding phi(c) = [ReLU(c), ReLU(-c)] in R^16_+,
   3-factor RPE-modulated appetitive/aversive opponency (P_mb [B, 2, 16] >= 0),
   with ipsilateral approach + contralateral avoidance (100% Dale-law E->E!).
3. Thalamic Global Workspace + TRN k-WTA Lateral Competition + ORGaNICs Divisive Normalization.
4. Internal Forward Model (FM) + Efference Copy + Basal Ganglia (GPi) Brake enabling
   selective VTE hesitation on Conflict trials.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


class EvoMicroBrain:
    """
    Canonical N=64 partition (52 E, 12 I):
      E populations (0..51):
        0..15   (16) M_percL : Left-hemisphere ON/OFF sensory cue [ReLU(cL), ReLU(-cL)]
        16..31  (16) M_percR : Right-hemisphere ON/OFF sensory cue [ReLU(cR), ReLU(-cR)]
        32..35  (4)  M_ctx   : Context / Ambiguity / Working Memory
        36..39  (4)  M_risk  : Risk / Conflict / Surprise detector (STN-like)
        40..43  (4)  M_act   : Premotor / Action candidates [L, R, Pause, Abort]
        44..47  (4)  T_hub   : Thalamic Relay Hub
        48..51  (4)  FM      : Internal Forward Model (efference-copy + uncertainty evaluator)
      I populations (52..63):
        52..55  (4)  I_loc   : Local module interneurons
        56..59  (4)  I_trn   : Thalamic Reticular Nucleus (fast k-WTA lateral competition)
        60..63  (4)  I_gpi   : Tonic Output Brake (suppresses impulsive commit -> VTE pause)
    """

    N = 64
    N_E = 52
    N_I = 12
    OBS_DIM = 32
    ACT_DIM = 4

    SL_PL = slice(0, 16)
    SL_PR = slice(16, 32)
    SL_CTX = slice(32, 36)
    SL_RISK = slice(36, 40)
    SL_ACT = slice(40, 44)
    SL_THUB = slice(44, 48)
    SL_FM = slice(48, 52)
    SL_ILOC = slice(52, 56)
    SL_ITRN = slice(56, 60)
    SL_IGPI = slice(60, 64)

    # Declarative symbolic port table aligned with FlyWire PrimitiveISA conventions
    PORT_MAP = {
        "SENS_L_ONOFF": SL_PL,
        "SENS_R_ONOFF": SL_PR,
        "CTX_STATE": SL_CTX,
        "RISK_STN": SL_RISK,
        "ACT_PREMOTOR": SL_ACT,
        "THAL_HUB": SL_THUB,
        "FWD_MODEL": SL_FM,
        "INH_LOCAL": SL_ILOC,
        "INH_TRN": SL_ITRN,
        "GATE_GPI": SL_IGPI,
    }

    def __init__(
        self,
        device: str = "cuda",
        plastic_enabled: bool = True,
        vte_enabled: bool = True,
    ):
        self.device = device
        self.plastic_enabled = plastic_enabled
        self.vte_enabled = vte_enabled

        dale_s = torch.ones(self.N, device=device)
        dale_s[self.N_E:] = -1.0
        self.dale_s = dale_s

        tau = torch.full((self.N,), 0.08, device=device)
        tau[self.SL_CTX] = 0.14
        tau[self.SL_ITRN] = 0.04   # fast TRN lateral inhibition (tau_I = 0.5 * tau_E)
        tau[self.SL_IGPI] = 0.05
        self.alpha_m = (1.0 - torch.exp(-0.05 / tau)).view(1, self.N)

        # Structural connectivity mask M_conn [N, N] (W[i, j]: j -> i)
        M = torch.zeros(self.N, self.N, device=device)
        # Bilateral sensory -> M_act (0=L, 1=R), M_risk, FM
        M[self.SL_ACT, self.SL_PL] = 1.0
        M[self.SL_ACT, self.SL_PR] = 1.0
        M[self.SL_RISK, self.SL_PL] = 1.0
        M[self.SL_RISK, self.SL_PR] = 1.0
        M[self.SL_FM, self.SL_PL] = 1.0
        M[self.SL_FM, self.SL_PR] = 1.0

        # Context -> Risk, FM, Thalamus, Act
        M[self.SL_CTX, self.SL_CTX] = 1.0
        M[self.SL_RISK, self.SL_CTX] = 1.0
        M[self.SL_FM, self.SL_CTX] = 1.0
        M[self.SL_THUB, self.SL_CTX] = 1.0

        # Thalamic Global Workspace + TRN k-WTA
        M[self.SL_THUB, self.SL_RISK] = 1.0
        M[self.SL_THUB, self.SL_ACT] = 1.0
        M[self.SL_THUB, self.SL_FM] = 1.0
        M[self.SL_ACT, self.SL_THUB] = 1.0
        M[self.SL_FM, self.SL_THUB] = 1.0
        M[self.SL_ITRN, self.SL_THUB] = 1.0
        M[self.SL_THUB, self.SL_ITRN] = 1.0

        # Local inhibition
        M[self.SL_ILOC, self.SL_ACT] = 1.0
        M[self.SL_ILOC, self.SL_RISK] = 1.0
        M[self.SL_ACT, self.SL_ILOC] = 1.0

        # VTE loop: Efference copy (M_act -> FM) + Risk -> FM -> GPi brake -> M_act
        M[self.SL_FM, self.SL_ACT] = 1.0
        M[self.SL_FM, self.SL_RISK] = 1.0
        M[self.SL_FM, self.SL_FM] = 1.0
        M[self.SL_RISK, self.SL_FM] = 1.0
        M[self.SL_ACT, self.SL_FM] = 1.0
        M[self.SL_IGPI, self.SL_FM] = 1.0    # FM predicted uncertainty/hazard drives GPi brake!
        M[self.SL_IGPI, self.SL_RISK] = 1.0
        M[self.SL_ACT, self.SL_IGPI] = 1.0   # GPi inhibits impulsive commit!

        M.fill_diagonal_(0.0)
        self.M_conn = M

        # FM output mask for Ablation B (severing Forward-Model / VTE loop)
        FM_out = torch.zeros(self.N, self.N, device=device)
        FM_out[self.SL_RISK, self.SL_FM] = 1.0
        FM_out[self.SL_ACT, self.SL_FM] = 1.0
        FM_out[self.SL_IGPI, self.SL_FM] = 1.0
        FM_out[self.SL_THUB, self.SL_FM] = 1.0
        self.FM_out_mask = FM_out

        self.conn_idx = self.M_conn.nonzero(as_tuple=False)
        self.n_rec = self.conn_idx.shape[0]
        self.n_in = 16 * 4    # obs[16:32] -> M_ctx (4)
        self.n_out = 8 * self.ACT_DIM  # readout from M_act(4) + I_gpi(4) -> 4 actions
        self.n_bias = self.N
        self.n_plast_hp = 6   # [eta, alpha, g_ext, lam_oja, lam_dec, v_lr]
        self.n_vte_hp = 4     # [gpi_gain, vte_fb, pause_bias, u0_tonic]
        self.total_params = self.n_rec + self.n_in + self.n_out + self.n_bias + self.n_plast_hp + self.n_vte_hp

    def init_genome(self, seed: int = 0) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        theta = torch.zeros(self.total_params)
        off = 0
        # Keep baseline recurrent weights small so plastic bilateral valence isn't drowned by noise
        rec = torch.randn(self.n_rec, generator=g) * 0.25 - 2.6
        is_inh_col = self.conn_idx[:, 1].cpu() >= self.N_E
        rec[is_inh_col] += 0.8
        # Mild anatomical prior for FM -> I_gpi and M_ctx -> FM so VTE loop starts alive
        rows = self.conn_idx[:, 0].cpu()
        cols = self.conn_idx[:, 1].cpu()
        is_ctx_fm = (rows >= 48) & (rows < 52) & (cols >= 32) & (cols < 36)
        is_fm_gpi = (rows >= 60) & (rows < 64) & (cols >= 48) & (cols < 52)
        is_fm_act_lr = ((rows == 40) & (cols == 48)) | ((rows == 41) & (cols == 49))
        rec[is_ctx_fm] += 2.2
        rec[is_fm_gpi] += 2.2
        rec[is_fm_act_lr] += 1.6
        theta[off:off + self.n_rec] = rec
        off += self.n_rec

        # Context input (obs[22]=ambiguity excites M_ctx -> FM -> GPi brake; obs[21]=pause urgency inhibits it)
        w_in = torch.randn(4, 16, generator=g) * 0.15
        w_in[:, 6] += 1.8   # obs[22] (idx 6 in obs[16:32]) = conflict ambiguity -> drives FM/GPi brake
        w_in[:, 5] -= 1.4   # obs[21] (idx 5 in obs[16:32]) = pause urgency ramp -> releases brake after 2 pauses
        theta[off:off + self.n_in] = w_in.reshape(-1)
        off += self.n_in

        # Bilateral premotor + GPi brake readout prior (fully evolved by ES)
        w_out = torch.randn(self.ACT_DIM, 8, generator=g) * 0.06
        w_out[0, 0] += 2.2      # M_act[0] (L) -> COMMIT_LEFT
        w_out[1, 1] += 2.2      # M_act[1] (R) -> COMMIT_RIGHT
        w_out[2, 2] += 0.2      # M_act[2] -> PAUSE
        w_out[2, 4:8] += 0.90   # I_gpi brake -> PAUSE_DELIBERATE (driven by FM!)
        w_out[0, 4:8] -= 0.40   # I_gpi brake suppresses impulsive COMMIT_LEFT
        w_out[1, 4:8] -= 0.40   # I_gpi brake suppresses impulsive COMMIT_RIGHT
        w_out[3, :] -= 1.5      # Avoid trivial always-abort collapse at gen 0
        theta[off:off + self.n_out] = w_out.reshape(-1)
        off += self.n_out

        bias_init = torch.randn(self.n_bias, generator=g) * 0.04
        # Resting hyperpolarization threshold on FM & GPi so brake fires only under suprathreshold conflict drive
        bias_init[self.SL_FM] -= 0.50
        bias_init[self.SL_IGPI] -= 0.35
        theta[off:off + self.n_bias] = bias_init
        off += self.n_bias

        # Plasticity hyperparams: fast 1-2 trial reversal defaults
        theta[off:off + self.n_plast_hp] = torch.tensor([1.5, 1.0, 1.5, -3.0, -3.5, -0.5])
        off += self.n_plast_hp

        # VTE hyperparams: [gpi_gain, vte_fb, pause_bias, u0_tonic]
        theta[off:off + self.n_vte_hp] = torch.tensor([0.6, 0.8, -0.20, -1.5])
        return theta.to(self.device)

    def unpack_batch(self, thetas: torch.Tensor):
        B = thetas.shape[0]
        off = 0
        rec_raw = thetas[:, off:off + self.n_rec]
        off += self.n_rec
        W_in_ctx = thetas[:, off:off + self.n_in].view(B, 4, 16)
        off += self.n_in
        W_out = thetas[:, off:off + self.n_out].view(B, self.ACT_DIM, 8)
        off += self.n_out
        bias = thetas[:, off:off + self.n_bias]
        off += self.n_bias
        php = thetas[:, off:off + self.n_plast_hp]
        off += self.n_plast_hp
        vhp = thetas[:, off:off + self.n_vte_hp]

        W_mag_base = torch.zeros(B, self.N, self.N, device=self.device)
        rows = self.conn_idx[:, 0]
        cols = self.conn_idx[:, 1]
        W_mag_base[:, rows, cols] = F.softplus(rec_raw) * 0.45

        if self.plastic_enabled:
            eta = (0.25 + 1.50 * torch.sigmoid(php[:, 0])).view(B, 1, 1)
            alpha = (0.35 + 0.85 * torch.sigmoid(php[:, 1])).view(B, 1, 1)
        else:
            eta = torch.zeros(B, 1, 1, device=self.device)
            alpha = torch.zeros(B, 1, 1, device=self.device)
        g_ext = (1.0 + 3.5 * torch.sigmoid(php[:, 2])).view(B)
        lam_oja = (0.002 + 0.05 * torch.sigmoid(php[:, 3])).view(B, 1, 1)
        lam_dec = (0.002 + 0.04 * torch.sigmoid(php[:, 4])).view(B, 1, 1)
        v_lr = (0.05 + 0.35 * torch.sigmoid(php[:, 5])).view(B)

        gpi_gain = (0.2 + 2.2 * torch.sigmoid(vhp[:, 0])).view(B, 1)
        vte_fb = (0.2 + 2.0 * torch.sigmoid(vhp[:, 1])).view(B, 1, 1) if self.vte_enabled else torch.zeros(B, 1, 1, device=self.device)
        pause_bias = (torch.tanh(vhp[:, 2]) * 1.5).view(B)
        u0_tonic = (0.02 + 0.15 * torch.sigmoid(vhp[:, 3])).view(B, 1)

        return {
            "W_mag_base": W_mag_base,
            "W_in_ctx": W_in_ctx,
            "W_out": W_out,
            "bias": bias,
            "eta": eta,
            "alpha": alpha,
            "g_ext": g_ext,
            "lam_oja": lam_oja,
            "lam_dec": lam_dec,
            "v_lr": v_lr,
            "gpi_gain": gpi_gain,
            "vte_fb": vte_fb,
            "pause_bias": pause_bias,
            "u0_tonic": u0_tonic,
        }

    def init_state(self, batch_size: int):
        return {
            "x": torch.zeros(batch_size, self.N, device=self.device),
            "r": torch.zeros(batch_size, self.N, device=self.device),
            "a_org": torch.full((batch_size, 1), 0.1, device=self.device),
            # Cellular spike-frequency adaptation (SFA) on FM_L/FM_R (48, 49) for VTE sweeps
            "a_fm": torch.zeros(batch_size, 2, device=self.device),
            # Bilateral Mushroom-Body ON/OFF plastic valence: [B, 2, 16] >= 0
            "P_mb": torch.full((batch_size, 2, 16), 0.02, device=self.device),
            "v_hat": torch.zeros(batch_size, device=self.device),
            "last_left_cue": torch.zeros(batch_size, 16, device=self.device),
            "last_right_cue": torch.zeros(batch_size, 16, device=self.device),
        }

    def export_plastic_edges(self, state: dict, params: dict, batch_idx: int = 0, thresh: float = 0.01) -> list[dict]:
        """Export active Dale-safe E->E plastic synapses as a sparse edge table (v0.5 FlyWire overlay schema)."""
        P_eff = (params["alpha"][batch_idx] * state["P_mb"][batch_idx]).detach().cpu()  # [2, 16]
        edges = []
        mapping = [
            (0, "SENS_L_ONOFF", "ACT_L"),
            (1, "SENS_L_ONOFF", "ACT_R"),
            (0, "SENS_R_ONOFF", "ACT_R"),
            (1, "SENS_R_ONOFF", "ACT_L"),
        ]
        for ch, pre_grp, post_sym in mapping:
            for idx in range(16):
                w = float(P_eff[ch, idx].item())
                if w >= thresh:
                    edges.append({"pre": f"{pre_grp}[{idx}]", "post": post_sym, "weight": round(w, 4), "sign": 1})
        return edges

    @staticmethod
    def encode_on_off(cue_8: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.relu(cue_8), F.relu(-cue_8)], dim=-1)  # [B, 16] >= 0

    @torch.no_grad()
    def step(
        self,
        params: dict,
        state: dict,
        obs: torch.Tensor,
        mod_reward: torch.Tensor | None = None,
        is_outcome_mask: torch.Tensor | None = None,
        force_no_pause: bool = False,
        sever_vte: bool = False,
        freeze_plasticity: bool = False,
        reset_hidden_mask: torch.Tensor | None = None,
        use_endogenous_conflict: bool = False,
    ):
        B = obs.shape[0]
        if reset_hidden_mask is not None and reset_hidden_mask.any():
            m = (~reset_hidden_mask).float().unsqueeze(-1)
            state["x"] = state["x"] * m
            state["r"] = state["r"] * m
            state["a_fm"] = state["a_fm"] * m

        # 1. Three-factor neuromodulated Mushroom-Body plasticity update on OUTCOME step!
        if self.plastic_enabled and (not freeze_plasticity) and is_outcome_mask is not None and is_outcome_mask.any() and mod_reward is not None:
            chose_l = obs[:, 26:27]
            chose_r = obs[:, 27:28]
            chosen_cue = chose_l * state["last_left_cue"] + chose_r * state["last_right_cue"]     # [B, 16] >= 0
            unchosen_cue = chose_r * state["last_left_cue"] + chose_l * state["last_right_cue"]   # [B, 16] >= 0
            # Bilateral lateral-inhibition differential cue: cancels 50/50 mixed-cue noise & updates both arms
            e_diff = chosen_cue - unchosen_cue
            e_norm = e_diff / e_diff.norm(dim=-1, keepdim=True).clamp(min=0.5)
            r_norm = mod_reward / 24.0
            rpe = r_norm - state["v_hat"]
            mod = torch.tanh(params["g_ext"] * rpe).clamp(-2.0, 2.0)  # [B]
            state["v_hat"] = torch.where(
                is_outcome_mask, (1.0 - params["v_lr"]) * state["v_hat"] + params["v_lr"] * r_norm, state["v_hat"]
            )
            # Appetitive (0) grows on +mod & shrinks on -mod; Aversive (1) grows on -mod & shrinks on +mod
            mod_pair = torch.stack([mod, -mod], dim=-1).unsqueeze(-1)  # [B, 2, 1]
            e_pair = e_norm.unsqueeze(1).expand(-1, 2, -1)             # [B, 2, 16]
            dP = params["eta"] * (
                mod_pair * e_pair
                - params["lam_oja"] * (state["P_mb"] ** 2) * state["P_mb"]
                - params["lam_dec"] * (state["P_mb"] - 0.02)
            )
            P_new = torch.clamp(state["P_mb"] + dP, 0.0, 1.0)
            state["P_mb"] = torch.where(is_outcome_mask.view(B, 1, 1), P_new, state["P_mb"])

        # 2. Construct Dale-safe effective weight matrix W_eff [B, N, N]
        W_mag = params["W_mag_base"].clone()
        if self.plastic_enabled and (not freeze_plasticity):
            P_scaled = params["alpha"] * state["P_mb"]  # [B, 2, 16] >= 0
            # Ipsilateral approach + Contralateral avoidance (100% Dale-law E->E >= 0!)
            W_mag[:, 40, 0:16] = torch.clamp(W_mag[:, 40, 0:16] + P_scaled[:, 0, :], 0.0, 3.5)   # L appetitive -> Go L
            W_mag[:, 41, 0:16] = torch.clamp(W_mag[:, 41, 0:16] + P_scaled[:, 1, :], 0.0, 3.5)   # L aversive   -> Go R
            W_mag[:, 41, 16:32] = torch.clamp(W_mag[:, 41, 16:32] + P_scaled[:, 0, :], 0.0, 3.5) # R appetitive -> Go R
            W_mag[:, 40, 16:32] = torch.clamp(W_mag[:, 40, 16:32] + P_scaled[:, 1, :], 0.0, 3.5) # R aversive   -> Go L
            # Also feed valence into Risk & FM for internal conflict/hazard prediction
            W_mag[:, 36, 0:16] = torch.clamp(W_mag[:, 36, 0:16] + P_scaled[:, 1, :], 0.0, 3.5)
            W_mag[:, 37, 16:32] = torch.clamp(W_mag[:, 37, 16:32] + P_scaled[:, 1, :], 0.0, 3.5)
            W_mag[:, 48, 0:16] = torch.clamp(W_mag[:, 48, 0:16] + P_scaled[:, 0, :], 0.0, 3.5)
            W_mag[:, 49, 16:32] = torch.clamp(W_mag[:, 49, 16:32] + P_scaled[:, 0, :], 0.0, 3.5)

        if sever_vte or (not self.vte_enabled):
            W_mag = W_mag * (1.0 - self.FM_out_mask)
        else:
            W_mag = W_mag * (1.0 + (params["vte_fb"] - 1.0) * self.FM_out_mask)

        W_eff = W_mag * self.dale_s.view(1, 1, self.N)

        # 3. Lossless ON/OFF sensory receptor firing
        is_choice = obs[:, 16] > 0.5
        left_onoff = self.encode_on_off(obs[:, 0:8])
        right_onoff = self.encode_on_off(obs[:, 8:16])
        state["last_left_cue"] = torch.where(is_choice.unsqueeze(-1), left_onoff, state["last_left_cue"])
        state["last_right_cue"] = torch.where(is_choice.unsqueeze(-1), right_onoff, state["last_right_cue"])

        ext = torch.zeros(B, self.N, device=self.device)
        ext[:, self.SL_PL] = left_onoff
        ext[:, self.SL_PR] = right_onoff
        ctx_obs = obs[:, 16:32]
        if use_endogenous_conflict:
            # Zero out env obs[22] crutch and replace with purely endogenous perceptual conflict (L/R cosine + valence symmetry)
            ctx_obs = ctx_obs.clone()
            L_raw, R_raw = obs[:, 0:8], obs[:, 8:16]
            cos_lr = (L_raw * R_raw).sum(dim=-1) / (L_raw.norm(dim=-1) * R_raw.norm(dim=-1) + 1e-4)
            # When L & R cues overlap (cos_lr > 0.15) or noise inflates norm, endogenous conflict rises
            c_endo = ((cos_lr + 0.15) * 1.4).clamp(0.0, 1.2) * is_choice.float()
            ctx_obs[:, 6] = c_endo
        ext[:, self.SL_CTX] = torch.bmm(params["W_in_ctx"], ctx_obs.unsqueeze(-1)).squeeze(-1)
        ext[:, self.SL_THUB] += params["u0_tonic"]

        # Seed sensory & context receptors immediately so plastic valence + FM + GPi propagate cleanly
        state["r"][:, self.SL_PL] = left_onoff
        state["r"][:, self.SL_PR] = right_onoff
        state["r"][:, self.SL_CTX] = torch.tanh(F.relu(ext[:, self.SL_CTX]))

        # 4. Recurrent dynamics + ORGaNICs divisive normalization on Thalamic Hub
        # Cellular spike-frequency adaptation (SFA) on FM_L/FM_R (48, 49) drives L<->R VTE alternation under ambiguity
        fm_sfa = torch.zeros(B, self.N, device=self.device)
        if not (sever_vte or (not self.vte_enabled)):
            fm_sfa[:, 48:50] = -1.45 * state["a_fm"]
            # Fast mutual competition between FM_L (48) and FM_R (49) during deliberation
            fm_sfa[:, 48] = fm_sfa[:, 48] - 0.95 * state["r"][:, 49]
            fm_sfa[:, 49] = fm_sfa[:, 49] - 0.95 * state["r"][:, 48]

        rec_in = torch.bmm(W_eff, state["r"].unsqueeze(-1)).squeeze(-1)
        th_energy = (state["r"][:, self.SL_THUB] ** 2).sum(dim=-1, keepdim=True)
        a_org = state["a_org"] + 0.15 * (-state["a_org"] + 0.1 + 0.25 * th_energy * state["a_org"])
        a_tilde = a_org.clamp(0.0, 0.92)
        state["a_org"] = a_org
        rec_in[:, self.SL_THUB] = rec_in[:, self.SL_THUB] * (1.0 - a_tilde)
        act_lr1 = rec_in[:, 40:42]
        rec_in[:, 40:42] = act_lr1 / (0.25 + act_lr1.abs().sum(dim=-1, keepdim=True))

        state["x"] = state["x"] + self.alpha_m * (-state["x"] + ext + rec_in + fm_sfa + params["bias"])
        state["r"] = torch.tanh(F.relu(state["x"]))

        # Re-clamp sensory & context receptors during fast settling so FM -> I_gpi brake gets crisp drive
        state["r"][:, self.SL_PL] = left_onoff
        state["r"][:, self.SL_PR] = right_onoff
        state["r"][:, self.SL_CTX] = torch.tanh(F.relu(ext[:, self.SL_CTX]))

        rec_in2 = torch.bmm(W_eff, state["r"].unsqueeze(-1)).squeeze(-1)
        rec_in2[:, self.SL_THUB] = rec_in2[:, self.SL_THUB] * (1.0 - a_tilde)
        act_lr2 = rec_in2[:, 40:42]
        rec_in2[:, 40:42] = act_lr2 / (0.25 + act_lr2.abs().sum(dim=-1, keepdim=True))
        state["x"] = state["x"] + self.alpha_m * (-state["x"] + ext + rec_in2 + fm_sfa + params["bias"])
        state["r"] = torch.tanh(F.relu(state["x"]))

        # Update FM cellular adaptation trace across consecutive CHOICE/pause steps
        state["a_fm"] = torch.where(
            is_choice.unsqueeze(-1),
            0.35 * state["a_fm"] + 0.65 * state["r"][:, 48:50],
            torch.zeros_like(state["a_fm"]),
        )

        # 5. Action readout from M_act (4) + I_gpi (4) -> 4 discrete actions
        readout_in = torch.cat([state["r"][:, self.SL_ACT], state["r"][:, self.SL_IGPI] * params["gpi_gain"]], dim=-1)
        logits = torch.bmm(params["W_out"], readout_in.unsqueeze(-1)).squeeze(-1)
        logits[:, 2] = logits[:, 2] + params["pause_bias"]
        if force_no_pause:
            logits[:, 2] = -1e9

        actions = logits.argmax(dim=-1)
        diag = {
            "W_eff": W_eff,
            "fm_state": state["r"][:, self.SL_FM],
            "sat_frac": (state["r"] > 0.95).float().mean(),
            "dead_frac": (state["r"][:, self.SL_THUB].max(dim=-1).values < 1e-3).float().mean(),
        }
        return actions, logits, diag

    def verify_dale_law(self, W_eff: torch.Tensor) -> int:
        e_viol = (W_eff[:, :, :self.N_E] < -1e-7).sum().item()
        i_viol = (W_eff[:, :, self.N_E:] > 1e-7).sum().item()
        return int(e_viol + i_viol)
