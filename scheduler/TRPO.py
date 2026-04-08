import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import pickle
from os import path
from copy import deepcopy
from collections import deque
from random import randint
from .Scheduler import *


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
Coeff_Energy  = 0.60
Coeff_Latency = 0.25
Coeff_SLA     = 0.15

# Reward shaping coefficients — kept small so shaped terms never
# dominate the original objective (see rule 1 from reward shaping notes)
SHAPE_LOAD_BALANCE   = 0.15   # penalise CPU variance across hosts
SHAPE_CONSOLIDATION  = 0.20   # bonus for powering off idle hosts
SHAPE_MIGRATION      = 0.02   # cost per migration (energy + latency spike)
SHAPE_PROACTIVE_SLA  = 0.08   # penalise hosts approaching overload
SHAPE_ZERO_SLA_BONUS = 0.20   # bonus for zero violations this interval

# Host thresholds
IDLE_CPU      = 0.05   # below this → host is considered idle / power-off candidate
OVERLOAD_CPU  = 0.85   # above this → host is at-risk for SLA violations
ATRISK_CPU    = 0.75   # between ATRISK and OVERLOAD → proactive SLA penalty zone


# ─────────────────────────────────────────────────────────────────────────────
# Attention-Based Policy Network
# ─────────────────────────────────────────────────────────────────────────────
class AttentionPolicyNetwork(nn.Module):
    """
    Actor-Critic network that uses multi-head self-attention over host
    embeddings so the policy can reason about *relationships* between hosts
    (e.g. "host 2 is a good target because hosts 0 and 1 are nearly full").

    Architecture
    ────────────
    1. Per-host encoder  : linear → LayerNorm → Tanh
       Each host's feature vector is encoded independently into an embedding.

    2. Self-attention    : MultiheadAttention (4 heads)
       Every host embedding attends to every other host embedding, letting
       the network capture global load-distribution patterns.

    3. Policy head       : linear → scalar score per host → Categorical dist
       One score per host; softmax gives the placement distribution.

    4. Value head        : flatten attended embeddings → linear → scalar
       Estimates V(s) for the critic / GAE computation.

    HER extension
    ─────────────
    When HER is active the state vector is augmented with a goal feature
    (target SLA rate).  This is handled transparently by passing
    `goal_dim > 0`; the extra features are appended *after* the per-host
    block and processed through a small goal encoder that is concatenated
    with the flattened attention output before the value head.
    """

    def __init__(
        self,
        per_host_features: int,
        num_hosts:         int,
        hidden_dim:        int  = 128,
        num_heads:         int  = 4,
        goal_dim:          int  = 0,    # >0 when HER is enabled
    ):
        super().__init__()

        self.num_hosts         = num_hosts
        self.per_host_features = per_host_features
        self.hidden_dim        = hidden_dim
        self.goal_dim          = goal_dim

        # ── Per-host encoder ──────────────────────────────────────────────
        # goal_dim is added to each host's input so attention is goal-aware
        self.host_encoder = nn.Sequential(
            nn.Linear(per_host_features + goal_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

        # ── Self-attention over host embeddings ───────────────────────────
        self.attention = nn.MultiheadAttention(
            embed_dim   = hidden_dim,
            num_heads   = num_heads,
            dropout     = 0.0,
            batch_first = True,
        )
        self.attn_norm = nn.LayerNorm(hidden_dim)

        # ── Policy head: one score per host ───────────────────────────────
        self.policy_head = nn.Linear(hidden_dim, 1)

        # ── Goal encoder (only used when HER is active) ───────────────────
        #if goal_dim > 0:
        #    self.goal_encoder = nn.Sequential(
        #        nn.Linear(goal_dim, hidden_dim // 2),
        #        nn.Tanh(),
        #    )
        #    value_input_dim = hidden_dim * num_hosts + hidden_dim // 2
        #else:
        #   self.goal_encoder = None
        #    value_input_dim   = hidden_dim * num_hosts

        # Goal is now consumed by the host encoder, not the value head.
        # Value head only needs the flattened attention output.
        self.goal_encoder = None
        value_input_dim = hidden_dim * num_hosts
        # ── Value head ────────────────────────────────────────────────────
        self.value_head = nn.Sequential(
            nn.Linear(value_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self._nan_detected = False
        self._init_weights()

    def _init_weights(self):
        # Orthogonal init for all linear layers
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        # Policy head: near-zero init → near-uniform initial distribution
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)

    def _split_state(self, x: torch.Tensor):
        """
        Split flat state vector into (host_features, goal_features).
        host_features : (batch, num_hosts, per_host_features)
        goal_features : (batch, goal_dim)  or  None
        """
        batch = x.shape[0]
        host_part = x[:, : self.num_hosts * self.per_host_features]
        host_part = host_part.view(batch, self.num_hosts, self.per_host_features)

        if self.goal_dim > 0:
            goal_part = x[:, self.num_hosts * self.per_host_features :]
        else:
            goal_part = None

        return host_part, goal_part

    def forward(self, x: torch.Tensor):
        host_part, goal_part = self._split_state(x)
        batch = x.shape[0]

        # ── Broadcast goal into every host embedding ──────────────────────
        # This makes the attention mechanism goal-aware: the policy learns
        # "given I want 0% SLA, which host is best?" rather than the goal
        # only influencing the value head (critic) but not the actor.
        if goal_part is not None and self.goal_dim > 0:
            goal_broadcast = goal_part.unsqueeze(1).expand(
                -1, self.num_hosts, -1)  # (B, H, goal_dim)
            host_input = torch.cat(
                [host_part, goal_broadcast], dim=-1)  # (B, H, per_host + goal_dim)
        else:
            host_input = host_part  # (B, H, per_host_features)

        # ── Encode each host independently (now with goal context) ────────
        host_embs = self.host_encoder(host_input)  # (B, H, hidden)

        # ── Self-attention: hosts attend to each other ────────────────────
        attn_out, _ = self.attention(host_embs, host_embs, host_embs)
        attn_out = self.attn_norm(host_embs + attn_out)  # (B, H, hidden)

        # ── Policy logits: one score per host ─────────────────────────────
        policy_logits = self.policy_head(attn_out).squeeze(-1)  # (B, H)

        # ── Value: flatten only (goal already consumed by host encoder) ───
        flat = attn_out.reshape(batch, -1)  # (B, H*hidden)
        value = self.value_head(flat)  # (B, 1)

        return policy_logits, value

    # ── Convenience wrappers (same interface as original network) ─────────
    def get_action_and_value(self, x: torch.Tensor):
        policy_logits, value = self.forward(x)

        # NaN guard — if the forward pass produced NaNs (weight explosion),
        # fall back to uniform random logits for this step WITHOUT touching
        # the weights.  Reinitialising weights here would corrupt the policy
        # and cause every subsequent KL computation to explode.
        # The caller (TRPOScheduler) detects self.nan_detected and clears
        # the buffer + resyncs old_policy before the next update.
        if torch.isnan(policy_logits).any() or torch.isnan(value).any():
            print("WARNING: NaN in network output — using uniform fallback "
                  "(weights preserved; buffer will be cleared before next update)")
            self._nan_detected = True
            policy_logits = torch.zeros(x.shape[0], self.num_hosts)
            value         = torch.zeros(x.shape[0], 1)
        else:
            self._nan_detected = False

        dist     = Categorical(logits=policy_logits)
        action   = dist.sample()
        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return action, log_prob, entropy, value

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        _, value = self.forward(x)
        return value

    def evaluate_actions(self, x: torch.Tensor, actions: torch.Tensor):
        policy_logits, value = self.forward(x)
        dist     = Categorical(logits=policy_logits)
        log_prob = dist.log_prob(actions)
        entropy  = dist.entropy()
        return log_prob, entropy, value

    def get_distribution(self, x: torch.Tensor) -> Categorical:
        policy_logits, _ = self.forward(x)
        return Categorical(logits=policy_logits)


# ─────────────────────────────────────────────────────────────────────────────
# Replay Buffer
# ─────────────────────────────────────────────────────────────────────────────
class TRPOBuffer:
    def __init__(self, max_size: int = 2048):
        self.max_size  = max_size
        self.states    = deque(maxlen=max_size)
        self.actions   = deque(maxlen=max_size)
        self.rewards   = deque(maxlen=max_size)
        self.values    = deque(maxlen=max_size)
        self.log_probs = deque(maxlen=max_size)
        self.advantages: list = []
        self.returns:    list = []

    def store(self, state, action, reward, value, log_prob):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)

    def compute_advantages_and_returns(
        self,
        last_value: float = 0.0,
        gamma: float      = 0.99,
        lam: float        = 0.95,
    ):
        rewards    = torch.tensor(list(self.rewards), dtype=torch.float32)
        values     = torch.tensor(list(self.values),  dtype=torch.float32)
        values_ext = torch.cat([values, torch.tensor([last_value])])
        advantages = torch.zeros_like(rewards)
        last_adv   = 0.0

        for t in reversed(range(len(rewards))):
            delta        = rewards[t] + gamma * values_ext[t + 1] - values[t]
            advantages[t] = delta + gamma * lam * last_adv
            last_adv     = advantages[t].item()

        returns    = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.advantages = advantages.tolist()
        self.returns    = returns.tolist()

    def get_batch(self):
        states        = torch.stack(list(self.states))
        actions       = torch.tensor(list(self.actions),   dtype=torch.long)
        returns       = torch.tensor(self.returns,         dtype=torch.float32)
        advantages    = torch.tensor(self.advantages,      dtype=torch.float32)
        old_log_probs = torch.tensor(list(self.log_probs), dtype=torch.float32)
        return states, actions, returns, advantages, old_log_probs

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.advantages.clear()
        self.returns.clear()

    def __len__(self):
        return len(self.states)


# ─────────────────────────────────────────────────────────────────────────────
# Hindsight Experience Replay (HER) for SLA goals
# ─────────────────────────────────────────────────────────────────────────────
class HERBuffer:
    """
    Stores complete episodes and re-labels them with hindsight goals.

    How it works
    ────────────
    The agent tries to reach a *desired* SLA goal (e.g. 0% violations).
    Most early episodes fail.  HER takes those failed episodes and asks:
    "What if the goal had been what we *actually achieved*?"
    It then recomputes the reward for each transition using that
    achieved goal, and adds these relabelled transitions to the main
    TRPO buffer.  The agent therefore learns from *every* episode —
    successes and failures alike — instead of mostly seeing sparse
    negative signal.

    State augmentation
    ──────────────────
    The goal (target SLA rate) is appended to each state vector:
        augmented_state = [original_state | goal_sla_rate]

    This tells the network *what* it is trying to achieve, which is
    especially useful when training across multiple workload intensities.

    Episode storage
    ───────────────
    Call `start_episode()` at the beginning of each scheduling interval.
    Call `add_step(...)` for each transition within the episode.
    Call `finish_episode(achieved_sla)` at the end; HER relabelling
    happens automatically and transitions are injected into `trpo_buffer`.
    """

    def __init__(
        self,
        trpo_buffer:   TRPOBuffer,
        desired_sla:   float = 0.0,    # target: 0% violations
        her_ratio:     float = 0.5,    # fraction of relabelled vs original
        goal_dim:      int   = 1,
    ):
        self.trpo_buffer   = trpo_buffer
        self.desired_sla   = desired_sla
        self.her_ratio     = her_ratio
        self.goal_dim      = goal_dim

        # Current episode storage
        self._ep_states:    list = []
        self._ep_actions:   list = []
        self._ep_rewards:   list = []
        self._ep_values:    list = []
        self._ep_log_probs: list = []

        # Statistics for monitoring
        self.total_her_transitions = 0
        self.total_episodes        = 0

    # ── Episode lifecycle ─────────────────────────────────────────────────
    def start_episode(self):
        self._ep_states.clear()
        self._ep_actions.clear()
        self._ep_rewards.clear()
        self._ep_values.clear()
        self._ep_log_probs.clear()

    def add_step(self, state, action, reward, value, log_prob):
        """Record one transition from the current episode."""
        self._ep_states.append(state)
        self._ep_actions.append(action)
        self._ep_rewards.append(reward)
        self._ep_values.append(value)
        self._ep_log_probs.append(log_prob)

    def finish_episode(self, achieved_sla: float):
        """
        Called at end of episode with the *actual* SLA violation rate
        observed during this episode (0.0 – 1.0 scale).

        Steps
        ─────
        1. Store original transitions with the *desired* goal appended.
        2. If achieved_sla ≠ desired_sla, create HER relabelled copies
           using achieved_sla as the goal, with recomputed rewards.
        """
        if not self._ep_states:
            return

        self.total_episodes += 1

        desired_goal  = torch.tensor([self.desired_sla],  dtype=torch.float32)
        achieved_goal = torch.tensor([achieved_sla],       dtype=torch.float32)

        for i, (state, action, reward, value, log_prob) in enumerate(zip(
            self._ep_states, self._ep_actions,
            self._ep_rewards, self._ep_values, self._ep_log_probs,
        )):
            # ── Original transition with desired goal ─────────────────────
            aug_state = torch.cat([state, desired_goal])
            self.trpo_buffer.store(aug_state, action, reward, value, log_prob)

            # ── HER relabelled transition with achieved goal ───────────────
            if np.random.random() < self.her_ratio:
                her_state  = torch.cat([state, achieved_goal])
                her_reward = self._recompute_reward(reward, achieved_sla, achieved_sla)
                self.trpo_buffer.store(her_state, action, her_reward, value, log_prob)
                self.total_her_transitions += 1

        print(
            f"[HER] Episode finished | achieved_sla={achieved_sla:.3f} "
            f"| desired_sla={self.desired_sla:.3f} "
            f"| steps={len(self._ep_states)} "
            f"| total_HER_transitions={self.total_her_transitions}"
        )

    # ── Reward recomputation ──────────────────────────────────────────────
    def _recompute_reward(
        self,
        original_reward: float,
        achieved_sla:    float,
        goal_sla:        float,
    ) -> float:
        """
        Recompute reward treating `goal_sla` as the target.

        When the goal IS the achieved SLA the agent should receive a
        positive signal (it reached its goal), regardless of what the
        original reward said.  This is what makes HER work — the agent
        learns "in this state, this action sequence leads to THIS SLA
        outcome", giving it dense signal even from failed episodes.
        """
        sla_distance = abs(achieved_sla - goal_sla)

        if sla_distance < 0.01:
            # Agent achieved exactly the hindsight goal → reward success
            her_reward = 0.0
        else:
            # Penalise proportionally to how far from the hindsight goal
            her_reward = -sla_distance * 2.0

        # Blend with original reward so energy/latency signal is preserved
        blended = 0.4 * her_reward + 0.6 * original_reward
        return float(np.clip(blended, -5.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# TRPO Agent
# ─────────────────────────────────────────────────────────────────────────────
class TRPOAgent:
    def __init__(
        self,
        per_host_features: int,
        num_hosts:         int,
        hidden_dim:        int   = 128,
        lr:                float = 3e-4,
        use_her:           bool  = True,
    ):
        self.use_her   = use_her
        goal_dim       = 1 if use_her else 0

        self.policy    = AttentionPolicyNetwork(
            per_host_features = per_host_features,
            num_hosts         = num_hosts,
            hidden_dim        = hidden_dim,
            num_heads         = 4,
            goal_dim          = goal_dim,
        )
        self.old_policy = deepcopy(self.policy)
        self.optimizer  = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer     = TRPOBuffer()

        if use_her:
            self.her = HERBuffer(
                trpo_buffer = self.buffer,
                desired_sla = 0.0,
                her_ratio   = 0.5,
                goal_dim    = goal_dim,
            )
        else:
            self.her = None

        # TRPO hyperparameters
        self.max_kl         = 0.01
        self.damping        = 0.1
        self.cg_iters       = 10
        self.max_backtracks = 10
        self.entropy_coef   = 0.01
        self.value_loss_coef = 0.5

    # ── Action selection ──────────────────────────────────────────────────
    def select_action(self, state: torch.Tensor):
        with torch.no_grad():
            action, log_prob, _, value = self.policy.get_action_and_value(state)
        return action.item(), log_prob.item(), value.item()

    def store_transition(self, state, action, reward, value, log_prob):
        if self.her is not None:
            # Route through HER — it will inject into buffer at episode end
            self.her.add_step(state, action, reward, value, log_prob)
        else:
            self.buffer.store(state, action, reward, value, log_prob)

    # ── Conjugate gradient ────────────────────────────────────────────────
    def _conjugate_gradients(self, Avp_fn, b: torch.Tensor, nsteps: int, tol: float = 1e-10):
        x     = torch.zeros_like(b)
        r     = b.clone()
        p     = b.clone()
        rdotr = torch.dot(r, r)

        for _ in range(nsteps):
            Avp       = Avp_fn(p)
            alpha     = rdotr / (torch.dot(p, Avp) + 1e-8)
            x         = x + alpha * p
            r         = r - alpha * Avp
            new_rdotr = torch.dot(r, r)
            beta      = new_rdotr / (rdotr + 1e-8)
            p         = r + beta * p
            rdotr     = new_rdotr
            if rdotr.item() < tol:
                break
        return x

    # ── Line search ───────────────────────────────────────────────────────
    def _linesearch(self, get_loss_fn, get_kl_fn, old_params, fullstep):
        fval = get_loss_fn().item()

        for n_bt, stepfrac in enumerate(0.5 ** np.arange(self.max_backtracks)):
            new_params = old_params + stepfrac * fullstep
            set_flat_params_to(self.policy, new_params)

            new_loss = get_loss_fn().item()
            kl       = get_kl_fn().item()

            actual_improve = fval - new_loss

            if kl <= self.max_kl * 1.5 and actual_improve > 0:
                print(f"  Line-search accepted at step {n_bt} | "
                      f"KL={kl:.5f} | improve={actual_improve:.5f}")
                return True, new_params

        set_flat_params_to(self.policy, old_params)
        print("  Line-search failed — reverting to old params")
        return False, old_params

    # ── Main TRPO update ──────────────────────────────────────────────────
    def update(self, last_value: float = 0.0):
        if len(self.buffer) < 8:
            return None

        try:
            self.buffer.compute_advantages_and_returns(last_value=last_value)
            states, actions, returns, advantages, old_log_probs = self.buffer.get_batch()

            # Clamp all inputs to safe ranges before any computation
            returns    = torch.clamp(returns,    -10.0, 10.0)
            advantages = torch.clamp(advantages, -10.0, 10.0)
            old_log_probs = torch.clamp(old_log_probs, -20.0, 0.0)

            if (torch.isnan(states).any() or torch.isnan(advantages).any()
                    or torch.isnan(returns).any()):
                print("WARNING: NaN in batch — skipping update")
                self.buffer.clear()
                return None

            # Snapshot old policy for correct KL computation
            self.old_policy.load_state_dict(self.policy.state_dict())
            old_params = get_flat_params_from(self.policy)

            # ── Surrogate loss ────────────────────────────────────────────
            def get_loss():
                log_probs, entropy, values = self.policy.evaluate_actions(states, actions)
                # Clamp ratio to prevent explosion from large log-prob differences
                ratio     = torch.exp(
                    torch.clamp(log_probs - old_log_probs, -10.0, 10.0))
                surr_loss = -(ratio * advantages).mean()
                val_loss  = F.mse_loss(values.squeeze(), returns)
                ent_bonus = entropy.mean()
                if torch.isnan(ent_bonus):
                    ent_bonus = torch.tensor(0.0)
                return surr_loss + self.value_loss_coef * val_loss - self.entropy_coef * ent_bonus

            # ── Correct KL: full distribution divergence ──────────────────
            def get_kl():
                with torch.no_grad():
                    old_dist = self.old_policy.get_distribution(states)
                new_dist = self.policy.get_distribution(states)
                return torch.distributions.kl_divergence(old_dist, new_dist).mean()

            # ── Fisher-vector product ─────────────────────────────────────
            def Fvp(v):
                kl    = get_kl()
                grads = torch.autograd.grad(
                    kl, self.policy.parameters(),
                    create_graph=True, allow_unused=True,
                )
                flat_grad_kl = torch.cat([
                    g.view(-1) if g is not None else torch.zeros_like(p).view(-1)
                    for g, p in zip(grads, self.policy.parameters())
                ])
                kl_v   = (flat_grad_kl * v).sum()
                grads2 = torch.autograd.grad(
                    kl_v, self.policy.parameters(), allow_unused=True
                )
                flat_hess_v = torch.cat([
                    g.contiguous().view(-1) if g is not None else torch.zeros_like(p).view(-1)
                    for g, p in zip(grads2, self.policy.parameters())
                ])
                return flat_hess_v + self.damping * v

            # ── Natural gradient via CG ───────────────────────────────────
            loss      = get_loss()
            if torch.isnan(loss):
                print("WARNING: NaN loss — skipping update")
                self.buffer.clear()
                return None

            grads     = torch.autograd.grad(loss, self.policy.parameters(), allow_unused=True)
            loss_grad = torch.cat([
                g.view(-1) if g is not None else torch.zeros_like(p).view(-1)
                for g, p in zip(grads, self.policy.parameters())
            ]).detach()

            if torch.isnan(loss_grad).any():
                print("WARNING: NaN in loss gradient — skipping update")
                self.buffer.clear()
                return None

            stepdir  = self._conjugate_gradients(Fvp, -loss_grad, self.cg_iters)

            if torch.isnan(stepdir).any():
                print("WARNING: NaN in CG step direction — skipping update")
                self.buffer.clear()
                return None

            shs      = 0.5 * (stepdir * Fvp(stepdir)).sum()
            lm       = torch.sqrt(torch.clamp(shs, min=0.0) / (self.max_kl + 1e-8))
            fullstep = stepdir / (lm + 1e-8)

            _, new_params = self._linesearch(get_loss, get_kl, old_params, fullstep)
            set_flat_params_to(self.policy, new_params)

            # ── Separate value-function update (Adam, 5 steps) ───────────
            for _ in range(5):
                _, _, values = self.policy.evaluate_actions(states, actions)
                val_loss     = F.mse_loss(values.squeeze(), returns)
                self.optimizer.zero_grad()
                val_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.3)
                self.optimizer.step()

            final_loss = get_loss().item()
            self.buffer.clear()
            return final_loss

        except Exception as e:
            print(f"WARNING: TRPO update failed: {e}")
            self.buffer.clear()
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Parameter helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_flat_params_from(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params_to(model: nn.Module, flat_params: torch.Tensor):
    idx = 0
    for param in model.parameters():
        n = param.numel()
        param.data.copy_(flat_params[idx: idx + n].view(param.size()))
        idx += n


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_model(data_type: str, model: nn.Module):
    base      = f'scheduler/TRPO/dataset/{data_type}'
    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    epoch     = 0
    acc_list  = []

    import os
    model_path = f'{base}_model.pth'
    if os.path.exists(model_path):
        try:
            saved_state = torch.load(model_path, map_location='cpu')
            current_state = model.state_dict()

            # Check every key matches in both name and shape.
            # A mismatch means the checkpoint was saved with a different
            # architecture (e.g. old goal_dim or hidden_dim) and loading
            # it would silently corrupt the weights → NaN logits.
            shape_ok = (
                set(saved_state.keys()) == set(current_state.keys()) and
                all(saved_state[k].shape == current_state[k].shape
                    for k in current_state)
            )

            if shape_ok:
                # Even with correct shapes, weights may contain NaN/Inf from
                # a previous broken training run.  Scan every tensor and
                # fall back to fresh random weights if any are corrupt.
                has_corrupt = any(
                    torch.isnan(t).any() or torch.isinf(t).any()
                    for t in saved_state.values()
                )
                if has_corrupt:
                    print(
                        f"WARNING: checkpoint '{model_path}' contains NaN/Inf "
                        f"weights (likely from a previously crashed run) — "
                        f"deleting corrupt files and starting fresh."
                    )
                    # Remove all three checkpoint files so they won't be
                    # reloaded on future runs and poison training again.
                    for stale in [model_path,
                                  f'{base}_optimizer.pth',
                                  f'{base}_metadata.pkl']:
                        try:
                            if os.path.exists(stale):
                                os.remove(stale)
                                print(f"  Deleted corrupt checkpoint: {stale}")
                        except Exception as _e:
                            print(f"  Could not delete {stale}: {_e}")
                else:
                    model.load_state_dict(saved_state)
                    print(f"Loaded model from {model_path}")
                # Only load optimizer / metadata when weights are clean
                if not has_corrupt:
                    opt_path = f'{base}_optimizer.pth'
                    if os.path.exists(opt_path):
                        try:
                            optimizer.load_state_dict(
                                torch.load(opt_path, map_location='cpu'))
                        except Exception as e:
                            print(f"Optimizer state skipped ({e})")
                    meta_path = f'{base}_metadata.pkl'
                    if os.path.exists(meta_path):
                        try:
                            with open(meta_path, 'rb') as f:
                                meta     = pickle.load(f)
                                epoch    = meta.get('epoch', 0)
                                acc_list = meta.get('accuracy_list', [])
                            print(f"Loaded metadata: epoch={epoch}")
                        except Exception as e:
                            print(f"Metadata skipped ({e})")
            else:
                # Shapes differ → old checkpoint is incompatible.
                # Log the mismatches and start with fresh random weights.
                mismatches = [
                    k for k in current_state
                    if k not in saved_state or
                       saved_state[k].shape != current_state[k].shape
                ]
                print(
                    f"WARNING: checkpoint architecture mismatch — "
                    f"discarding saved weights and starting fresh.\n"
                    f"  Mismatched keys: {mismatches[:5]}"
                    f"{'...' if len(mismatches) > 5 else ''}"
                )
        except Exception as e:
            print(f"Warning: could not load saved model ({e}). Starting fresh.")
    else:
        print("No saved model found — starting fresh.")

    return model, optimizer, epoch, acc_list


def save_model(model: nn.Module, optimizer, epoch: int, acc_list: list, data_type: str):
    base = f'scheduler/TRPO/dataset/{data_type}'
    try:
        # Guard: never write a checkpoint whose weights contain NaN/Inf.
        # This prevents a single update gone wrong from permanently
        # poisoning the saved model and every future run.
        state = model.state_dict()
        has_corrupt = any(
            torch.isnan(t).any() or torch.isinf(t).any()
            for t in state.values()
        )
        if has_corrupt:
            print(f"WARNING: skipping save at epoch {epoch} — "
                  f"model weights contain NaN/Inf.")
            return
        torch.save(state, f'{base}_model.pth')
        torch.save(optimizer.state_dict(), f'{base}_optimizer.pth')
        with open(f'{base}_metadata.pkl', 'wb') as f:
            pickle.dump({
                'epoch':         epoch,
                'accuracy_list': acc_list,
                'timestamp':     np.datetime64('now'),
            }, f)
        print(f"Model saved at epoch {epoch}")
    except Exception as e:
        print(f"Warning: could not save model ({e})")


def plot_accuracies(acc_list: list, reward_breakdown_log: list = None):
    try:
        import matplotlib.pyplot as plt

        if not acc_list:
            return

        if reward_breakdown_log:
            fig, axes = plt.subplots(2, 3, figsize=(15, 8))

            axes[0, 0].plot(acc_list)
            axes[0, 0].set_title('TRPO Loss')
            axes[0, 0].set_xlabel('Update step')

            keys = ['original', 'load_balance', 'consolidation', 'migration', 'proactive_sla']
            titles = ['Original Reward', 'Load Balance', 'Consolidation', 'Migration Penalty', 'Proactive SLA']
            positions = [(0,1), (0,2), (1,0), (1,1), (1,2)]

            for key, title, pos in zip(keys, titles, positions):
                vals = [e.get(key, 0) for e in reward_breakdown_log]
                axes[pos].plot(vals)
                axes[pos].set_title(title)
                axes[pos].set_xlabel('Step')
        else:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(acc_list)
            ax.set_title('TRPO Training Loss')
            ax.set_xlabel('Update step')
            ax.set_ylabel('Loss')

        plt.tight_layout()
        plt.savefig('scheduler/TRPO/dataset/training_progress.png')
        plt.close()
        print("Training progress plot saved")

    except Exception as e:
        print(f"Could not create plot: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# TRPO Scheduler
# ─────────────────────────────────────────────────────────────────────────────
class TRPOScheduler(Scheduler):
    """
    TRPO-based VM/container scheduler with three major enhancements:

    1. Reward Shaping
       ──────────────
       Five additional shaped reward terms sit alongside the original
       energy/latency/SLA objective:
         - Load balance penalty   : penalise CPU variance across hosts
         - Consolidation bonus    : reward for keeping fewer hosts active
         - Migration penalty      : cost per container migration
         - Proactive SLA penalty  : penalise hosts approaching overload
         - Zero-SLA bonus         : bonus for clean intervals

    2. Attention Network
       ──────────────────
       The flat MLP is replaced with a per-host encoder + multi-head
       self-attention architecture.  This lets the policy reason about
       relationships between hosts ("host 2 is a good target because
       hosts 0 and 1 are nearly full") rather than treating each host's
       features independently.

    3. Hindsight Experience Replay (HER)
       ───────────────────────────────────
       Failed episodes (SLA target not met) are relabelled with the
       *achieved* SLA as a hindsight goal and re-injected into the buffer.
       This converts sparse failure signal into dense learning signal.
       The goal (target SLA rate) is appended to every state vector so
       the network can condition its behaviour on the current goal.
    """

    def __init__(self, data_type: str, training: bool = True):
        super().__init__()
        self.training   = training
        self.data_type  = data_type
        self.hosts      = int(data_type.split('_')[-1])

        # ── State dimension ───────────────────────────────────────────────
        # Per host  : CPU util, RAM util, power util, container fraction → 4
        # Global    : active container ratio, recent SLA rate             → 2
        self.per_host_features = 4
        self.global_features   = 2

        # HER appends 1 goal feature to the global section
        self.use_her = True
        self.her_goal_dim = 1 if self.use_her else 0

        # Total input to network
        # Note: global features are NOT passed to per-host encoder.
        # They are folded into the flat state; the attention network's
        # _split_state uses only the first (hosts * per_host_features)
        # elements for the host block and treats the rest as goal/global.
        # For the attention network goal_dim = global_features + her_goal_dim
        attention_goal_dim = self.global_features + self.her_goal_dim

        self.agent = TRPOAgent(
            per_host_features = self.per_host_features,
            num_hosts         = self.hosts,
            hidden_dim        = 128,
            lr                = 3e-4,
            use_her           = self.use_her,
        )
        # Override goal_dim in the network to include global features too
        # (rebuild with correct goal_dim)
        self.agent.policy = AttentionPolicyNetwork(
            per_host_features = self.per_host_features,
            num_hosts         = self.hosts,
            hidden_dim        = 128,
            num_heads         = 4,
            goal_dim          = attention_goal_dim,
        )
        self.agent.old_policy = deepcopy(self.agent.policy)
        self.agent.optimizer  = optim.Adam(self.agent.policy.parameters(), lr=3e-4)

        # Rebuild HER with correct goal_dim
        if self.use_her:
            self.agent.her = HERBuffer(
                trpo_buffer = self.agent.buffer,
                desired_sla = 0.0,
                her_ratio   = 0.5,
                goal_dim    = self.her_goal_dim,
            )

        # Load existing model
        try:
            self.agent.policy, self.agent.optimizer, self.epoch, self.accuracy_list = \
                load_model(data_type, self.agent.policy)
            self.agent.old_policy.load_state_dict(self.agent.policy.state_dict())
        except Exception as e:
            print(f"Starting with fresh TRPO model: {e}")
            self.epoch         = 0
            self.accuracy_list = []

        # ── Exploration schedule ──────────────────────────────────────────
        self.exploration_rate  = 1.0
        self.exploration_min   = 0.05
        self.exploration_decay = 0.995

        # ── EMA baselines for reward normalisation ────────────────────────
        self._ema_energy  = None
        self._ema_latency = None
        self._ema_alpha   = 0.05

        # ── Transition bookkeeping ────────────────────────────────────────
        self.last_reward   = 0.0
        self.last_action   = None
        self.last_state    = None
        self.last_log_prob = None
        self.last_value    = None

        # ── Migration tracking (for migration penalty in reward) ──────────
        self._migrations_this_step = 0

        # ── HER episode tracking ──────────────────────────────────────────
        self._episode_sla_violations: list = []
        if self.use_her and self.agent.her is not None:
            self.agent.her.start_episode()

        # ── Reward breakdown log (for research paper ablation) ────────────
        self.reward_breakdown_log: list = []

        # Ensure output directory exists
        directory = 'scheduler/TRPO/dataset/'
        if not path.exists(directory):
            from os import makedirs
            makedirs(directory, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────
    # State builder
    # ─────────────────────────────────────────────────────────────────────
    def get_current_schedule(self, her_goal: float = 0.0) -> torch.Tensor:
        """
        Build a GOAL-FREE base state vector (202-dim for 50 hosts):
          [host_0_cpu, host_0_ram, host_0_power, host_0_containers, ...,
           active_container_ratio, recent_sla_rate]

        The HER goal is NOT included here.  It is appended separately:
          - by HERBuffer.finish_episode() before storing to the buffer
          - by _build_action_state() before passing to the network for
            action selection

        This separation prevents the double-appending bug that caused
        204-dim states in the buffer (HER appended goal to an already
        goal-augmented 203-dim state → network expected 203, got 204).
        """
        features: list = []
        total_containers = max(len(self.env.containerlist), 1)

        # ── Per-host features ─────────────────────────────────────────────
        for host in self.env.hostlist:
            features.append(host.getCPU() / 100.0)

            try:
                features.append(host.getRAM() / host.getMaxRAM())
            except AttributeError:
                features.append(host.getCPU() / 100.0)

            try:
                features.append(host.getPower() / host.getMaxPower())
            except AttributeError:
                features.append(host.getCPU() / 100.0)

            count = sum(1 for c in self.env.containerlist
                        if c and c.getHostID() == host.id)
            features.append(count / total_containers)

        # ── Global features ───────────────────────────────────────────────
        active = sum(1 for c in self.env.containerlist if c)
        features.append(active / total_containers)

        if hasattr(self.env, 'stats') and self.env.stats.metrics:
            recent  = self.env.stats.metrics[-5:]
            avg_sla = np.mean([m['slaviolationspercentage'] for m in recent]) / 100.0
            features.append(float(avg_sla))
        else:
            features.append(0.0)

        # NOTE: HER goal is intentionally NOT appended here.
        # It is appended by HERBuffer.finish_episode() and by
        # _build_action_state() so it only appears exactly once.

        return torch.tensor(features, dtype=torch.float32)

    def _build_action_state(self, her_goal: float = 0.0) -> torch.Tensor:
        """
        Return the full goal-augmented state for network inference.
        = get_current_schedule() + [her_goal] appended once.
        This is what the network sees at action-selection time.
        """
        base = self.get_current_schedule()
        if self.use_her:
            goal_tensor = torch.tensor([her_goal], dtype=torch.float32)
            return torch.cat([base, goal_tensor])
        return base

    # ─────────────────────────────────────────────────────────────────────
    # Shaped reward
    # ─────────────────────────────────────────────────────────────────────
    def get_reward(self) -> float:
        if not hasattr(self.env, 'stats') or not self.env.stats.metrics:
            return -1.0

        metrics = self.env.stats.metrics[-1]

        energy  = float(metrics['energytotalinterval'])
        latency = float(metrics['avgresponsetime'])
        sla_pct = float(metrics['slaviolationspercentage']) / 100.0

        # ── EMA normalisation ─────────────────────────────────────────────
        if self._ema_energy is None:
            self._ema_energy  = energy  + 1e-8
            self._ema_latency = latency + 1e-8

        self._ema_energy  = self._ema_alpha * energy  + (1 - self._ema_alpha) * self._ema_energy
        self._ema_latency = self._ema_alpha * latency + (1 - self._ema_alpha) * self._ema_latency

        norm_energy  = energy  / (self._ema_energy  + 1e-8)
        norm_latency = latency / (self._ema_latency + 1e-8)
        sla_penalty  = (sla_pct ** 2) * 3.0

        original_reward = -(
            Coeff_Energy  * norm_energy  +
            Coeff_Latency * norm_latency +
            Coeff_SLA     * sla_penalty
        )

        # ── Shape 1: load balance ─────────────────────────────────────────
        # Penalise variance in CPU utilisation — high variance predicts
        # future SLA violations before they actually happen.
        cpu_utils            = [h.getCPU() / 100.0 for h in self.env.hostlist]
        load_balance_penalty = float(np.var(cpu_utils)) * SHAPE_LOAD_BALANCE

        # ── Shape 2: consolidation bonus ──────────────────────────────────
        # Reward for keeping fewer hosts powered on — directly saves energy.
        active_hosts        = sum(1 for u in cpu_utils if u > IDLE_CPU)
        total_hosts         = len(cpu_utils)
        consolidation_bonus = ((total_hosts - active_hosts) / total_hosts) * SHAPE_CONSOLIDATION

        # ── Shape 3: migration penalty ────────────────────────────────────
        # Each migration costs energy and causes a transient latency spike.
        migration_penalty = self._migrations_this_step * SHAPE_MIGRATION

        # ── Shape 4: proactive SLA warning ───────────────────────────────
        # Penalise hosts that are approaching overload *before* they violate.
        at_risk_hosts     = sum(1 for u in cpu_utils if ATRISK_CPU < u < OVERLOAD_CPU)
        proactive_penalty = at_risk_hosts * SHAPE_PROACTIVE_SLA

        # ── Shape 5: zero-violation bonus ────────────────────────────────
        zero_sla_bonus = SHAPE_ZERO_SLA_BONUS if metrics.get('slaviolations', 1) == 0 else 0.0

        # Normalise each shaped term to zero-mean unit-variance before adding,
        # so their combined variance stays comparable to the original reward.
        # This prevents the TRPO line search from rejecting steps due to
        # inflated advantage estimates caused by high shaping variance.
        shaped_terms = np.array([
            -load_balance_penalty,
            consolidation_bonus,
            -migration_penalty,
            -proactive_penalty,
            zero_sla_bonus,
        ])
        if len(self.reward_breakdown_log) >= 10:
            # Use a rolling window of recent shaped terms for normalisation
            recent_log = self.reward_breakdown_log[-50:]
            keys = ['load_balance', 'consolidation', 'migration', 'proactive_sla', 'zero_sla']
            shaped_mean = np.mean([[e.get(k, 0) for k in keys] for e in recent_log], axis=0)
            shaped_std = np.std([[e.get(k, 0) for k in keys] for e in recent_log], axis=0) + 1e-8
            shaped_terms = (shaped_terms - shaped_mean) / shaped_std * 0.1  # rescale to small range

        shaped_reward = original_reward + shaped_terms.sum()

        # ── Log breakdown for ablation study ─────────────────────────────
        self.reward_breakdown_log.append({
            'original':      original_reward,
            'load_balance':  -load_balance_penalty,
            'consolidation': consolidation_bonus,
            'migration':     -migration_penalty,
            'proactive_sla': -proactive_penalty,
            'zero_sla':      zero_sla_bonus,
            'total':         shaped_reward,
        })

        # Reset migration counter for next step
        self._migrations_this_step = 0

        return float(np.clip(shaped_reward, -5.0, 1.0))

    # ─────────────────────────────────────────────────────────────────────
    # Core TRPO loop
    # ─────────────────────────────────────────────────────────────────────
    def run_TRPO(self, containerIDs: list, use_random: bool) -> list:

        self.epoch     += 1
        her_goal        = 0.0   # desired SLA = 0% violations

        # Reset NaN flag at the start of each step so a single NaN
        # step doesn't permanently block all future buffer accumulation.
        self.agent.policy._nan_detected = False

        # ── Two state representations ─────────────────────────────────────
        # base_state  : goal-free 202-dim vector stored in HER episode buffer.
        #               HER appends the goal when flushing to TRPOBuffer.
        # action_state: full 203-dim vector (base + goal) fed to the network.
        base_state   = self.get_current_schedule()          # 202-dim, no goal
        action_state = self._build_action_state(her_goal)   # 203-dim, goal appended once

        current_reward = self.get_reward()

        # Track SLA for HER episode end
        if hasattr(self.env, 'stats') and self.env.stats.metrics:
            sla_now = self.env.stats.metrics[-1].get('slaviolationspercentage', 0) / 100.0
            self._episode_sla_violations.append(sla_now)

        # Store previous transition (raw base state — HER appends goal at flush)
        if (self.last_state    is not None and
                self.last_action   is not None and
                self.last_log_prob is not None and
                self.last_value    is not None):
            # Use the absolute reward, clamped to a safe range.
            # Differential rewards (current - last) are unbounded and cause
            # advantage explosion in TRPO. The reward shaper already returns
            # values in [-5, 1] so clamping here is just a safety net.
            reward_signal = float(np.clip(current_reward, -5.0, 1.0))
            self.agent.store_transition(
                self.last_state, self.last_action,
                reward_signal,
                self.last_value, self.last_log_prob,
            )

        # ── Placement decisions ───────────────────────────────────────────
        decision: list = []

        if use_random:
            decision = self._random_placement(containerIDs)
            action   = randint(0, self.hosts - 1)
            log_prob = float(np.log(1.0 / self.hosts))
            value    = 0.0
        else:
            # Work on a mutable copy of the full action state for lookahead
            state_np         = action_state.numpy().copy()
            actions_taken:   list = []
            log_probs_taken: list = []
            values_taken:    list = []

            for cid in containerIDs:
                container    = self._find_container(cid)
                state_tensor = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0)
                action_i, log_prob_i, value_i = self.agent.select_action(state_tensor)

                actions_taken.append(action_i)
                log_probs_taken.append(log_prob_i)
                values_taken.append(value_i)

                # Update simulated host load for subsequent containers
                host_cpu_idx = action_i * self.per_host_features
                try:
                    container_load = container.getApparentIPS() / 6000.0 if container else 0.05
                except Exception:
                    container_load = 0.05

                if host_cpu_idx < len(state_np):
                    state_np[host_cpu_idx] = min(state_np[host_cpu_idx] + container_load, 1.0)

                current_host = container.getHostID() if container else -1
                if current_host == -1 or current_host != action_i:
                    decision.append((cid, action_i))
                    if current_host != -1:
                        self._migrations_this_step += 1
                    print(f"DEBUG: TRPO assigning container {cid} "
                          f"(host {current_host} → {action_i})")

            if actions_taken:
                action   = int(np.mean(actions_taken))
                log_prob = float(np.mean(log_probs_taken))
                value    = float(np.mean(values_taken))
            else:
                action, log_prob, value = 0, 0.0, 0.0

        # ── HER episode boundary every N steps ───────────────────────────
        HER_EPISODE_LEN = 20
        if (self.use_her and
                self.agent.her is not None and
                self.epoch % HER_EPISODE_LEN == 0 and
                self._episode_sla_violations):

            achieved_sla = float(np.mean(self._episode_sla_violations))
            self.agent.her.finish_episode(achieved_sla)
            self.agent.her.start_episode()
            self._episode_sla_violations.clear()

        # ── TRPO update ───────────────────────────────────────────────────
        # If NaN was detected during action selection this step, the buffer
        # contains at least one poisoned transition (log_prob=0 from the
        # uniform fallback).  Clear it and resync old_policy so the next
        # update starts from a consistent state.
        if self.agent.policy._nan_detected:
            print("  NaN step detected — clearing buffer to avoid poisoned update")
            self.agent.buffer.clear()
            self.agent.old_policy.load_state_dict(self.agent.policy.state_dict())

        if self.training and len(self.agent.buffer) >= 64:
            print(f"\n{'='*56}")
            print(f"TRPO UPDATE  epoch={self.epoch}  buffer={len(self.agent.buffer)}")

            with torch.no_grad():
                bootstrap_val = self.agent.policy.get_value(
                    action_state.unsqueeze(0)
                ).item()
            if np.isnan(bootstrap_val):
                bootstrap_val = 0.0

            loss = self.agent.update(last_value=bootstrap_val)
            if loss is not None:
                self.accuracy_list.append(loss)
                print(f"Loss: {loss:.4f}")
            print(f"{'='*56}\n")

        # ── Decay exploration ─────────────────────────────────────────────
        self.exploration_rate = max(
            self.exploration_min,
            self.exploration_rate * self.exploration_decay,
        )

        # ── Bookkeeping — store raw base_state for HER episode buffer ─────
        self.last_state    = base_state   # 202-dim, goal-free
        self.last_action   = action
        self.last_log_prob = log_prob
        self.last_value    = value
        self.last_reward   = current_reward

        # ── Periodic save ─────────────────────────────────────────────────
        if self.training and self.epoch % 10 == 0:
            save_model(self.agent.policy, self.agent.optimizer,
                       self.epoch, self.accuracy_list, self.data_type)
            plot_accuracies(self.accuracy_list, self.reward_breakdown_log)

        return decision

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────
    def _find_container(self, cid):
        for c in self.env.containerlist:
            if c and c.id == cid:
                return c
        return None

    def _random_placement(self, containerIDs: list) -> list:
        return [(cid, randint(0, self.hosts - 1)) for cid in containerIDs]

    # ─────────────────────────────────────────────────────────────────────
    # Scheduler interface
    # ─────────────────────────────────────────────────────────────────────
    def selection(self) -> list:
        return []

    def placement(self, containerIDs: list) -> list:
        if not containerIDs:
            return []

        print(f"DEBUG: TRPO placing containers {containerIDs}")

        use_random = (self.training and
                      np.random.random() < self.exploration_rate)

        decision = self.run_TRPO(containerIDs, use_random)

        # Safety net: every unassigned container must be placed
        assigned = {cid for cid, _ in decision}
        for cid in containerIDs:
            container = self._find_container(cid)
            if container and container.getHostID() == -1 and cid not in assigned:
                decision.append((cid, 0))
                print(f"DEBUG: EMERGENCY – assigning container {cid} to host 0")

        print(f"DEBUG: Final TRPO placement decision: {decision}")
        return decision
