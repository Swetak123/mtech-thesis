import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pickle
import threading
import queue
import time
from collections import deque, namedtuple
from copy import deepcopy
from random import sample, randint, random
from .Scheduler import Scheduler
from os import path, mkdir
import math

# Experience tuple for storing transitions
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done', 'log_prob', 'priority'])


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer"""

    def __init__(self, capacity=10000, alpha=0.6, beta_start=0.4, beta_frames=100000):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1

        self.buffer = []
        self.priorities = deque(maxlen=capacity)
        self.position = 0

    def beta_by_frame(self, frame_idx):
        return min(1.0, self.beta_start + frame_idx * (1.0 - self.beta_start) / self.beta_frames)

    def push(self, state, action, reward, next_state, done, log_prob):
        max_priority = max(self.priorities) if self.buffer else 1.0

        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        experience = Experience(state, action, reward, next_state, done, log_prob, max_priority)
        self.buffer[self.position] = experience
        self.priorities.append(max_priority)

        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        if len(self.buffer) == self.capacity:
            priorities = np.array(self.priorities)
        else:
            priorities = np.array(list(self.priorities)[:len(self.buffer)])

        # Calculate sampling probabilities
        probs = priorities ** self.alpha
        probs /= probs.sum()

        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]

        # Calculate importance sampling weights
        beta = self.beta_by_frame(self.frame)
        self.frame += 1

        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()

        return samples, indices, weights

    def update_priorities(self, batch_indices, batch_priorities):
        for idx, priority in zip(batch_indices, batch_priorities):
            self.priorities[idx] = priority + 1e-6  # Small epsilon to prevent zero priority

    def __len__(self):
        return len(self.buffer)


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention mechanism for Transformer"""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        return output, attention_weights

    def forward(self, x, mask=None):
        batch_size, seq_len = x.size(0), x.size(1)

        # Linear projections
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Apply attention
        attention_output, _ = self.scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)

        return self.w_o(attention_output)


class PositionwiseFeedForward(nn.Module):
    """Position-wise Feed Forward Network"""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class GatingLayer(nn.Module):
    """Gating mechanism for controlling information flow"""

    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Linear(d_model, d_model)

    def forward(self, x):
        gate_values = torch.sigmoid(self.gate(x))
        return x * gate_values


class TransformerLayer(nn.Module):
    """Single Transformer layer with gating"""

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.gating = GatingLayer(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feed forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        # Apply gating
        x = self.gating(x)

        return x


class TFDDRLNetwork(nn.Module):
    """TF-DDRL Actor-Critic Network with Transformer"""

    def __init__(self, state_dim, action_dim, d_model=128, n_heads=8, n_layers=2, d_ff=512):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.d_model = d_model

        # Input projection
        self.input_projection = nn.Linear(state_dim, d_model)

        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            TransformerLayer(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])

        # Actor head (policy network)
        self.actor_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

        # Critic head (value network)
        self.critic_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        batch_size = state.size(0)

        # Handle both sequence and single state inputs
        if len(state.shape) == 2:
            state = state.unsqueeze(1)  # Add sequence dimension

        # Project input to model dimension
        x = self.input_projection(state)

        # Apply transformer layers
        for layer in self.transformer_layers:
            x = layer(x)

        # Take the mean across sequence dimension for final representation
        x = x.mean(dim=1)

        # Get policy and value
        policy = self.actor_head(x)
        value = self.critic_head(x)

        return policy, value


class VTraceCorrection:
    """V-trace off-policy correction"""

    def __init__(self, rho_bar=1.0, c_bar=1.0, gamma=0.99):
        self.rho_bar = rho_bar
        self.c_bar = c_bar
        self.gamma = gamma

    def compute_vtrace_targets(self, rewards, values, next_values, dones,
                               target_log_probs, behavior_log_probs):
        """
        Compute V-trace targets for a batch of trajectories
        """
        batch_size, seq_len = rewards.shape

        # Compute importance sampling ratios
        log_rhos = target_log_probs - behavior_log_probs
        rhos = torch.exp(log_rhos)

        # Clip importance weights
        clipped_rhos = torch.clamp(rhos, max=self.rho_bar)
        cs = torch.clamp(rhos, max=self.c_bar)

        # Compute temporal difference errors
        td_errors = rewards + self.gamma * next_values * (1 - dones) - values

        # Initialize V-trace targets
        vtrace_targets = torch.zeros_like(values)

        # Compute V-trace targets for each sequence
        for i in range(batch_size):
            vtrace_target = values[i, -1]  # Start from the last value
            for t in reversed(range(seq_len)):
                delta = clipped_rhos[i, t] * td_errors[i, t]
                vtrace_target = values[i, t] + delta + self.gamma * cs[i, t] * (vtrace_target - values[i, t])
                vtrace_targets[i, t] = vtrace_target

        return vtrace_targets, clipped_rhos


class Actor:
    """Actor component for experience generation"""

    def __init__(self, network, state_dim, action_dim, actor_id=0):
        self.network = network
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.actor_id = actor_id
        self.buffer = PrioritizedReplayBuffer()
        self.trajectory_buffer = []

    def get_action_and_value(self, state):
        """Get action and value from current policy"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            policy, value = self.network(state_tensor)

            # Sample action from policy
            action_probs = torch.distributions.Categorical(policy)
            action = action_probs.sample()
            log_prob = action_probs.log_prob(action)

            return action.item(), log_prob.item(), value.item()

    def collect_experience(self, state, action, reward, next_state, done, log_prob):
        """Store experience in buffer"""
        self.buffer.push(state, action, reward, next_state, done, log_prob)
        self.trajectory_buffer.append((state, action, reward, next_state, done, log_prob))

    def get_trajectory(self, n_steps=10):
        """Get n-step trajectory for learner"""
        if len(self.trajectory_buffer) >= n_steps:
            trajectory = self.trajectory_buffer[-n_steps:]
            return trajectory
        return None


class Learner:
    """Learner component for policy updates"""

    def __init__(self, network, state_dim, action_dim, lr=1e-3):
        self.network = network
        self.optimizer = optim.Adam(network.parameters(), lr=lr)
        self.vtrace = VTraceCorrection()

        # Loss coefficients
        self.value_coeff = 1.0
        self.policy_coeff = 1.0
        self.entropy_coeff = 0.01

    def update_policy(self, trajectories, importance_weights=None):
        """Update policy using collected trajectories"""
        if not trajectories:
            return 0.0, 0.0, 0.0

        # Prepare batch data
        states, actions, rewards, next_states, dones, log_probs = zip(*trajectories)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        behavior_log_probs = torch.FloatTensor(log_probs)

        # Get current policy outputs
        policies, values = self.network(states)
        next_policies, next_values = self.network(next_states)

        # Calculate target log probabilities
        target_log_probs = torch.log(policies.gather(1, actions.unsqueeze(1))).squeeze(1)

        # Reshape for V-trace (add sequence dimension)
        batch_size = len(trajectories)
        seq_len = 1

        rewards = rewards.view(batch_size, seq_len)
        values = values.view(batch_size, seq_len)
        next_values = next_values.view(batch_size, seq_len)
        dones = dones.view(batch_size, seq_len)
        target_log_probs = target_log_probs.view(batch_size, seq_len)
        behavior_log_probs = behavior_log_probs.view(batch_size, seq_len)

        # Compute V-trace targets
        vtrace_targets, clipped_rhos = self.vtrace.compute_vtrace_targets(
            rewards, values, next_values, dones, target_log_probs, behavior_log_probs
        )

        # Flatten back
        values = values.view(-1)
        vtrace_targets = vtrace_targets.view(-1)
        clipped_rhos = clipped_rhos.view(-1)
        target_log_probs = target_log_probs.view(-1)

        # Calculate losses
        value_loss = F.mse_loss(values, vtrace_targets.detach())

        advantages = vtrace_targets - values
        policy_loss = -(clipped_rhos.detach() * target_log_probs * advantages.detach()).mean()

        entropy_loss = -(policies * torch.log(policies + 1e-8)).sum(dim=1).mean()

        # Total loss
        total_loss = (self.value_coeff * value_loss +
                      self.policy_coeff * policy_loss +
                      self.entropy_coeff * entropy_loss)

        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        self.optimizer.step()

        return total_loss.item(), value_loss.item(), policy_loss.item()


class TFDDRLScheduler(Scheduler):
    """Main TF-DDRL Scheduler class"""

    def __init__(self, data_type, training=True, n_actors=4):
        super().__init__()  # Initialize the parent Scheduler class
        self.data_type = data_type
        self.training = training
        self.hosts = int(data_type.split('_')[-1]) if '_' in data_type else 5
        self.n_actors = n_actors

        # State and action dimensions - will be set dynamically
        self.expected_state_dim = None  # Store expected state dimension
        self.state_dim = None  # Will be set after first state observation
        self.action_dim = self.hosts

        # Initialize network (will be created after first state observation)
        self.network = None

        # Initialize actors and learner (will be created after network)
        self.actors = None
        self.learner = None

        # Training state
        self.epoch = 0
        self.last_schedule = None
        self.last_state = None
        self.accuracy_list = []

        # Model saving/loading
        self.model_path = f'scheduler/TF_DDRL/models/{data_type}_model.pth'
        self.buffer_path = f'scheduler/TF_DDRL/buffers/{data_type}_buffer.pkl'

        # Create directories
        for directory in ['scheduler/TF_DDRL/models/', 'scheduler/TF_DDRL/buffers/']:
            if not path.exists(directory):
                mkdir(directory)

        # Initialize environment reference
        self.env = None

        # Load model if exists
        self.load_model()

    def setEnvironment(self, env):
        """Set the environment reference"""
        self.env = env

        # Try to get environment structure info
        try:
            if hasattr(env, 'hostlist') and hasattr(env, 'containerlist'):
                hosts_count = len(env.hostlist)
                containers_count = len(env.containerlist)
            elif hasattr(env, 'hosts') and hasattr(env, 'containers'):
                hosts_count = len(env.hosts)
                containers_count = len(env.containers)
            elif hasattr(env, 'datacenter'):
                if hasattr(env.datacenter, 'hostlist'):
                    hosts_count = len(env.datacenter.hostlist)
                    containers_count = len(env.datacenter.containerlist) if hasattr(env.datacenter,
                                                                                    'containerlist') else 0
                else:
                    hosts_count = "unknown"
                    containers_count = "unknown"
            else:
                hosts_count = "unknown"
                containers_count = "unknown"

            print(f"Environment set with {hosts_count} hosts and {containers_count} containers")
        except Exception as e:
            print(f"Could not determine environment structure: {e}")

    def reinitialize_network_if_needed(self, current_state_dim):
        """Reinitialize network if state dimension changed significantly"""
        if self.network is None or self.state_dim != current_state_dim:
            print(f"Reinitializing network: old_dim={self.state_dim}, new_dim={current_state_dim}")

            # Store old network for potential transfer learning
            old_network = self.network

            # Initialize new network
            self.state_dim = current_state_dim
            self.network = TFDDRLNetwork(self.state_dim, self.action_dim)

            # Try to transfer weights if possible
            if old_network is not None and self.training:
                try:
                    self.transfer_network_weights(old_network, self.network)
                    print("Successfully transferred weights from old network")
                except Exception as e:
                    print(f"Could not transfer weights: {e}")
                    print("Using fresh network initialization")

            # Reinitialize actors and learner
            self.actors = [Actor(self.network, self.state_dim, self.action_dim, i)
                           for i in range(self.n_actors)]
            self.learner = Learner(self.network, self.state_dim, self.action_dim)

            print(f"Network reinitialized with state_dim={self.state_dim}, action_dim={self.action_dim}")

    def transfer_network_weights(self, old_network, new_network):
        """Transfer compatible weights from old network to new network"""
        old_state_dict = old_network.state_dict()
        new_state_dict = new_network.state_dict()

        transferred_layers = []

        for name, param in new_state_dict.items():
            if name in old_state_dict:
                old_param = old_state_dict[name]

                # Only transfer if shapes match exactly
                if old_param.shape == param.shape:
                    new_state_dict[name] = old_param.clone()
                    transferred_layers.append(name)
                else:
                    print(f"Shape mismatch for {name}: old={old_param.shape}, new={param.shape}")

        new_network.load_state_dict(new_state_dict)
        print(f"Transferred weights for {len(transferred_layers)} layers: {transferred_layers[:5]}...")

    def get_current_state(self, env):
        """Extract current system state with consistent sizing"""
        try:
            # Try different ways to access host and container lists
            if hasattr(env, 'hostlist') and hasattr(env, 'containerlist'):
                hostlist = env.hostlist
                containerlist = env.containerlist
            elif hasattr(env, 'hosts') and hasattr(env, 'containers'):
                hostlist = env.hosts
                containerlist = env.containers
            elif hasattr(env, 'datacenter'):
                if hasattr(env.datacenter, 'hostlist'):
                    hostlist = env.datacenter.hostlist
                    containerlist = env.datacenter.containerlist if hasattr(env.datacenter, 'containerlist') else []
                else:
                    raise AttributeError("Could not find hostlist in datacenter")
            else:
                raise AttributeError(f"Could not find host/container lists in environment of type {type(env)}")

            # Host CPU utilization - fixed size based on number of hosts
            cpu_utils = []
            for i, host in enumerate(hostlist):
                if hasattr(host, 'getCPU'):
                    cpu_utils.append(host.getCPU() / 100.0)
                elif hasattr(host, 'cpu'):
                    cpu_utils.append(host.cpu / 100.0)
                elif hasattr(host, 'utilization'):
                    cpu_utils.append(host.utilization / 100.0)
                else:
                    cpu_utils.append(0.5)  # Default moderate utilization

            # Container features - CONSISTENT approach
            # Always use summary statistics to ensure consistent state size
            active_containers = [c for c in containerlist if c is not None]

            total_ips = 0
            placed_count = 0
            unplaced_count = 0
            total_containers = len(active_containers)

            for container in active_containers:
                # Get IPS
                if hasattr(container, 'getApparentIPS'):
                    total_ips += container.getApparentIPS()
                elif hasattr(container, 'ips'):
                    total_ips += container.ips

                # Get placement status
                is_placed = False
                if hasattr(container, 'getHostID'):
                    is_placed = container.getHostID() != -1
                elif hasattr(container, 'host_id'):
                    is_placed = container.host_id != -1
                elif hasattr(container, 'host'):
                    is_placed = container.host is not None

                if is_placed:
                    placed_count += 1
                else:
                    unplaced_count += 1

            # Summary features - ALWAYS the same number of features
            avg_ips = total_ips / max(1, total_containers) / 6000.0
            placement_ratio = placed_count / max(1, total_containers)
            container_load = total_containers / 100.0  # Normalize container count
            unplaced_ratio = unplaced_count / max(1, total_containers)

            # Fixed container feature size
            container_features = [avg_ips, placement_ratio, container_load, unplaced_ratio]

            # Combine all features
            state = cpu_utils + container_features

            expected_size = len(hostlist) + 4  # hosts + 4 container summary features
            actual_size = len(state)

            print(f"Debug: State size consistency check - expected: {expected_size}, actual: {actual_size}")

            if actual_size != expected_size:
                print(f"Warning: State size inconsistency detected")
                # Pad or truncate to expected size
                if actual_size < expected_size:
                    state.extend([0.0] * (expected_size - actual_size))
                else:
                    state = state[:expected_size]

            return np.array(state, dtype=np.float32)

        except Exception as e:
            print(f"Error in get_current_state: {e}")
            import traceback
            traceback.print_exc()

            # Return a reasonable default state with consistent size
            default_size = self.hosts + 4  # hosts + 4 container summary features
            print(f"Debug: Using default state size: {default_size}")
            return np.array([0.5] * default_size, dtype=np.float32)

    def calculate_reward(self, env):
        """Calculate reward based on weighted cost model"""
        try:
            metrics = env.stats.metrics[-1]

            # Get recent metrics for normalization
            recent_metrics = env.stats.metrics[-20:] if len(env.stats.metrics) >= 20 else env.stats.metrics

            # Energy consumption (normalized)
            energy = metrics.get('energytotalinterval', 0)
            energies = [m.get('energytotalinterval', 0) for m in recent_metrics]
            min_e, max_e = min(energies), max(energies)
            normalized_energy = (energy - min_e) / (0.1 + max_e - min_e)

            # Response time (normalized)
            response_time = metrics.get('avgresponsetime', 0)
            response_times = [m.get('avgresponsetime', 0) for m in recent_metrics]
            max_rt = max(response_times) if response_times else 1.0
            normalized_response_time = response_time / (0.1 + max_rt)

            # Weighted cost (lower is better, so negate for reward)
            w1, w2, w3 = 0.33, 0.33, 0.34  # Weights for response time, energy, monetary cost
            weighted_cost = w1 * normalized_response_time + w2 * normalized_energy

            reward = -weighted_cost  # Negative because we want to minimize cost

            return reward

        except (IndexError, KeyError):
            return -0.5  # Default penalty if metrics unavailable

    def run_tf_ddrl(self, env, container_ids):
        """Main TF-DDRL scheduling logic"""
        self.epoch += 1
        current_state = self.get_current_state(env)

        # Initialize or reinitialize network if needed
        self.reinitialize_network_if_needed(len(current_state))

        # Calculate reward for previous action
        reward = self.calculate_reward(env) if self.last_state is not None else 0.0

        # Store experience if we have previous state and action
        if self.last_state is not None and hasattr(self, 'last_action'):
            done = False  # In continuous scheduling, episodes don't really end
            actor_idx = self.epoch % self.n_actors

            # Ensure state dimensions match
            if len(self.last_state) == len(current_state):
                self.actors[actor_idx].collect_experience(
                    self.last_state, self.last_action, reward,
                    current_state, done, self.last_log_prob
                )
            else:
                print(f"Skipping experience storage due to state dimension mismatch: "
                      f"{len(self.last_state)} vs {len(current_state)}")

        # Get action from current actor
        actor_idx = self.epoch % self.n_actors
        action, log_prob, value = self.actors[actor_idx].get_action_and_value(current_state)

        # Store for next iteration
        self.last_state = current_state.copy()
        self.last_action = action
        self.last_log_prob = log_prob

        # Training updates
        if self.training and self.epoch % 10 == 0:
            self.update_policy()

        # Get host and container lists
        try:
            if hasattr(env, 'hostlist') and hasattr(env, 'containerlist'):
                hostlist = env.hostlist
                containerlist = env.containerlist
            elif hasattr(env, 'hosts') and hasattr(env, 'containers'):
                hostlist = env.hosts
                containerlist = env.containers
            elif hasattr(env, 'datacenter'):
                hostlist = env.datacenter.hostlist
                containerlist = env.datacenter.containerlist if hasattr(env.datacenter, 'containerlist') else []
            else:
                print(f"Warning: Could not find host/container lists in environment")
                return []
        except Exception as e:
            print(f"Error accessing host/container lists: {e}")
            return []

        # Convert action to container-host assignments
        decisions = []
        if container_ids:
            # Make sure action is valid
            if action >= len(hostlist):
                action = action % len(hostlist)  # Wrap around if action is out of bounds

            # Assign containers to hosts
            for i, cid in enumerate(container_ids):
                if cid < len(containerlist):
                    container = containerlist[cid]
                    if container:
                        # Check if container is unplaced
                        is_unplaced = False
                        if hasattr(container, 'getHostID'):
                            is_unplaced = container.getHostID() == -1
                        elif hasattr(container, 'host_id'):
                            is_unplaced = container.host_id == -1
                        elif hasattr(container, 'host'):
                            is_unplaced = container.host is None
                        else:
                            is_unplaced = True  # Assume unplaced if we can't determine

                        if is_unplaced:
                            # Use different hosts for different containers
                            host_id = (action + i) % len(hostlist)
                            decisions.append((cid, host_id))

        return decisions

    def update_policy(self):
        """Update policy using collected experiences"""
        # Skip if network not initialized yet
        if self.network is None or self.actors is None:
            return

        # Collect trajectories from all actors
        all_trajectories = []
        for actor in self.actors:
            if len(actor.buffer) > 0:
                # Sample from actor's buffer
                if len(actor.buffer) >= 32:
                    experiences, indices, weights = actor.buffer.sample(32)
                    trajectories = [(exp.state, exp.action, exp.reward,
                                     exp.next_state, exp.done, exp.log_prob)
                                    for exp in experiences]
                    all_trajectories.extend(trajectories)

        if all_trajectories:
            # Update policy
            total_loss, value_loss, policy_loss = self.learner.update_policy(all_trajectories)

            # Log losses
            self.accuracy_list.append((total_loss, value_loss, policy_loss))
            print(f"Epoch {self.epoch}: Total Loss: {total_loss:.4f}, "
                  f"Value Loss: {value_loss:.4f}, Policy Loss: {policy_loss:.4f}")

            # Save model periodically
            if self.epoch % 100 == 0:
                self.save_model()

    def save_model(self):
        """Save model and training state"""
        if self.network is None:
            return

        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.learner.optimizer.state_dict() if self.learner else None,
            'epoch': self.epoch,
            'accuracy_list': self.accuracy_list,
            'state_dim': self.state_dim
        }, self.model_path)

        # Save buffers
        if self.actors is not None:
            buffers_data = [actor.buffer for actor in self.actors]
            with open(self.buffer_path, 'wb') as f:
                pickle.dump(buffers_data, f)

    def load_model(self):
        """Load model and training state"""
        if path.exists(self.model_path):
            try:
                checkpoint = torch.load(self.model_path)

                # Get state dimension from saved model
                if 'state_dim' in checkpoint:
                    self.expected_state_dim = checkpoint['state_dim']
                    print(f"Found saved model with state_dim={self.expected_state_dim}")

                    # Don't initialize network here - wait for actual state observation
                    # Store other training info
                    self.epoch = checkpoint.get('epoch', 0)
                    self.accuracy_list = checkpoint.get('accuracy_list', [])

                    print(f"Model metadata loaded from epoch {self.epoch}")
                else:
                    print("Old model format detected, state_dim will be determined dynamically")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Starting with fresh model")

    def initialize_from_checkpoint(self, checkpoint):
        """Initialize network from checkpoint after state dimension is known"""
        try:
            # Initialize network with correct dimensions
            self.network = TFDDRLNetwork(self.state_dim, self.action_dim)
            self.network.load_state_dict(checkpoint['network_state_dict'])

            # Initialize actors and learner
            self.actors = [Actor(self.network, self.state_dim, self.action_dim, i)
                           for i in range(self.n_actors)]
            self.learner = Learner(self.network, self.state_dim, self.action_dim)

            if checkpoint.get('optimizer_state_dict') and self.learner:
                self.learner.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            print(f"Successfully initialized network from checkpoint with state_dim={self.state_dim}")

            # Load buffers if available
            if path.exists(self.buffer_path):
                try:
                    with open(self.buffer_path, 'rb') as f:
                        buffers_data = pickle.load(f)
                        for i, buffer_data in enumerate(buffers_data):
                            if i < len(self.actors):
                                self.actors[i].buffer = buffer_data
                    print("Buffers loaded successfully")
                except Exception as e:
                    print(f"Could not load buffers: {e}")

            return True
        except Exception as e:
            print(f"Error initializing from checkpoint: {e}")
            return False

    def selection(self):
        """Required method - returns empty list as we don't use separate selection"""
        return []

    def placement(self, container_ids):
        """Main placement method called by the scheduler"""
        # Safety check: if no containers to place, return empty
        if not container_ids:
            return []

        # Check if environment is set
        if self.env is None:
            print("Error: Environment not set! Call setEnvironment() first.")
            return []

        # Get current state and determine if we need to initialize/reinitialize
        try:
            current_state = self.get_current_state(self.env)
            current_state_dim = len(current_state)

            # If network not initialized yet
            if self.network is None:
                # Check if we have a saved checkpoint to load
                if path.exists(self.model_path) and self.expected_state_dim:
                    if current_state_dim == self.expected_state_dim:
                        # State dimensions match, load from checkpoint
                        checkpoint = torch.load(self.model_path)
                        self.state_dim = current_state_dim
                        success = self.initialize_from_checkpoint(checkpoint)
                        if success:
                            print(f"Network initialized from checkpoint with matching state_dim={current_state_dim}")
                        else:
                            # Fallback to fresh initialization
                            self.reinitialize_network_if_needed(current_state_dim)
                    else:
                        # State dimensions don't match, start fresh
                        print(f"State dimension mismatch: saved={self.expected_state_dim}, current={current_state_dim}")
                        print("Initializing fresh network")
                        self.reinitialize_network_if_needed(current_state_dim)
                else:
                    # No checkpoint or no expected dimension, start fresh
                    print("No valid checkpoint found, initializing fresh network")
                    self.reinitialize_network_if_needed(current_state_dim)

            # Use TF-DDRL for placement
            decisions = self.run_tf_ddrl(self.env, container_ids)
            print(f"TF-DDRL placement decisions: {decisions}")

        except Exception as e:
            print(f"Error in TF-DDRL placement: {e}")
            import traceback
            traceback.print_exc()

            # Fallback to round-robin
            decisions = []
            try:
                # Get host and container lists for fallback
                if hasattr(self.env, 'hostlist') and hasattr(self.env, 'containerlist'):
                    hostlist = self.env.hostlist
                    containerlist = self.env.containerlist
                elif hasattr(self.env, 'hosts') and hasattr(self.env, 'containers'):
                    hostlist = self.env.hosts
                    containerlist = self.env.containers
                elif hasattr(self.env, 'datacenter'):
                    hostlist = self.env.datacenter.hostlist
                    containerlist = self.env.datacenter.containerlist if hasattr(self.env.datacenter,
                                                                                 'containerlist') else []
                else:
                    print("Could not find host/container lists for fallback")
                    return []

                for i, cid in enumerate(container_ids):
                    if cid < len(containerlist):
                        container = containerlist[cid]
                        if container:
                            # Check if unplaced
                            is_unplaced = True
                            if hasattr(container, 'getHostID'):
                                is_unplaced = container.getHostID() == -1
                            elif hasattr(container, 'host_id'):
                                is_unplaced = container.host_id == -1
                            elif hasattr(container, 'host'):
                                is_unplaced = container.host is None

                            if is_unplaced:
                                host_id = i % len(hostlist)
                                decisions.append((cid, host_id))
            except Exception as fallback_e:
                print(f"Fallback placement also failed: {fallback_e}")
                return []

            print(f"Using fallback round-robin placement: {decisions}")

        # Final safety check: ensure all containers are placed
        if decisions:
            placed_containers = {cid for cid, _ in decisions}
            try:
                # Get container and host lists for safety check
                if hasattr(self.env, 'hostlist') and hasattr(self.env, 'containerlist'):
                    hostlist = self.env.hostlist
                    containerlist = self.env.containerlist
                elif hasattr(self.env, 'hosts') and hasattr(self.env, 'containers'):
                    hostlist = self.env.hosts
                    containerlist = self.env.containers
                elif hasattr(self.env, 'datacenter'):
                    hostlist = self.env.datacenter.hostlist
                    containerlist = self.env.datacenter.containerlist if hasattr(self.env.datacenter,
                                                                                 'containerlist') else []
                else:
                    return decisions  # Can't do safety check, return what we have

                for cid in container_ids:
                    if cid not in placed_containers and cid < len(containerlist):
                        container = containerlist[cid]
                        if container:
                            # Check if unplaced
                            is_unplaced = True
                            if hasattr(container, 'getHostID'):
                                is_unplaced = container.getHostID() == -1
                            elif hasattr(container, 'host_id'):
                                is_unplaced = container.host_id == -1
                            elif hasattr(container, 'host'):
                                is_unplaced = container.host is None

                            if is_unplaced:
                                # Use a simple fallback strategy
                                host_id = cid % len(hostlist)
                                decisions.append((cid, host_id))
                                print(f"Adding fallback placement for container {cid} to host {host_id}")
            except Exception as e:
                print(f"Error in safety check: {e}")

        return decisions

# Usage example:
# if __name__ == "__main__":
#     # Example usage
#     data_type = "energy_5"  # 5 hosts
#     scheduler = TFDDRLScheduler(data_type, training=True, n_actors=4)
#
#     # Set environment (this would be called by the simulation framework)
#     # scheduler.setEnvironment(env)
#
#     # In a real scenario, placement would be called by the simulation framework
#     # decisions = scheduler.placement(container_ids)