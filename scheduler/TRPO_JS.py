import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import pickle
from os import path, mkdir
from copy import deepcopy
from random import sample, randint
from .Scheduler import *


# TRPO specific neural network
class TRPOPolicyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(TRPOPolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, output_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        return policy_logits, value

    def get_action_and_value(self, x):
        policy_logits, value = self.forward(x)
        dist = Categorical(logits=policy_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value

    def get_value(self, x):
        _, value = self.forward(x)
        return value

    def evaluate_actions(self, x, actions):
        policy_logits, value = self.forward(x)
        dist = Categorical(logits=policy_logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value


class TRPOBuffer:
    def __init__(self, max_size=1000):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.advantages = []
        self.returns = []
        self.max_size = max_size

    def store(self, state, action, reward, value, log_prob):
        if len(self.states) >= self.max_size:
            # Remove oldest entries
            self.states.pop(0)
            self.actions.pop(0)
            self.rewards.pop(0)
            self.values.pop(0)
            self.log_probs.pop(0)

        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)

    def compute_advantages_and_returns(self, gamma=0.99, lam=0.95):
        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        values = torch.tensor(self.values, dtype=torch.float32)

        # Compute returns (discounted cumulative rewards)
        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)

        last_advantage = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + gamma * next_value - values[t]
            advantages[t] = delta + gamma * lam * last_advantage
            returns[t] = advantages[t] + values[t]
            last_advantage = advantages[t]

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.advantages = advantages.tolist()
        self.returns = returns.tolist()

    def get_batch(self):
        states = torch.stack(self.states)
        actions = torch.tensor(self.actions, dtype=torch.long)
        returns = torch.tensor(self.returns, dtype=torch.float32)
        advantages = torch.tensor(self.advantages, dtype=torch.float32)
        old_log_probs = torch.tensor(self.log_probs, dtype=torch.float32)

        return states, actions, returns, advantages, old_log_probs

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.advantages.clear()
        self.returns.clear()


class TRPOAgent:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=3e-4):
        self.policy = TRPOPolicyNetwork(input_dim, hidden_dim, output_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = TRPOBuffer()

        # TRPO hyperparameters
        self.max_jsd = 0.01  # KL divergence constraint
        self.damping = 0.1
        self.cg_iters = 10
        self.accept_ratio = 0.1
        self.max_backtracks = 10
        self.value_loss_coef = 0.5
        self.entropy_coef = 0.01

    def select_action(self, state):
        with torch.no_grad():
            action, log_prob, entropy, value = self.policy.get_action_and_value(state)
        return action.item(), log_prob.item(), value.item()

    def store_transition(self, state, action, reward, value, log_prob):
        self.buffer.store(state, action, reward, value, log_prob)

    def conjugate_gradients(self, Avp, b, nsteps, residual_tol=1e-10):
        x = torch.zeros(b.size())
        r = b.clone()
        p = b.clone()
        rdotr = torch.dot(r, r)

        for i in range(nsteps):
            _Avp = Avp(p)
            alpha = rdotr / torch.dot(p, _Avp)
            x += alpha * p
            r -= alpha * _Avp
            new_rdotr = torch.dot(r, r)
            betta = new_rdotr / rdotr
            p = r + betta * p
            rdotr = new_rdotr
            if rdotr < residual_tol:
                break
        return x

    def linesearch(self, model, f, x, fullstep, expected_improve_rate):
        fval = f(True).data
        for (_n_backtracks, stepfrac) in enumerate(.5 ** np.arange(self.max_backtracks)):
            xnew = x + stepfrac * fullstep
            set_flat_params_to(model, xnew)
            newfval = f(True).data
            actual_improve = fval - newfval
            expected_improve = expected_improve_rate * stepfrac
            ratio = actual_improve / expected_improve

            if ratio.item() > self.accept_ratio and actual_improve.item() > 0:
                return True, xnew
        return False, x

    def update(self):
        if len(self.buffer.states) < 8:  # Further reduced minimum batch size
            return None

        try:
            self.buffer.compute_advantages_and_returns()
            states, actions, returns, advantages, old_log_probs = self.buffer.get_batch()

            # Check for valid data
            if torch.isnan(states).any() or torch.isnan(advantages).any():
                print("WARNING: NaN values detected in batch, skipping update")
                self.buffer.clear()
                return None

            # Get old policy parameters
            old_params = get_flat_params_from(self.policy)

            def get_loss(volatile=False):
                log_probs, entropy, values = self.policy.evaluate_actions(states, actions)

                # Policy loss (surrogate loss)
                ratio = torch.exp(log_probs - old_log_probs)
                surr_loss = -(ratio * advantages).mean()

                # Value loss
                value_loss = F.mse_loss(values.squeeze(), returns)

                # Total loss
                total_loss = surr_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                return total_loss

            def get_jsd():
                # Compute the probability distributions
                with torch.no_grad():
                    old_policy_logits, _ = self.policy.forward(states)
                new_policy_logits, _ = self.policy.forward(states)

                # Convert logits to probabilities
                old_probs = F.softmax(old_policy_logits, dim=-1)
                new_probs = F.softmax(new_policy_logits, dim=-1)

                # Avoid numerical issues
                old_probs = torch.clamp(old_probs, 1e-8, 1.0)
                new_probs = torch.clamp(new_probs, 1e-8, 1.0)

                # Mean distribution
                m = 0.5 * (old_probs + new_probs)

                # Compute Jensen–Shannon divergence
                jsd = 0.5 * (torch.sum(old_probs * torch.log(old_probs / m), dim=1) +
                             torch.sum(new_probs * torch.log(new_probs / m), dim=1))

                return jsd.mean()

            def Fvp(v):
                jsd = get_jsd()
                grads = torch.autograd.grad(jsd, self.policy.parameters(), create_graph=True, allow_unused=True)
                flat_grad_jsd = torch.cat([
                    grad.view(-1) if grad is not None else torch.zeros_like(param).view(-1)
                    for grad, param in zip(grads, self.policy.parameters())
                ])

                jsd_v = (flat_grad_jsd * v).sum()
                grads = torch.autograd.grad(jsd_v, self.policy.parameters(), allow_unused=True)
                flat_grad_grad_jsd = torch.cat([
                    grad.contiguous().view(-1) if grad is not None else torch.zeros_like(param).view(-1)
                    for grad, param in zip(grads, self.policy.parameters())
                ])

                return flat_grad_grad_jsd + v * self.damping

            loss = get_loss()
            grads = torch.autograd.grad(loss, self.policy.parameters(), allow_unused=True)
            loss_grad = torch.cat([grad.view(-1) if grad is not None else torch.zeros_like(param).view(-1)
                                   for grad, param in zip(grads, self.policy.parameters())]).data

            stepdir = self.conjugate_gradients(Fvp, -loss_grad, self.cg_iters)
            shs = 0.5 * (stepdir * Fvp(stepdir)).sum(0, keepdim=True)

            lm = torch.sqrt(shs / self.max_jsd)
            fullstep = stepdir / lm[0]

            neggdotstepdir = (-loss_grad * stepdir).sum(0, keepdim=True)

            success, new_params = self.linesearch(self.policy, get_loss, old_params, fullstep, neggdotstepdir / lm[0])
            set_flat_params_to(self.policy, new_params)

            self.buffer.clear()

            return loss.item()

        except Exception as e:
            print(f"WARNING: TRPO update failed: {e}")
            self.buffer.clear()  # Clear buffer to prevent repeated failures
            return None


# Helper functions for parameter manipulation
def get_flat_params_from(model):
    params = []
    for param in model.parameters():
        params.append(param.data.view(-1))
    flat_params = torch.cat(params)
    return flat_params


def set_flat_params_to(model, flat_params):
    prev_ind = 0
    for param in model.parameters():
        flat_size = int(np.prod(list(param.size())))
        param.data.copy_(
            flat_params[prev_ind:prev_ind + flat_size].view(param.size()))
        prev_ind += flat_size


def load_model(model_name, model, data_type):
    """Load saved model if it exists"""
    import os
    model_path = f'scheduler/TRPO/dataset/{data_type}_model.pth'
    optimizer_path = f'scheduler/TRPO/dataset/{data_type}_optimizer.pth'
    metadata_path = f'scheduler/TRPO/dataset/{data_type}_metadata.pkl'

    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    epoch = 0
    accuracy_list = []

    try:
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path))
            print(f"Loaded model from {model_path}")

        if os.path.exists(optimizer_path):
            optimizer.load_state_dict(torch.load(optimizer_path))
            print(f"Loaded optimizer from {optimizer_path}")

        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
                epoch = metadata.get('epoch', 0)
                accuracy_list = metadata.get('accuracy_list', [])
            print(f"Loaded metadata: epoch {epoch}, accuracy_list length {len(accuracy_list)}")

    except Exception as e:
        print(f"Warning: Could not load saved model: {e}")
        print("Starting with fresh model")

    return model, optimizer, epoch, accuracy_list


def save_model(model, optimizer, epoch, accuracy_list, data_type=None):
    """Save model, optimizer, and metadata"""
    try:
        base_path = 'scheduler/TRPO/dataset/'
        if data_type is None:
            data_type = 'default'

        model_path = f'{base_path}{data_type}_model.pth'
        optimizer_path = f'{base_path}{data_type}_optimizer.pth'
        metadata_path = f'{base_path}{data_type}_metadata.pkl'

        # Save model
        torch.save(model.state_dict(), model_path)

        # Save optimizer
        torch.save(optimizer.state_dict(), optimizer_path)

        # Save metadata
        metadata = {
            'epoch': epoch,
            'accuracy_list': accuracy_list,
            'timestamp': np.datetime64('now')
        }
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)

        print(f"Model saved at epoch {epoch}")

    except Exception as e:
        print(f"Warning: Could not save model: {e}")


def plot_accuracies(accuracy_list):
    """Plot training progress"""
    try:
        import matplotlib.pyplot as plt

        if not accuracy_list:
            return

        plt.figure(figsize=(10, 6))

        # If accuracy_list contains tuples (total_loss, value_loss, policy_loss)
        if isinstance(accuracy_list[0], (tuple, list)) and len(accuracy_list[0]) == 3:
            total_losses = [x[0] for x in accuracy_list]
            value_losses = [x[1] for x in accuracy_list]
            policy_losses = [x[2] for x in accuracy_list]

            plt.subplot(1, 3, 1)
            plt.plot(total_losses)
            plt.title('Total Loss')
            plt.xlabel('Episode')
            plt.ylabel('Loss')

            plt.subplot(1, 3, 2)
            plt.plot(value_losses)
            plt.title('Value Loss')
            plt.xlabel('Episode')
            plt.ylabel('Loss')

            plt.subplot(1, 3, 3)
            plt.plot(policy_losses)
            plt.title('Policy Loss')
            plt.xlabel('Episode')
            plt.ylabel('Loss')
        else:
            # Simple loss values
            plt.plot(accuracy_list)
            plt.title('TRPO Training Loss')
            plt.xlabel('Episode')
            plt.ylabel('Loss')

        plt.tight_layout()
        plt.savefig('scheduler/TRPO/dataset/training_progress.png')
        plt.close()
        print("Training progress plot saved")

    except ImportError:
        print("Matplotlib not available - skipping plot generation")
    except Exception as e:
        print(f"Could not create plot: {e}")


# Constants (these should be defined in your config)
Coeff_Energy = 0.7
Coeff_Latency = 0.3


class TRPOSchedulerJS(Scheduler):
    def __init__(self, data_type, training=True):
        super().__init__()
        self.training = training
        self.hosts = int(data_type.split('_')[-1])
        self.last_schedule = None
        self.data_type = data_type

        # Initialize TRPO agent
        input_dim = self.hosts * 2 if '_' in data_type else self.hosts  # CPU + container info
        hidden_dim = 128
        output_dim = self.hosts  # Number of possible host assignments

        self.agent = TRPOAgent(input_dim, hidden_dim, output_dim)

        # Load existing model if available
        try:
            self.agent.policy, self.agent.optimizer, self.epoch, self.accuracy_list = load_model(
                data_type + '_TRPO', self.agent.policy, data_type
            )
        except Exception as e:
            print(f"Starting with fresh TRPO model: {e}")
            self.epoch = 0
            self.accuracy_list = []
        self.epoch = 0
        self.accuracy_list = []

        # Buffer for experience storage
        directory = 'scheduler/TRPO/dataset/'
        self.buffer_path = directory + 'buffer.pkl'
        if not path.exists(directory):
            from os import makedirs
            makedirs(directory, exist_ok=True)

        self.last_reward = 0
        self.last_action = None
        self.last_state = None
        self.last_log_prob = None
        self.last_value = None

    def get_current_schedule(self):
        cpu = [host.getCPU() / 100 for host in self.env.hostlist]
        cpu = np.array([cpu]).transpose()

        if '_' in self.data_type:
            cpuC = [(c.getApparentIPS() / 6000 if c else 0) for c in self.env.containerlist]
            cpuC = np.array([cpuC]).transpose()
            cpu = np.concatenate((cpu, cpuC), axis=1)

        # Flatten the state for the neural network
        state = torch.tensor(cpu.flatten(), dtype=torch.float32)

        # Get previous allocation for reference
        prev_alloc = {}
        for c in self.env.containerlist:
            if c:
                current_host = c.getHostID()
                prev_alloc[c.id] = current_host if current_host != -1 else 0

        return state, prev_alloc

    def get_reward(self):
        if not hasattr(self.env, 'stats') or not self.env.stats.metrics:
            return -0.5

        energy = self.env.stats.metrics[-1]['energytotalinterval']
        all_energies = [e['energytotalinterval'] for e in self.env.stats.metrics[-20:]]
        all_latencies = [e['avgresponsetime'] for e in self.env.stats.metrics[-20:]]

        min_e, max_e = min(all_energies), max(all_energies)
        energy = (energy - min_e) / (0.1 + max_e - min_e)

        if '_' in self.data_type:
            latency = self.env.stats.metrics[-1]['avgresponsetime']
            latency = (latency) / (0.1 + max(all_latencies))
            reward = -(Coeff_Energy * energy + Coeff_Latency * latency)
        else:
            reward = -energy

        return reward

    def run_TRPO(self, containerIDs, rnd):
        self.epoch += 1
        current_state, prev_alloc = self.get_current_schedule()

        # Get current reward
        current_reward = self.get_reward()

        # Store previous transition if it exists
        if (self.last_state is not None and self.last_action is not None and
                self.last_log_prob is not None and self.last_value is not None):
            reward_diff = current_reward - self.last_reward
            self.agent.store_transition(
                self.last_state, self.last_action, reward_diff,
                self.last_value, self.last_log_prob
            )

        # Get action from TRPO agent
        if rnd and self.training and randint(0, 100) < 30:
            # Random exploration
            decision = self.RandomPlacement(containerIDs)
            # Set dummy values for storage
            action = randint(0, self.hosts - 1)
            log_prob = np.log(1.0 / self.hosts)
            value = 0.0
        else:
            # Use TRPO policy to get action for EACH container
            decision = []
            actions_taken = []
            log_probs_taken = []
            values_taken = []

            for cid in containerIDs:
                # Find the container to check its current host
                container = None
                for c in self.env.containerlist:
                    if c and c.id == cid:
                        container = c
                        break

                # Get a separate action for each container
                action_i, log_prob_i, value_i = self.agent.select_action(current_state.unsqueeze(0))
                actions_taken.append(action_i)
                log_probs_taken.append(log_prob_i)
                values_taken.append(value_i)

                if container:
                    current_host = container.getHostID()
                    # Always assign unassigned containers (-1), or migrate if different
                    if current_host == -1 or current_host != action_i:
                        decision.append((cid, action_i))
                        print(f"DEBUG: TRPO assigning container {cid} from host {current_host} to host {action_i}")
                else:
                    # Container not found, assign to TRPO action as fallback
                    decision.append((cid, action_i))
                    print(f"DEBUG: Container {cid} not found, assigning to host {action_i}")

            # Store average action/log_prob/value for this batch
            if actions_taken:
                action = int(np.mean(actions_taken))
                log_prob = np.mean(log_probs_taken)
                value = np.mean(values_taken)
            else:
                # No containers to place, set dummy values
                action = 0
                log_prob = 0.0
                value = 0.0

        # Update TRPO agent if we have enough experience
        if self.training and len(self.agent.buffer.states) >= 64:
            loss = self.agent.update()
            if loss is not None:
                self.accuracy_list.append(loss)
                print(f"TRPO Loss: {loss:.4f}")

        # Store current state for next iteration
        self.last_state = current_state
        self.last_action = action
        self.last_log_prob = log_prob
        self.last_value = value
        self.last_reward = current_reward

        # Save model periodically
        if self.training and self.epoch % 10 == 0:
            save_model(self.agent.policy, self.agent.optimizer, self.epoch, self.accuracy_list, self.data_type)
            plot_accuracies(self.accuracy_list)

            # Also save experience buffer
            try:
                with open(self.buffer_path, "wb") as handle:
                    buffer_data = {
                        'epoch': self.epoch,
                        'buffer_size': len(self.agent.buffer.states),
                        'last_rewards': self.agent.buffer.rewards[-10:] if self.agent.buffer.rewards else [],
                        'total_containers_placed': getattr(self, 'total_containers_placed', 0)
                    }
                    pickle.dump(buffer_data, handle)
                    print(f"DEBUG: Saved buffer data at epoch {self.epoch}")
            except Exception as e:
                print(f"Could not save buffer: {e}")

        # Always save on first few runs for debugging
        if self.epoch <= 5:
            try:
                save_model(self.agent.policy, self.agent.optimizer, self.epoch, self.accuracy_list, self.data_type)
                print(f"DEBUG: Saved initial model at epoch {self.epoch}")
            except Exception as e:
                print(f"Could not save initial model: {e}")

        return decision


    def RandomPlacement(self, containerIDs):
        # Random placement for exploration
        decision = []
        for cid in containerIDs:
            host_id = randint(0, self.hosts - 1)
            decision.append((cid, host_id))
        return decision

    def selection(self):
        return []

    def placement(self, containerIDs):
        if not containerIDs:
            return []

        print(f"DEBUG: TRPO placing containers {containerIDs}")

        # Always use TRPO for placement decisions
        decision = self.run_TRPO(containerIDs, self.training and randint(0, 100) < 20)

        # SAFETY CHECK: Ensure all unassigned containers get assigned
        assigned_containers = set(cid for cid, _ in decision)
        for cid in containerIDs:
            # Find the container object
            container = None
            for c in self.env.containerlist:
                if c and c.id == cid:
                    container = c
                    break

            # If container is unassigned and not in decision list, add it
            if container and container.getHostID() == -1 and cid not in assigned_containers:
                # Assign to host 0 as emergency fallback
                emergency_host = 0
                decision.append((cid, emergency_host))
                print(f"DEBUG: EMERGENCY - Assigning unassigned container {cid} to host {emergency_host}")

        print(f"DEBUG: Final TRPO placement decision: {decision}")
        return decision