import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from random import sample, randint, choice
from os import path, mkdir
import pickle
from copy import deepcopy

from .Scheduler import Scheduler
from .utils import save_model, load_model, plot_accuracies


class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)


class CriticNetwork(nn.Module):
    def __init__(self, state_dim):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class WorkflowEmbeddingNetwork(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super(WorkflowEmbeddingNetwork, self).__init__()
        self.fc = nn.Linear(input_dim, embed_dim)

    def forward(self, job_features):
        return F.relu(self.fc(job_features))


class IntrinsicRewardNetwork(nn.Module):
    def __init__(self, state_dim):
        super(IntrinsicRewardNetwork, self).__init__()
        self.fc = nn.Linear(state_dim, 1)

    def forward(self, state):
        return torch.tanh(self.fc(state))


class IRWSScheduler(Scheduler):
    def __init__(self, data_type, training=True):
        super().__init__()
        self.training = training
        self.data_type = data_type

        # Calculate proper state_dim based on environment setup
        # This will be adjusted in get_current_schedule once env is available
        self.state_dim = 8  # Initial value, will be updated
        self.action_dim = 8  # Initial value, will be updated

        self.actor = None
        self.critic = None
        self.intrinsic_net = None
        self.embedding_net = None
        self.optimizer = None

        self.epoch = 0
        self.accuracy_list = []
        self.buffer = []
        self.last_schedule = None
        self.networks_initialized = False

        directory = 'scheduler/A2C/dataset/'
        self.buffer_path = directory + 'buffer_irws.pkl'
        if not path.exists(directory): mkdir(directory)
        if path.exists(self.buffer_path):
            try:
                with open(self.buffer_path, "rb") as handle:
                    self.buffer = pickle.load(handle)
            except:
                self.buffer = []

    def initialize_networks(self):
        """Initialize networks with correct dimensions once we know the environment"""
        # Calculate true state dimension based on environment
        host_count = len(self.env.hostlist)
        container_count = len(self.env.containerlist)

        # State includes CPU usage for each host and container, plus allocation matrix
        if '_' in self.data_type:
            # If using container CPU metrics
            input_feature_count = host_count + container_count
        else:
            input_feature_count = host_count

        # Add allocation matrix features (one-hot encoded container placements)
        input_feature_count += container_count * host_count

        # Set dimensions
        self.state_dim = input_feature_count
        self.action_dim = host_count  # Each container can be placed on any host

        # Initialize networks with correct dimensions
        self.actor = ActorNetwork(self.state_dim, self.action_dim)
        self.critic = CriticNetwork(self.state_dim)
        self.intrinsic_net = IntrinsicRewardNetwork(self.state_dim)
        self.embedding_net = WorkflowEmbeddingNetwork(self.state_dim, self.state_dim)

        # Initialize optimizer
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) +
            list(self.critic.parameters()) +
            list(self.intrinsic_net.parameters()) +
            list(self.embedding_net.parameters()), lr=1e-4)

        self.model = self.actor  # For compatibility
        self.networks_initialized = True

    def get_current_schedule(self):
        # Make sure networks are initialized with proper dimensions
        if not self.networks_initialized:
            self.initialize_networks()

        # Get CPU usage for each host
        cpu = [host.getCPU() / 100 for host in self.env.hostlist]
        cpu = np.array([cpu]).transpose()

        # Add container CPU metrics if needed
        if '_' in self.data_type:
            cpuC = [(c.getApparentIPS() / 6000 if c else 0) for c in self.env.containerlist]
            cpuC = np.array([cpuC]).transpose()
            cpu = np.concatenate((cpu, cpuC), axis=1)

        # Create allocation matrix (one-hot encoded container placements)
        alloc = [];
        prev_alloc = {}
        for i, c in enumerate(self.env.containerlist):
            oneHot = [0] * len(self.env.hostlist)
            if c:
                host_id = c.getHostID()
                prev_alloc[i] = host_id
                if host_id != -1:
                    oneHot[host_id] = 1
                else:
                    # If no host assigned, pick a random one and record it
                    default_host = np.random.randint(0, len(self.env.hostlist))
                    oneHot[default_host] = 1
                    prev_alloc[i] = default_host
            else:
                default_host = np.random.randint(0, len(self.env.hostlist))
                oneHot[default_host] = 1
                prev_alloc[i] = default_host
            alloc.append(oneHot)

        # Flatten allocation matrix and concatenate with CPU metrics
        alloc_flat = np.array(alloc).flatten()
        alloc_flat = alloc_flat.reshape(-1, 1)
        cpu_flat = cpu.flatten().reshape(-1, 1)

        # Combine all features into one state vector
        state_matrix = np.concatenate((cpu_flat, alloc_flat), axis=0)
        state = torch.tensor(state_matrix.T, dtype=torch.float)  # Shape: [1, state_dim]

        return state, prev_alloc

    def get_last_value(self):
        if not self.env.stats.metrics:
            return 0.5  # Default value if no metrics available

        energy = self.env.stats.metrics[-1]['energytotalinterval']

        # Handle case with insufficient history
        if len(self.env.stats.metrics) < 2:
            return 0.5

        all_energies = [e['energytotalinterval'] for e in
                        self.env.stats.metrics[-min(20, len(self.env.stats.metrics)):]]

        # Safely get min and max with fallbacks
        min_e = min(all_energies) if all_energies else 0
        max_e = max(all_energies) if all_energies else 1

        # Prevent division by zero
        if max_e - min_e < 0.1:
            energy_normalized = 0.5
        else:
            energy_normalized = (energy - min_e) / (0.1 + max_e - min_e)

        if '_' in self.data_type:
            latency = self.env.stats.metrics[-1]['avgresponsetime']
            all_latencies = [e['avgresponsetime'] for e in
                             self.env.stats.metrics[-min(20, len(self.env.stats.metrics)):]]
            max_lat = max(all_latencies) if all_latencies else 1
            # Prevent division by zero
            latency_normalized = (latency) / (0.1 + max_lat) if max_lat > 0 else 0.5
            return 0.5 * energy_normalized + 0.5 * latency_normalized

        return energy_normalized

    def run_DRL(self, containerIDs, rnd):
        self.epoch += 1

        # Get current state and previous allocations
        state, prev_alloc = self.get_current_schedule()

        # Ensure all containers in containerIDs have a host assignment in prev_alloc
        host_count = len(self.env.hostlist)
        for cid in containerIDs:
            if cid not in prev_alloc:
                prev_alloc[cid] = np.random.randint(0, host_count)

        # Get reward from last state if available
        value_t = self.get_last_value() if self.last_schedule is not None else 0.5
        schedule_t = self.last_schedule if self.last_schedule is not None else state

        # Detach state to prevent backward pass issues
        # Create a copy with detached computation graph for embedding
        state_for_embed = state.clone().detach()

        try:
            state_embedded = self.embedding_net(state_for_embed)
            probs = self.actor(state_embedded)

            # Get actions for all containers
            action_indices = torch.argmax(probs, dim=1)

            # Calculate value, rewards - use detached copies to prevent double backward
            with torch.no_grad():  # Prevent gradient computation for inference
                value = self.critic(state_embedded).mean()
                reward_ext = torch.tensor(value_t)
                reward_int = self.intrinsic_net(state_for_embed).mean()
                reward_total = reward_ext + reward_int
        except Exception as e:
            print(f"Warning: Error in network forward pass: {e}")
            # Fall back to random placement
            action_indices = torch.tensor([randint(0, host_count - 1) for _ in range(len(self.env.containerlist))])
            reward_total = torch.tensor(0.5)

        # Store detached versions in buffer
        try:
            self.buffer.append((
                schedule_t.clone().detach(),  # Detach computation graph
                action_indices.clone().detach(),  # Detach computation graph
                reward_total.clone().detach() if isinstance(reward_total, torch.Tensor) else torch.tensor(reward_total),
                state.clone().detach()  # Detach computation graph
            ))

            if len(self.buffer) > 50:
                self.buffer = self.buffer[-50:]
        except Exception as e:
            print(f"Warning: Error storing in buffer: {e}")
            # Clear buffer to prevent future errors
            self.buffer = []

        # Training step
        if self.training and self.buffer:
            try:
                for _ in range(3):
                    # Sample from buffer and compute gradients for each batch separately
                    batch = sample(self.buffer, min(len(self.buffer), 10))
                    for s0, a, r, s1 in batch:
                        # Create fresh computation graphs for each iteration
                        self.optimizer.zero_grad()  # Clear previous gradients

                        # Forward passes - create new computation graphs
                        s0_embed = self.embedding_net(s0)
                        s1_embed = self.embedding_net(s1)

                        v0 = self.critic(s0_embed).mean()

                        # Detach s1 values to prevent backprop through target network
                        with torch.no_grad():
                            v1 = self.critic(s1_embed).mean()

                        advantage = r + 0.99 * v1 - v0
                        critic_loss = advantage.pow(2)

                        probs = self.actor(s0_embed)
                        # Handle different batch shapes
                        if len(probs.shape) > 1 and len(a.shape) > 0:
                            # Make sure action indices are properly shaped for gather operation
                            action_indices = a.view(-1, 1) if len(a.shape) == 1 else a.reshape(-1, 1)
                            log_prob = torch.log(probs.gather(1,
                                                              action_indices).squeeze() + 1e-10)  # Add small constant to prevent log(0)
                        else:
                            # Handle single sample case
                            log_prob = torch.log(probs[a] + 1e-10)  # Add small constant to prevent log(0)

                        actor_loss = -(log_prob * advantage.detach())
                        loss = actor_loss + critic_loss

                        # Backward pass with separate computation graph for each sample
                        loss.backward()
                        self.optimizer.step()

                        # Record loss values
                        self.accuracy_list.append((loss.item(), critic_loss.item(), actor_loss.item()))
            except Exception as e:
                print(f"Warning: Error during training: {e}")

        # Make placement decisions
        decision = []
        if rnd:
            # Random placement
            decision = [(cid, randint(0, host_count - 1)) for cid in containerIDs]
        else:
            # Make decisions based on model output
            for cid in containerIDs:
                try:
                    if cid < len(action_indices):
                        new_host = action_indices[cid].item() % host_count
                    else:
                        # Fallback if container ID is out of range
                        new_host = randint(0, host_count - 1)

                    # Always add a decision for containers that are being scheduled
                    decision.append((cid, new_host))
                except Exception as e:
                    print(f"Warning: Error making decision for container {cid}: {e}")
                    # Fallback to random placement
                    decision.append((cid, randint(0, host_count - 1)))

        # Store last schedule for next iteration
        self.last_schedule = state.clone().detach()  # Store detached version

        # Save model and metrics periodically
        if self.training and self.epoch % 10 == 0:
            try:
                save_model(self.actor, self.optimizer, self.epoch, self.accuracy_list)
                with open(self.buffer_path, "wb") as handle:
                    pickle.dump(self.buffer, handle)
                plot_accuracies(self.accuracy_list)
            except Exception as e:
                print(f"Warning: Error saving model or metrics: {e}")

        # Always return decisions for all containers in containerIDs
        return decision

    def selection(self):
        return []

    def placement(self, containerIDs):
        # Ensure we have valid container IDs
        valid_containerIDs = [cid for cid in containerIDs if cid < len(self.env.containerlist)]

        if not valid_containerIDs:
            # If no valid containers, return empty decision
            return []

        # Make sure all containers have a valid host assignment
        # First, detect unassigned containers
        unassigned_containers = []
        for cid in valid_containerIDs:
            container = self.env.containerlist[cid]
            if container and container.getHostID() == -1:
                unassigned_containers.append(cid)

        # Run DRL for all containers (includes both placement and migration decisions)
        decision = self.run_DRL(valid_containerIDs, self.training and randint(0, 100) < 30)

        # Make sure we have a decision for every unassigned container
        host_count = len(self.env.hostlist)
        for cid in unassigned_containers:
            # Check if this container already has a decision
            if not any(d[0] == cid for d in decision):
                # If not, add a random placement decision
                decision.append((cid, randint(0, host_count - 1)))

        return decision

    def RandomPlacement(self, containerIDs):
        """Helper method to generate random placement decisions"""
        host_count = len(self.env.hostlist)
        return [(cid, randint(0, host_count - 1)) for cid in containerIDs]