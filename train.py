# training file for DQN-based database repair agent
# This script sets up the environment, initializes the DQN model, and runs the training loop.
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from dqn_agent import DQNetwork
from db_env import DBRepairEnv
from collections import deque
import random

# Hyperparameters
EPISODES = 100
GAMMA = 0.9
LR = 0.001
EPSILON_START = 1.0
EPSILON_MIN = 0.1
EPSILON_DECAY = 0.995
BATCH_SIZE = 32
MEMORY_SIZE = 1000

# Initialization of  environment
env = DBRepairEnv()
state_dim = env.state_dim
action_dim = len(env.action_space)

# Initialization of DQN and optimizer
model = DQNetwork(input_dim=state_dim, output_dim=action_dim)
optimizer = optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

# Experience replay memory
memory = deque(maxlen=MEMORY_SIZE)

# Epsilon for exploration
epsilon = EPSILON_START

# Training loop
for episode in range(EPISODES):
    state = env.reset()
    state = torch.FloatTensor(state).unsqueeze(0)

    total_reward = 0
    done = False

    while not done:
        if np.random.rand() < epsilon:
            action = np.random.randint(action_dim)
        else:
            with torch.no_grad():
                q_values = model(state)
                action = torch.argmax(q_values).item()

        next_state, reward, done = env.step(action)
        total_reward += reward

        if next_state is not None:
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
        else:
            next_state_tensor = torch.zeros_like(state)

        # Store transition
        memory.append((state, action, reward, next_state_tensor, done))

        state = next_state_tensor

        # Learn from memory if enough samples
        if len(memory) >= BATCH_SIZE:
            batch = random.sample(memory, BATCH_SIZE)
            states, actions, rewards, next_states, dones = zip(*batch)

            states = torch.cat(states)
            next_states = torch.cat(next_states)
            actions = torch.LongTensor(actions).unsqueeze(1)
            rewards = torch.FloatTensor(rewards).unsqueeze(1)
            dones = torch.BoolTensor(dones).unsqueeze(1)

            # Compute target Q values
            q_values = model(states).gather(1, actions)
            with torch.no_grad():
                max_next_q = model(next_states).max(1)[0].unsqueeze(1)
                target_q = rewards + (1 - dones.float()) * GAMMA * max_next_q

            loss = loss_fn(q_values, target_q)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
    print(f"Episode {episode+1}/{EPISODES} | Total Reward: {total_reward} | Epsilon: {epsilon:.2f}")

# Save the dqn model
torch.save(model.state_dict(), "trained_dqn.pth")


