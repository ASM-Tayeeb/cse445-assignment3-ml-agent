"""
CSE 445: Machine Learning - Assignment #3
Problem #1: Tabular Q-Learning in a 2x2 GridWorld
Author: ASM Tayeeb (ID: 2231942042)
"""

import numpy as np

# GridWorld Configuration
GRID_ROWS = 2
GRID_COLS = 2
START_STATE = (0, 0)
GOAL_STATE = (1, 1)
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_DELTAS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

# Hyperparameters
ALPHA = 0.1           # Learning rate
GAMMA = 0.9           # Discount factor
EPSILON_START = 1.0   # Initial exploration rate (decaying epsilon-greedy)
EPSILON_MIN = 0.1     # Minimum exploration rate
EPSILON_DECAY = 0.992 # Per-episode decay factor
EPISODES = 500
SEED = 42


def step(state, action_idx):
    """Execute one transition in the 2x2 GridWorld."""
    if state == GOAL_STATE:
        return state, 0.0, True

    action = ACTIONS[action_idx]
    dr, dc = ACTION_DELTAS[action]
    next_r = min(max(state[0] + dr, 0), GRID_ROWS - 1)
    next_c = min(max(state[1] + dc, 0), GRID_COLS - 1)
    next_state = (next_r, next_c)

    if next_state == GOAL_STATE:
        return next_state, 1.0, True
    return next_state, 0.0, False


def choose_action(q_table, state, epsilon, rng):
    """Epsilon-greedy action selection with uniform random tie-breaking."""
    if rng.random() < epsilon:
        return int(rng.integers(0, len(ACTIONS)))
    q_values = q_table[state]
    max_q = np.max(q_values)
    best_actions = np.flatnonzero(np.isclose(q_values, max_q, atol=1e-6))
    return int(rng.choice(best_actions))


def train_q_learning(
    episodes=EPISODES,
    alpha=ALPHA,
    gamma=GAMMA,
    epsilon_start=EPSILON_START,
    epsilon_min=EPSILON_MIN,
    epsilon_decay=EPSILON_DECAY,
    seed=SEED,
):
    """Train tabular Q-learning agent on the 2x2 GridWorld."""
    rng = np.random.default_rng(seed)

    # 1. Initialize Q-table with zeros for all state-action pairs
    states = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
    q_table = {s: np.zeros(len(ACTIONS), dtype=np.float64) for s in states}

    episode_steps = []
    episode_rewards = []
    q_history = {
        "(0,0)->RIGHT": [],
        "(0,0)->DOWN": [],
        "(0,1)->DOWN": [],
        "(1,0)->RIGHT": [],
    }

    epsilon = epsilon_start
    for _ in range(episodes):
        state = START_STATE
        done = False
        steps = 0
        total_reward = 0.0

        while not done:
            action_idx = choose_action(q_table, state, epsilon, rng)
            next_state, reward, done = step(state, action_idx)

            # Bellman Q-learning update
            best_next_q = 0.0 if done else np.max(q_table[next_state])
            td_target = reward + gamma * best_next_q
            td_error = td_target - q_table[state][action_idx]
            q_table[state][action_idx] += alpha * td_error

            state = next_state
            steps += 1
            total_reward += reward

        episode_steps.append(steps)
        episode_rewards.append(total_reward)
        q_history["(0,0)->RIGHT"].append(q_table[(0, 0)][3])
        q_history["(0,0)->DOWN"].append(q_table[(0, 0)][1])
        q_history["(0,1)->DOWN"].append(q_table[(0, 1)][1])
        q_history["(1,0)->RIGHT"].append(q_table[(1, 0)][3])

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return q_table, episode_steps, episode_rewards, q_history


def print_results(q_table, episode_steps, episode_rewards):
    """Print the learned Q-table, optimal policy, and training summary."""
    print("=" * 68)
    print("FINAL LEARNED Q-TABLE (2x2 GridWorld, 500 Episodes)")
    print("=" * 68)
    header = f"{'State':<16} | {'UP':>9} | {'DOWN':>9} | {'LEFT':>9} | {'RIGHT':>9}"
    print(header)
    print("-" * 68)
    for state in sorted(q_table.keys()):
        vals = q_table[state]
        tag = " (Goal)" if state == GOAL_STATE else (" (Start)" if state == START_STATE else "")
        label = f"{state}{tag}"
        print(f"{label:<16} | {vals[0]:>9.4f} | {vals[1]:>9.4f} | {vals[2]:>9.4f} | {vals[3]:>9.4f}")
    print("=" * 68)

    print("\nEXTRACTED OPTIMAL POLICY pi*(s):")
    for state in [(0, 0), (0, 1), (1, 0)]:
        max_q = np.max(q_table[state])
        best_actions = [ACTIONS[i] for i in np.flatnonzero(np.isclose(q_table[state], max_q, atol=1e-2))]
        print(f"  State {state}: pi*({state}) = {best_actions}  (V*(s) = {max_q:.4f})")

    print("\nTRAINING SUMMARY:")
    print(f"  Total Episodes          : {len(episode_steps)}")
    print(f"  Avg Steps (First 50)    : {np.mean(episode_steps[:50]):.2f}")
    print(f"  Avg Steps (Last 50)     : {np.mean(episode_steps[-50:]):.2f}")
    print(f"  Cumulative Reward (All) : {sum(episode_rewards):.1f} (1.0 per episode)")


if __name__ == "__main__":
    q_table, steps, rewards, _ = train_q_learning()
    print_results(q_table, steps, rewards)
