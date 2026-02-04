"""
Simple Q-Learning Algorithm Implementation

A basic MDP with 4 states and 2 actions per state.
States: {0, 1, 2, 3}
Actions: {0 (left), 1 (right)}
Reward: r(s, a, s') - reward for transitioning from state s to s' via action a
"""

import numpy as np

# ==================== MDP Definition ====================

# Define the MDP
NUM_STATES = 3
NUM_ACTIONS = 2

# State transition function: T(s, a) -> s'
# Stochastic MDP with 3 states and 2 actions per state.
# Transition probabilities are defined in the transition_function below.

def transition_function(state, action):
    """Returns the next state given current state and action.
    
    Uses stochastic transitions with probabilities P(s, a, s').
    """
    # Define transition probabilities: P(s, a, s')
    transitions = {
        0: {
            0: {0: 0.5, 2: 0.5},      # P(0, 0, 0) = 0.5; P(0, 0, 2) = 0.5
            1: {2: 1.0}                 # P(0, 1, 2) = 1.0
        },
        1: {
            0: {0: 0.7, 1: 0.1, 2: 0.2},  # P(1, 0, 0) = 0.7; P(1, 0, 1) = 0.1; P(1, 0, 2) = 0.2
            1: {1: 0.95, 2: 0.05}          # P(1, 1, 1) = 0.95; P(1, 1, 2) = 0.05
        },
        2: {
            0: {0: 0.4, 2: 0.6},       # P(2, 0, 0) = 0.4; P(2, 0, 2) = 0.6
            1: {0: 0.3, 1: 0.3, 2: 0.4}  # P(2, 1, 0) = 0.3; P(2, 1, 1) = 0.3; P(2, 1, 2) = 0.4
        }
    }
    
    # Sample next state from the probability distribution
    next_states = transitions[state][action]
    next_state = np.random.choice(
        list(next_states.keys()),
        p=list(next_states.values())
    )
    return next_state


def reward_function(state, action, next_state):
    """Returns the immediate reward r(s, a, s') for transition."""
    # Specific rewards for certain transitions
    if state == 1 and action == 0 and next_state == 0:
        return 5.0
    if state == 2 and action == 1 and next_state == 0:
        return -1.0
    # Default: no reward for other transitions
    return 0.0


# ==================== Q-Learning Algorithm ====================

# Hyperparameters
ALPHA = 0.1  # Learning rate
GAMMA = 0.9  # Discount factor
EPSILON = 0.1  # Exploration rate (epsilon-greedy)
MAX_ITERATIONS = 1000

# (1) Initialize Q-table: Q(s, a) = 0 for all s, a
Q = np.zeros((NUM_STATES, NUM_ACTIONS))

print("Initial Q-table:")
print(Q)
print("\n" + "="*60)

# (2) Observe the current state s0
s = 0  # Start at state 0

# (3) Loop until stopping condition
for iteration in range(MAX_ITERATIONS):
    # (4) Select action a using epsilon-greedy policy
    if np.random.random() < EPSILON:
        # Explore: random action
        a = np.random.randint(NUM_ACTIONS)
    else:
        # Exploit: best action according to Q-table
        a = np.argmax(Q[s])
    
    # Execute action and transition to next state
    # (5) Receive immediate reward r
    s_prime = transition_function(s, a)
    r = reward_function(s, a, s_prime)
    
    # (6) Observe the new state s'
    # (Already obtained above)
    
    # (7) Update the Q-table entry using Q-learning update rule:
    # Q(s,a) = Q(s,a) + alpha * [r + gamma * max_a'(Q(s',a')) - Q(s,a)]
    max_next_q = np.max(Q[s_prime])
    Q[s, a] = Q[s, a] + ALPHA * (r + GAMMA * max_next_q - Q[s, a])
    
    # Move to the next state
    s = s_prime
    
    # Print progress every 100 iterations
    if (iteration + 1) % 100 == 0:
        print(f"Iteration {iteration + 1}")
        print(Q)
        print()

print("="*60)
print("Final Q-table after training:")
print(Q)
print("\n" + "="*60)

# Print learned policy (greedy action for each state)
print("\nLearned Policy (greedy actions):")
for state in range(NUM_STATES):
    best_action = np.argmax(Q[state])
    print(f"State {state}: Action {best_action} (Q-values: {Q[state]})")
