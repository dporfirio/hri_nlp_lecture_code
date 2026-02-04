"""
Bayesian Inference for Robot Joke-Telling

A robot tells jokes to a person. The person laughs 25% of the time (ground truth, unknown).
We use Bayesian inference with a Beta-Binomial conjugate prior to estimate the laugh probability.

We perform 10 rounds of observations and update our belief using the Beta distribution.
Each round, we plot the posterior distribution's PDF.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

# Ground truth probability that the person will laugh
TRUE_LAUGH_PROBABILITY = 0.25

# Bayesian setup: Beta-Binomial conjugate prior
# Start with Beta(1, 1) which is a uniform prior (no prior belief)
alpha = 1  # successes (laughs)
beta_param = 1  # failures (no laughs)

NUM_ROUNDS = 11

print("=" * 70)
print("Bayesian Inference: Robot Joke-Telling")
print("=" * 70)
print(f"Ground truth: Person laughs {TRUE_LAUGH_PROBABILITY * 100}% of the time")
print(f"Prior: Beta({alpha}, {beta_param}) [Uniform]\n")

# Create a figure with subplots for each round (12 total: 1 prior + 11 rounds)
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()

# Plot the initial prior
initial_prior = beta(alpha, beta_param)
x = np.linspace(0, 1, 1000)
y = initial_prior.pdf(x)

ax = axes[0]
ax.plot(x, y, 'b-', linewidth=2)
ax.fill_between(x, y, alpha=0.3)
ax.axvline(TRUE_LAUGH_PROBABILITY, color='r', linestyle='--', linewidth=2, label='True value')
ax.set_xlabel('Laugh Probability')
ax.set_ylabel('Density')
ax.set_title(f'Prior: Beta({alpha}, {beta_param})')
ax.legend()
ax.set_xlim([0, 1])

print(f"Prior: Beta({alpha}, {beta_param}) [Uniform]\n")

# Run 11 rounds of Bayesian inference
for round_num in range(NUM_ROUNDS):
    # Robot tells a joke
    # Observe whether the person laughs (Bernoulli trial)
    did_laugh = np.random.random() < TRUE_LAUGH_PROBABILITY
    
    if did_laugh:
        alpha += 1  # Add a success
        outcome = "LAUGHED"
    else:
        beta_param += 1  # Add a failure
        outcome = "DID NOT LAUGH"
    
    # Current posterior distribution
    posterior = beta(alpha, beta_param)
    
    # Plot the posterior PDF
    x = np.linspace(0, 1, 1000)
    y = posterior.pdf(x)
    
    ax = axes[round_num + 1]
    ax.plot(x, y, 'b-', linewidth=2)
    ax.fill_between(x, y, alpha=0.3)
    ax.axvline(TRUE_LAUGH_PROBABILITY, color='r', linestyle='--', linewidth=2, label='True value')
    ax.set_xlabel('Laugh Probability')
    ax.set_ylabel('Density')
    ax.set_title(f'Round {round_num + 1}: {outcome}\nBeta({alpha}, {beta_param})')
    ax.legend()
    ax.set_xlim([0, 1])
    
    # Print round information
    mean_estimate = alpha / (alpha + beta_param)
    print(f"Round {round_num + 1}: Person {outcome.lower()}")
    print(f"  Updated belief: Beta({alpha}, {beta_param})")
    print(f"  Mean estimate: {mean_estimate:.4f}")
    print(f"  95% Credible Interval: [{posterior.ppf(0.025):.4f}, {posterior.ppf(0.975):.4f}]\n")

plt.tight_layout()
plt.savefig('bayesian_inference.png', dpi=150)
print("=" * 70)
print("Plot saved as 'bayesian_inference.png'")
plt.show()
