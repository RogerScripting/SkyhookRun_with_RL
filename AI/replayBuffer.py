class ReplayBuffer:
    """PPO rollout memory. A batch is used for one update and then cleared."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.samples = []

    def add(self, state, mask, action, log_prob, value, reward,
            next_value, terminated, truncated):
        self.samples.append((state, mask, action, log_prob, value, reward,
                             next_value, terminated, truncated))

    def advantages(self, gamma, gae_lambda):
        advantages = [0.0] * len(self.samples)
        carry = 0.0
        for i in reversed(range(len(self.samples))):
            _, _, _, _, value, reward, next_value, terminated, truncated = self.samples[i]
            delta = reward + gamma * next_value * (not terminated) - value
            carry = delta + gamma * gae_lambda * carry * (not (terminated or truncated))
            advantages[i] = carry
        return advantages

    def __len__(self):
        return len(self.samples)
