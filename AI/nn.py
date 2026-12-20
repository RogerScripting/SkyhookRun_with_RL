from torch import nn

class ActorCritic(nn.Module):
    def __init__(self, observation_size, action_count, hidden_size):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, states):
        features = self.features(states)
        return self.actor(features), self.critic(features).squeeze(-1)
