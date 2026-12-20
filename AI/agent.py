import torch
from torch.distributions import Categorical

from nn import ActorCritic


class PPOAgent:
    def __init__(self, observation_size, action_count, config):
        self.model = ActorCritic(observation_size, action_count, config["hidden_size"])
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config["learning_rate"])
        self.config = config

    def distribution(self, states, masks):
        logits, values = self.model(states)
        if not torch.isfinite(logits).all() or not torch.isfinite(values).all():
            raise ValueError("PPO model produced non-finite output")
        if not masks.any(dim=-1).all():
            raise ValueError("PPO action mask has no legal action")
        return Categorical(logits=logits.masked_fill(~masks, torch.finfo(logits.dtype).min)), values

    @torch.no_grad()
    def decide(self, state, mask):
        policy, value = self.distribution(
            torch.tensor(state, dtype=torch.float32), torch.tensor(mask, dtype=torch.bool)
        )
        action = policy.sample()
        return action.item(), policy.log_prob(action).item(), value.item()

    @torch.no_grad()
    def value(self, state):
        _, value = self.model(torch.tensor(state, dtype=torch.float32))
        return value.item()

    def train(self, memory):
        cfg = self.config
        gae = torch.tensor(memory.advantages(cfg["gamma"], cfg["gae_lambda"]))
        state, mask, action, log_prob, old_value, *_ = zip(*memory.samples)
        states = torch.tensor(state, dtype=torch.float32)
        masks = torch.tensor(mask, dtype=torch.bool)
        actions = torch.tensor(action)
        old_log_probs = torch.tensor(log_prob)
        returns = gae + torch.tensor(old_value)
        if not all(torch.isfinite(t).all() for t in (states, old_log_probs, returns, gae)):
            raise ValueError("PPO rollout contains non-finite observations or targets")
        advantages = (gae - gae.mean()) / (gae.std(unbiased=False) + 1e-8)
        for _ in range(cfg["epochs"]):
            for idx in torch.randperm(len(memory)).split(cfg["batch_size"]):
                distribution, values = self.distribution(states[idx], masks[idx])
                ratio = (distribution.log_prob(actions[idx]) - old_log_probs[idx]).clamp(-20, 20).exp()
                bounded = ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])
                policy_loss = -torch.minimum(ratio * advantages[idx], bounded * advantages[idx]).mean()
                value_loss = (returns[idx] - values).square().mean()
                loss = (policy_loss + cfg["value_weight"] * value_loss
                        - cfg["entropy_weight"] * distribution.entropy().mean())
                if not torch.isfinite(loss):
                    raise ValueError("PPO loss is non-finite")
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
                self.optimizer.step()
        memory.clear()
