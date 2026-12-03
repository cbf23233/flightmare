"""PPO policy for the zero-error Flightmare hover observation."""

import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class HoverCenteredPolicy(ActorCriticPolicy):
    """Set the action mean to zero at the nominal hover state."""

    def _get_action_dist_from_latent(self, latent_pi):
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            raise TypeError("HoverCenteredPolicy requires a diagonal Gaussian policy.")

        # HoverErrorEnv gives a flat float observation. The default
        # FlattenExtractor therefore maps a zero observation to zero features.
        zero_features = latent_pi.new_zeros((1, self.features_dim))
        hover_latent = self.mlp_extractor.forward_actor(zero_features)

        # The action head is affine, so its bias cancels in f(s) - f(0).
        mean_actions = torch.nn.functional.linear(
            latent_pi - hover_latent, self.action_net.weight
        )
        return self.action_dist.proba_distribution(mean_actions, self.log_std)
