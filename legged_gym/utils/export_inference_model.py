import torch
from torch import nn
import os
import copy


class WorldModelInference(torch.nn.Module):
    def __init__(self, world_model):
        super().__init__()
        self.encoder = world_model.encoder
        self.dynamics = world_model.dynamics

    def forward(
        self,
        prop,
        image,
        prev_logit,
        prev_stoch,
        prev_deter,
        prev_action,
        is_first,
    ):
        prev_state = {
            "logit": prev_logit,
            "stoch": prev_stoch,
            "deter": prev_deter,
        }

        wm_obs = {
            "prop": prop,
            "image": image,
            "is_first": is_first,
        }

        embed = self.encoder(wm_obs)

        post, _ = self.dynamics.obs_step(
            prev_state,
            prev_action,
            embed,
            is_first,
            sample=False,
        )
        device = prop.device
        prev_logit = prev_logit.to(device)
        is_first = is_first.to(device)

        wm_feature = self.dynamics.get_deter_feat(post)
        wm_feature = wm_feature + prev_logit.sum() * 0 + is_first.sum() * 0

        return (
            post["logit"],
            post["stoch"],
            post["deter"],
            wm_feature,
        )



class PolicyInference(torch.nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.history_encoder = actor_critic.history_encoder
        self.wm_feature_encoder = actor_critic.wm_feature_encoder
        self.actor = actor_critic.actor
        self.privileged_dim = actor_critic.privileged_dim

    def forward(self, command, history, wm_feature):

        hist_latent = self.history_encoder(history)
        wm_latent = self.wm_feature_encoder(wm_feature)
        x = torch.cat([hist_latent, command, wm_latent], dim=-1)

        action = self.actor(x)
        return action
