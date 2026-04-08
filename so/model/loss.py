#!/usr/bin/env python

import torch
import dgl
import torch.nn as nn
from torch.distributions import Normal, kl_divergence


def kl_div(mu, var):
    return kl_divergence(Normal(mu, var.sqrt()),
                         Normal(torch.zeros_like(mu), torch.ones_like(var))).sum(dim=1).mean()


def binary_cross_entropy(recon_x, x):
    return -torch.sum(x * torch.log(recon_x + 1e-8) + (1 - x) * torch.log(1 - recon_x + 1e-8), dim=-1)


class AutomaticWeightedLoss(nn.Module):
    """automatically weighted multi-task loss

    Params：
        num: int，the number of loss
        x: multi-task loss
    Examples：
        loss1=1
        loss2=2
        awl = AutomaticWeightedLoss(2)
        loss_sum = awl(loss1, loss2)
    """

    def __init__(self, num=2):
        super(AutomaticWeightedLoss, self).__init__()
        params = torch.ones(num, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, *x):
        loss_sum = 0
        for i, loss in enumerate(x):
            loss_sum += 0.5 / (self.params[i] ** 2) * loss + torch.log(1 + self.params[i] ** 2)
        return loss_sum


def graph_rl(block, z, device):
    # 1. positive
    # ======================
    pos_src, pos_dst = block.edges()
    pos_src = pos_src.to(device)
    pos_dst = pos_dst.to(device)
    # remove self-loop
    mask = pos_src != pos_dst
    pos_src = pos_src[mask]
    pos_dst = pos_dst[mask]
    if pos_src.numel() == 0:
        struct_loss = torch.tensor(0.0, device=device)
        return struct_loss
    else:
        k = len(pos_src)
        neg_src, neg_dst = dgl.sampling.global_uniform_negative_sampling(block, k)
        neg_src = neg_src.to(device)
        neg_dst = neg_dst.to(device)
        # 3. loss
        pos_logits = torch.sum(z[pos_src] * z[pos_dst], dim=1)
        neg_logits = torch.sum(z[neg_src] * z[neg_dst], dim=1)
        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
        struct_loss = torch.nn.BCEWithLogitsLoss()(logits, labels)
        return struct_loss

if __name__ == '__main__':
    awl = AutomaticWeightedLoss(2)
    print(awl.parameters())
