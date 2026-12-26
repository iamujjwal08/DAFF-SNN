import torch
from balancing.focal_loss import BinaryFocalLoss


def build_loss(plan, gamma: float):
    if plan.loss == "focal":
        return BinaryFocalLoss(plan.alpha, gamma)
    return torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(plan.pos_weight))
