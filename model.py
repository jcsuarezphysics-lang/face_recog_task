import torch.nn.functional as F
import torch
import torch.nn as nn
from torchvision import transforms as T
from torchvision.models import resnet18


class FaceHead(nn.Module):
    def __init__(self, feat_dim: int, num_classes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, scale=64.0, labels=None, margin=0.5):
        # features: (B, feat_dim), already L2-normalized
        # labels: (B,)
        W = F.normalize(self.weight, dim=1)  # (num_classes, feat_dim)
        logits = F.linear(features, W)  # cosine similarity [-1, 1]

        if labels is None:
            return logits * scale  # inference

        # ArcFace: a margin is added to the target logit.
        # The idea is to make it more difficult to correctly predict the target class.
        # The result is better clustering of the data.
        theta = torch.acos(logits.clamp(-1 + 1e-7, 1 - 1e-7))  # [0, pi]
        target_logits = torch.cos(theta + margin)  # [-1, 1]

        one_hot = F.one_hot(labels, num_classes=W.shape[0]).float()
        logits_arc = logits * (1 - one_hot) + target_logits * one_hot

        return logits_arc * scale


class FaceRecognitionResnet18(nn.Module):
    def __init__(self, nclasses: int, feat_dim: int = 2048) -> None:
        super().__init__()

        self.body = resnet18(num_classes=feat_dim)
        self.head = FaceHead(feat_dim=feat_dim, num_classes=nclasses)

    def forward(
        self,
        x: torch.Tensor,
        scale: float = 32.0,
        labels: torch.LongTensor = None,
        margin: float = 0.2,
    ) -> torch.Tensor:
        x = self.body(x)
        x = F.normalize(x, dim=1)
        x = self.head(features=x, scale=scale, labels=labels, margin=margin)
        return x
