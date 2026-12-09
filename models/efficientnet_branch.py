
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class EfficientNetBranch(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            EfficientNet_B0_Weights.DEFAULT
            if pretrained
            else None
        )

        # Load EfficientNet-B0
        self.backbone = efficientnet_b0(weights=weights)

        # Extract features instead of ImageNet predictions
        self.backbone.classifier = nn.Identity()

        # EfficientNet-B0 feature dimension
        self.feature_dim = 1280

    def forward(self, x):
        features = self.backbone(x)
        return features


if __name__ == "__main__":

    model = EfficientNetBranch(pretrained=False)

    # Test using a dummy MRI batch
    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Feature dimension:", model.feature_dim)
