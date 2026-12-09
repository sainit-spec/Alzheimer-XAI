
import torch
import torch.nn as nn
from torchvision.models import swin_t, Swin_T_Weights


class SwinTransformerBranch(nn.Module):

    def __init__(self, pretrained=False):
        super().__init__()

        weights = (
            Swin_T_Weights.DEFAULT
            if pretrained
            else None
        )

        # Load Swin Transformer Tiny
        self.backbone = swin_t(weights=weights)

        # Remove the original classification head
        self.backbone.head = nn.Identity()

        # Swin Transformer Tiny feature dimension
        self.feature_dim = 768

    def forward(self, x):
        features = self.backbone(x)
        return features


if __name__ == "__main__":

    model = SwinTransformerBranch(pretrained=False)

    # Test with dummy MRI images
    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Feature dimension:", model.feature_dim)
