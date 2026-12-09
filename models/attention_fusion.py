
import torch
import torch.nn as nn


class AttentionFusion(nn.Module):

    def __init__(self, cnn_dim=1280, swin_dim=768, fusion_dim=512):
        super().__init__()

        # Project both branches into the same feature dimension
        self.cnn_projection = nn.Linear(cnn_dim, fusion_dim)
        self.swin_projection = nn.Linear(swin_dim, fusion_dim)

        # Calculate attention scores for both branches
        self.attention = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.softmax = nn.Softmax(dim=1)

        self.output_dim = fusion_dim

    def forward(self, cnn_features, swin_features):

        # Project features
        cnn_features = self.cnn_projection(cnn_features)
        swin_features = self.swin_projection(swin_features)

        # Stack both feature representations
        combined = torch.stack(
            [cnn_features, swin_features],
            dim=1
        )

        # Calculate attention scores
        attention_scores = self.attention(combined)

        # Normalize attention weights
        attention_weights = self.softmax(attention_scores)

        # Weighted feature fusion
        fused_features = torch.sum(
            combined * attention_weights,
            dim=1
        )

        return fused_features, attention_weights


if __name__ == "__main__":

    fusion = AttentionFusion()

    # Simulated branch outputs
    cnn_features = torch.randn(2, 1280)
    swin_features = torch.randn(2, 768)

    fused, weights = fusion(cnn_features, swin_features)

    print("CNN features:", cnn_features.shape)
    print("Swin features:", swin_features.shape)
    print("Fused features:", fused.shape)
    print("Attention weights:", weights.shape)
    print("Attention values:", weights.squeeze(-1))
