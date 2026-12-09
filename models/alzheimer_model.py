
import torch
import torch.nn as nn

from models.efficientnet_branch import EfficientNetBranch
from models.swin_branch import SwinTransformerBranch
from models.attention_fusion import AttentionFusion


class AlzheimerDetectionModel(nn.Module):

    def __init__(self, num_classes=3, pretrained=False):
        super().__init__()

        # CNN branch
        self.cnn_branch = EfficientNetBranch(
            pretrained=pretrained
        )

        # Transformer branch
        self.swin_branch = SwinTransformerBranch(
            pretrained=pretrained
        )

        # Attention-based feature fusion
        self.fusion = AttentionFusion(
            cnn_dim=1280,
            swin_dim=768,
            fusion_dim=512
        )

        # Three-class classification head
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        # Extract CNN features
        cnn_features = self.cnn_branch(x)

        # Extract Swin Transformer features
        swin_features = self.swin_branch(x)

        # Fuse both feature representations
        fused_features, attention_weights = self.fusion(
            cnn_features,
            swin_features
        )

        # Predict class logits
        logits = self.classifier(fused_features)

        return logits, attention_weights


if __name__ == "__main__":

    model = AlzheimerDetectionModel(
        num_classes=3,
        pretrained=False
    )

    model.eval()

    # Dummy MRI batch
    dummy_input = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        logits, attention_weights = model(dummy_input)

    probabilities = torch.softmax(logits, dim=1)
    predictions = torch.argmax(probabilities, dim=1)

    print("Input shape:", dummy_input.shape)
    print("Logits shape:", logits.shape)
    print("Probabilities shape:", probabilities.shape)
    print("Predictions:", predictions)
    print("Attention weights:", attention_weights.squeeze(-1))

    print("\nClass mapping:")
    print("0 = CN")
    print("1 = MCI")
    print("2 = AD")
