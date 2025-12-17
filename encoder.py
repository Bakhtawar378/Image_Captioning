import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor

class Encoder(nn.Module):
    """CLIP ViT backbone for visual feature extraction (not frozen)"""
    def __init__(self, backbone='openai/clip-vit-base-patch32', pretrained=True, feature_dim=256):
        super().__init__()

        # Load CLIP model (frozen)
        self.clip_model = CLIPModel.from_pretrained(backbone)
        self.preprocess = CLIPProcessor.from_pretrained(backbone)

        # Freeze CLIP entirely
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.clip_model.eval()

        # Get the actual visual feature dimension from the vision model
        # This is the hidden size of the visual encoder (not text model)
        self.clip_feature_dim = self.clip_model.vision_model.config.hidden_size
        self.feature_dim = feature_dim

        # Projection layer to standardize feature dimensions
        self.proj = nn.Linear(self.clip_feature_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, images):
        """
        Args:
            images: (B, 3, H, W) - images should be in [0, 1] range or [-1, 1]
        Returns:
            features: (B, num_patches, feature_dim)
        """
        with torch.no_grad():
            # Get pixel values and pass through the visual encoder
            pixel_values = images
            visual_output = self.clip_model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True
            )

            # Extract patch embeddings (excluding the class token)
            # The last hidden state contains the sequence of patch embeddings and class token
            patch_embeddings = visual_output.last_hidden_state[:, 1:, :]  # (B, num_patches, hidden_size)

        # Project to feature_dim
        feat = self.proj(patch_embeddings)  # (B, num_patches, feature_dim)
        feat = self.norm(feat)

        return feat


class SharedTransformerEncoder(nn.Module):
    """Shared transformer to process visual features into a common representation"""
    def __init__(self, feature_dim=256, num_heads=8, num_layers=3, ffn_dim=1024):
        super().__init__()
        self.feature_dim = feature_dim

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            batch_first=True,
            activation='gelu'
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, features, attention_mask=None):
        """
        Args:
            features: (B, num_patches, feature_dim)
            attention_mask: Optional mask for padding
        Returns:
            shared_repr: (B, num_patches, feature_dim)
        """
        shared_repr = self.transformer_encoder(features)
        return shared_repr


class VisualEncoder(nn.Module):
    """Complete visual encoding pipeline with frozen CLIP ViT"""
    def __init__(self, backbone='openai/clip-vit-base-patch32', feature_dim=256,
                 num_heads=8, num_transformer_layers=3, ffn_dim=1024):
        super().__init__()

        self.encoder = Encoder(
            backbone=backbone,
            pretrained=True,
            feature_dim=feature_dim
        )

        self.shared_transformer = SharedTransformerEncoder(
            feature_dim=feature_dim,
            num_heads=num_heads,
            num_layers=num_transformer_layers,
            ffn_dim=ffn_dim
        )

        self.feature_dim = feature_dim

    def forward(self, images):
        """
        Args:
            images: (B, 3, H, W) - Batch of images
        Returns:
            shared_repr: (B, num_patches, feature_dim)
        """
        # Step 1: Extract CLIP ViT features (frozen)
        features = self.encoder(images)  # (B, num_patches, feature_dim)

        # Step 2: Process through shared transformer
        shared_repr = self.shared_transformer(features)  # (B, num_patches, feature_dim)

        return shared_repr


# # Example usage
# if __name__ == "__main__":
#     # Create encoder with CLIP ViT-B/32
#     encoder = VisualEncoder(
#         backbone='openai/clip-vit-base-patch32',
#         feature_dim=256,
#         num_heads=8,
#         num_transformer_layers=3,
#         ffn_dim=1024
#     )

#     # Dummy input - images should be (B, 3, 224, 224) in range [0, 1] or [-1, 1]
#     batch_size = 4
#     images = torch.randn(batch_size, 3, 224, 224)

#     # Forward pass
#     shared_repr = encoder(images)

#     print(f"Input shape: {images.shape}")
#     print(f"Shared representation shape: {shared_repr.shape}")
#     print(f"Feature dimension: {encoder.feature_dim}")