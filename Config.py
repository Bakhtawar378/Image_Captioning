import os
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import GPT2Tokenizer
from torchvision import transforms
from PIL import Image # Import PIL here

from model import NegotiationBasedEnsemble
from dataloader import CocoDataModule
from encoder import Encoder
from decoder import TransformerDecoderAgent, LSTMAttentionAgent, ConvSeq2SeqAgent


# ============================================
# Configuration
# ============================================

class Config:
    # Dataset paths
    dataset_path = "/root/.cache/kagglehub/datasets/awsaf49/coco-2017-dataset/versions/2/coco2017"
    # dataset_path = "/kaggle/input/coco-2017-dataset/coco2017"

    # Model hyperparameters
    hidden_dim = 768  # Standard hidden size
    feature_dim = 256  # Visual encoder output
    max_seq_len = 40

    # GPT-2 vocab size (standard)
    vocab_size = 50257

    # Training hyperparameters - OPTIMIZED FOR MEMORY
    batch_size = 32  # Physical batch size
    accumulate_grad_batches = 4  # Effective batch = 32 * 4 = 128
    num_workers = 2
    learning_rate = 5e-5  # Adjusted for cooperative training
    max_epochs = 35
    warmup_epochs = 1

    # Loss weights for cooperative training
    lambda_ce = 1.25          # Individual decoder CE loss  //0.5 //0.3
    lambda_fusion = 0.1   # Fused prediction loss    //0.5  //0.3
    lambda_diversity = 0.05  # Diversity regularization   //0.1  //0.2


    # Communication settings
    communication_enabled = False  # Enable inter-decoder communication (not used in PhasedTrainingEnsemble)

    # Hidden dimensions for each decoder (can be different)
    hidden_dims = {
        'd1': 768,  # Transformer decoder
        'd2': 768,  # ConvSeq decoder
        'd3': 768   # LSTM decoder
    }

    # Memory optimization flags
    gradient_checkpointing = True  # Enable if decoders support it
    pin_memory = True

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================
# Setup Tokenizer
# ============================================

def setup_tokenizer():
    """Initialize and configure GPT-2 tokenizer"""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    actual_vocab = len(tokenizer)
    print(f"  Tokenizer vocab size: {actual_vocab}")
    assert actual_vocab == 50257, f"Expected vocab 50257, got {actual_vocab}"

    return tokenizer


# ============================================
# Setup Encoder
# ============================================

def setup_encoder(config):
    """Initialize visual encoder"""
    # Assuming VisualEncoder class is defined elsewhere (e.g., in a previous cell)
    # from your_encoder_module import VisualEncoder # Make sure to import or define it

    encoder = VisualEncoder(
        backbone='openai/clip-vit-large-patch14',
        feature_dim=config.feature_dim,
        num_heads=8,
        num_transformer_layers=3,
        ffn_dim=1024
    )

    return encoder


# ============================================
# Setup Decoders
# ============================================

def setup_decoders(config, tokenizer):
    """Initialize three diverse decoder architectures"""
    # Assuming decoder classes are defined elsewhere (e.g., in a previous cell)
    # from your_decoder_module import TransformerDecoderAgent, LSTMAttentionAgent, ConvSeq2SeqAgent # Import or define

    print("\n  Creating decoder agents...")

    # Note: The order here matches the d1, d2, d3 in PhasedTrainingEnsemble arguments in setup_model
    decoder_d1 = TransformerDecoderAgent(
        vocab_size=vocab_size,
        hidden_size=config.hidden_dims['d1'],
        num_layers=6,
        num_heads=12,
        dropout=0.1
    )
    decoder_d2 = ConvSeq2SeqAgent(
        vocab_size=config.vocab_size, # Use config.vocab_size for consistency
        hidden_size=config.hidden_dims['d2'],
        num_layers=8,
        dropout=0.1
    )


    decoder_d3 = LSTMAttentionAgent(
        vocab_size=vocab_size,
        hidden_size=config.hidden_dims['d3'],
        num_layers=4,
        dropout=0.1
    )

    d1_params = sum(p.numel() for p in decoder_d1.parameters())
    print(f"    D1 (Transformer): {d1_params:,} parameters")

    d2_params = sum(p.numel() for p in decoder_d2.parameters())
    print(f"    D2 (ConvSeq): {d2_params:,} parameters")

    d3_params = sum(p.numel() for p in decoder_d3.parameters())
    print(f"    D3 (LSTM): {d3_params:,} parameters")

    return decoder_d1, decoder_d2, decoder_d3


# ============================================
# Setup Data Module
# ============================================

def setup_data_module(config, tokenizer):
    """Initialize COCO data module"""
    # Assuming CocoDataModule is defined elsewhere (e.g., in a previous cell)
    # from your_data_module import CocoDataModule # Import or define

    data_module = CocoDataModule(
        dataset_path=config.dataset_path,
        tokenizer=tokenizer,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        max_len=config.max_seq_len
    )

    # Override transform with the correct image size for CLIP
    data_module.transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Resize to 224x224 for CLIP
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return data_module


# ============================================
# Setup Model
# ============================================

def setup_model(encoder, tokenizer, config):
    """Initialize cooperative ensemble model"""
    # Assuming CooperativeEnsembleModel is defined elsewhere (e.g., in a previous cell)
    # from your_model_module import CooperativeEnsembleModel # Import or define

    print("\n  Setting up decoders...")
    d1_decoder, d2_decoder, d3_decoder = setup_decoders(config, tokenizer)

    print("\n  Creating cooperative ensemble...")

    # Create cooperative model with new architecture
    model = NegotiationBasedEnsemble(
    encoder=encoder,
    tokenizer=tokenizer,
    d1_decoder=d1_decoder,
    d2_decoder=d2_decoder,
    d3_decoder=d3_decoder,
    communication_enabled=False,
     )



    return model


# ============================================
# Setup Callbacks
# ============================================

def setup_callbacks(config):
    """Setup training callbacks"""
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/",
        filename="cooperative-caption-{epoch:02d}-{val_loss:.2f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,

        save_last=True,
        save_weights_only=False  # Save full model
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=5,  # Increased patience for cooperative training

        mode="min"
    )

    return [checkpoint_callback, early_stop_callback]


# ============================================
# Setup Logger
# ============================================

def setup_logger():
    """Setup TensorBoard logger"""
    logger = TensorBoardLogger(
        save_dir="logs/",
        name="cooperative_ensemble",
        version=None
    )
    return logger


# ============================================
# Print Model Summary
# ============================================

def print_model_summary(model):
    """Print detailed model information"""
    print("\n" + "=" * 70)
    print("Model Architecture Summary")
    print("=" * 70)

    # Count parameters per component
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    d1_params = sum(p.numel() for p in model.d1_decoder.parameters())
    d2_params = sum(p.numel() for p in model.d2_decoder.parameters())
    d3_params = sum(p.numel() for p in model.d3_decoder.parameters())

    # PhasedTrainingEnsemble does not have a 'communication' module, set to 0
    comm_params = 0

    fusion_params = sum(p.numel() for p in model.fusion.parameters())

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nComponent Parameters:")
    print(f"  Visual Encoder:        {encoder_params:>12,}")
    # Corrected decoder labels to match setup_decoders
    print(f"  Decoder D1 (Transformer):{d1_params:>12,}")
    print(f"  Decoder D2 (ConvSeq):    {d2_params:>12,}")
    print(f"  Decoder D3 (LSTM):     {d3_params:>12,}")
    # No separate communication module in PhasedTrainingEnsemble
    # print(f"  Communication Module:  {comm_params:>12,}")
    print(f"  Fusion Module:         {fusion_params:>12,}")
    print(f"  {'-' * 40}")
    print(f"  Total:                 {total_params:>12,}")
    print(f"  Trainable:             {trainable_params:>12,}")

    print(f"\nArchitecture:")
    print(f"  Hidden dimensions: {model.hidden_dims}")
    print(f"  Vocab size: {model.vocab_size}")
    # Updated for PhasedTrainingEnsemble
    # print(f"  Training Phase 1 Epochs: {model.phase1_epochs}")
    # print(f"  Total Epochs: {config.total_epochs}")
    # print(f"  Fusion Warmup Epochs: {model.fusion_warmup_epochs}")

    # print(f"\nLoss Configuration (Phase 1):")
    # print(f"  CE weight:        {model.phase1_lambda_ce}")
    # print(f"  Agreement weight: {model.phase1_lambda_agreement}")
    # print(f"  Diversity weight: {model.phase1_lambda_diversity}")

    # print(f"\nLoss Configuration (Phase 2):")
    # print(f"  CE weight:        {model.phase2_lambda_ce}")
    # print(f"  Fusion weight:    {model.phase2_lambda_fusion}")
    # print(f"  Agreement weight: {model.phase2_lambda_agreement}")
    # print(f"  Diversity weight: {model.phase2_lambda_diversity}")
    # print("=" * 70 + "\n")


# ============================================
# Main Training Function
# ============================================

def main():
    """Main training pipeline - MEMORY OPTIMIZED"""
    print("=" * 70)
    print("Multi-Agent Cooperative Caption Generation")
    print("=" * 70)

    config = Config()
    print(f"\nConfiguration:")
    print(f"  Device: {config.device}")
    print(f"  Physical batch size: {config.batch_size}")
    print(f"  Accumulation steps: {config.accumulate_grad_batches}")
    print(f"  Effective batch size: {config.batch_size * config.accumulate_grad_batches}")
    print(f"  Seq length: {config.max_seq_len}")
    print(f"  Max epochs: {config.max_epochs}")
    print(f"  Learning rate: {config.learning_rate}")
    # Removed communication_enabled print as it's not in PhasedTrainingEnsemble
    # print(f"  Communication: {'Enabled' if config.communication_enabled else 'Disabled'}")

    # Setup tokenizer
    print("\n[1/5] Setting up tokenizer...")
    tokenizer = setup_tokenizer()
    print(f"✓ Tokenizer ready")

    # Setup encoder
    print("\n[2/5] Setting up visual encoder...")
    encoder = setup_encoder(config)
    encoder_params = sum(p.numel() for p in encoder.parameters())
    print(f"✓ Visual encoder ready")
    print(f"  Parameters: {encoder_params:,}")

    # Setup data module
    print("\n[3/5] Setting up data module...")
    data_module = setup_data_module(config, tokenizer)
    print(f"✓ Data module ready")

    # Setup model
    print("\n[4/5] Setting up cooperative model...")
    model = setup_model(encoder, tokenizer, config)
    print(f"✓ Model ready")

    # Print detailed summary
    print_model_summary(model)

    # Setup callbacks and logger
    print("\n[5/5] Setting up callbacks and logger...")
    callbacks = setup_callbacks(config)
    logger = setup_logger()
    print("✓ Callbacks and logger ready")

    # Initialize trainer - OPTIMIZED
    print("\n" + "=" * 70)
    print("Initializing Trainer...")
    print("=" * 70)

    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator='gpu',
        devices=1,
        precision='16-mixed',  # Mixed precision for memory efficiency
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        accumulate_grad_batches=config.accumulate_grad_batches,
        callbacks=callbacks,
        logger=logger,
        # Memory optimization strategies
        enable_checkpointing=True,
        deterministic=False,  # Faster training
        benchmark=True,  # cudnn benchmark for speed
        # Validation
        val_check_interval=1.0,  # Validate after each epoch
        check_val_every_n_epoch=1,
    )

    print("\nTrainer Configuration:")
    print(f"  Accelerator: GPU")
    print(f"  Precision: 16-mixed")
    print(f"  Physical batch: {config.batch_size}")
    print(f"  Gradient accumulation: {config.accumulate_grad_batches} steps")
    print(f"  Effective batch size: {config.batch_size * config.accumulate_grad_batches}")
    print(f"  Gradient clipping: 1.0")
    print(f"  Max epochs: {config.max_epochs}")

    # Start training
    print("\n" + "=" * 70)
    print("Starting Training...")
    print("=" * 70 + "\n")

    try:
        trainer.fit(model, datamodule=data_module)

        print("\n" + "=" * 70)
        print("✓ Training completed successfully!")
        print("=" * 70)

        if trainer.checkpoint_callback:
            print(f"\nBest model saved at: {trainer.checkpoint_callback.best_model_path}")
            print(f"Best validation loss: {trainer.checkpoint_callback.best_model_score:.4f}")

    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
        print("Saving current state...")
        if trainer.checkpoint_callback:
            trainer.save_checkpoint("checkpoints/interrupted.ckpt")
            print("✓ Checkpoint saved to checkpoints/interrupted.ckpt")
    except Exception as e:
        print(f"\n\n✗ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise


# ============================================
# Inference Function
# ============================================

def run_inference(checkpoint_path, image_paths, max_length=50):
    """
    Run inference on images using trained model

    Args:
        checkpoint_path: Path to model checkpoint
        image_paths: List of image file paths
        max_length: Maximum caption length
    """

    print("=" * 70)
    print("Running Inference")
    print("=" * 70)

    # Load model
    print("\nLoading model...")
    # Ensure PhasedTrainingEnsemble is used here for inference as well
    config = Config()
    tokenizer = setup_tokenizer()
    encoder = setup_encoder(config)
    decoder_d1, decoder_d2, decoder_d3 = setup_decoders(config, tokenizer)

    model = NegotiationBasedEnsemble(
        encoder=encoder,
        tokenizer=tokenizer,
        d1_decoder=decoder_d1,
        d2_decoder=decoder_d2,
        d3_decoder=decoder_d3,
        hidden_dims=config.hidden_dims
    )

    model.eval()
    model = model.to('cuda' if torch.cuda.is_available() else 'cpu')
    print("✓ Model loaded")

    # Setup transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # The rest of the inference function will need to be implemented depending on how you wish to provide images for inference.
    print("Inference function requires further implementation for image loading and caption generation.")

