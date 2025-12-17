import os
import json
import random
from PIL import Image
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import GPT2Tokenizer
import torch

class CocoDataset(Dataset):
    def __init__(self, img_dir, ann_file, tokenizer, transform=None, max_len=40):
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_len = max_len

        with open(ann_file, 'r') as f:
            ann = json.load(f)

        # Build image_id -> list of captions
        self.img2caps = {}
        for a in ann['annotations']:
            img_id = a['image_id']
            caption = a['caption']
            self.img2caps.setdefault(img_id, []).append(caption)

        # List of image files
        self.images = {img['id']: img['file_name'] for img in ann['images']}
        self.img_ids = list(self.images.keys())

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_path = os.path.join(self.img_dir, self.images[img_id])

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new("RGB", (640, 640))

        if self.transform:
            image = self.transform(image)

        # Randomly select one caption
        caption = random.choice(self.img2caps[img_id])

        # ============================================
        # FIX: MANUALLY ADD BOS AND EOS TOKENS
        # ============================================
        # Tokenize the caption WITHOUT special tokens first
        tokens = self.tokenizer.encode(caption, add_special_tokens=False)

        # Manually add BOS at start and EOS at end
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]

        # Truncate if too long (accounting for BOS and EOS)
        if len(tokens) > self.max_len:
            # Keep BOS, truncate middle, keep EOS
            tokens = tokens[:self.max_len-1] + [self.tokenizer.eos_token_id]

        # Pad to max_len
        attention_mask = [1] * len(tokens)
        while len(tokens) < self.max_len:
            tokens.append(self.tokenizer.pad_token_id)
            attention_mask.append(0)

        tokens = torch.tensor(tokens, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        return image, tokens, attention_mask


class CocoDataModule(pl.LightningDataModule):
    def __init__(self, dataset_path, tokenizer, batch_size=8, num_workers=4, max_len=40):
        super().__init__()
        self.dataset_path = dataset_path
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_len = max_len

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    def setup(self, stage=None):
        self.train_dataset = CocoDataset(
            os.path.join(self.dataset_path, 'train2017'),
            os.path.join(self.dataset_path, 'annotations/captions_train2017.json'),
            self.tokenizer,
            self.transform,
            self.max_len
        )
        self.val_dataset = CocoDataset(
            os.path.join(self.dataset_path, 'val2017'),
            os.path.join(self.dataset_path, 'annotations/captions_val2017.json'),
            self.tokenizer,
            self.transform,
            self.max_len
        )

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
                         num_workers=self.num_workers, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False,
                         num_workers=self.num_workers, pin_memory=True)


# ============================================
# VERIFICATION SCRIPT
# ============================================
def verify_tokenization(tokenizer, caption="A dog playing in the park"):
    """Verify that tokenization is working correctly"""
    print(f"\n{'='*60}")
    print(f"TOKENIZATION VERIFICATION")
    print(f"{'='*60}")

    print(f"\nOriginal caption: '{caption}'")
    print(f"\nTokenizer special tokens:")
    print(f"  BOS token: '{tokenizer.bos_token}' (ID: {tokenizer.bos_token_id})")
    print(f"  EOS token: '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
    print(f"  PAD token: '{tokenizer.pad_token}' (ID: {tokenizer.pad_token_id})")

    # Simulate what the dataset does
    tokens = tokenizer.encode(caption, add_special_tokens=False)
    tokens_with_special = [tokenizer.bos_token_id] + tokens + [tokenizer.eos_token_id]

    print(f"\n1. Caption tokens (no special): {tokens[:10]}...")
    print(f"   Decoded: '{tokenizer.decode(tokens)}'")

    print(f"\n2. With BOS and EOS: {tokens_with_special[:10]}...")
    print(f"   Decoded: '{tokenizer.decode(tokens_with_special)}'")

    # With padding
    max_len = 40
    padded_tokens = tokens_with_special.copy()
    while len(padded_tokens) < max_len:
        padded_tokens.append(tokenizer.pad_token_id)

    print(f"\n3. With padding (max_len={max_len}):")
    print(f"   First 10 tokens: {padded_tokens[:10]}")
    print(f"   Last 5 tokens: {padded_tokens[-5:]}")
    print(f"   Decoded (skip_special_tokens=False): '{tokenizer.decode(padded_tokens[:len(tokens_with_special)])}'")
    print(f"   Decoded (skip_special_tokens=True): '{tokenizer.decode(padded_tokens[:len(tokens_with_special)], skip_special_tokens=True)}'")

    print(f"\n4. What model sees during training:")
    print(f"   input_ids[0] = {padded_tokens[0]} (should be BOS = {tokenizer.bos_token_id}) ✓" if padded_tokens[0] == tokenizer.bos_token_id else f"   ✗ ERROR: First token is not BOS!")
    print(f"   input_ids[1] = {padded_tokens[1]} (first real token) = '{tokenizer.decode([padded_tokens[1]])}'")
    print(f"   input_ids[-1] (before padding) = {tokens_with_special[-1]} (should be EOS = {tokenizer.eos_token_id}) ✓" if tokens_with_special[-1] == tokenizer.eos_token_id else f"   ✗ ERROR: Last token is not EOS!")

    print(f"\n5. What model predicts during training:")
    print(f"   At position 0 (after seeing BOS), predict: {padded_tokens[1]} = '{tokenizer.decode([padded_tokens[1]])}'")
    print(f"   At position 1, predict: {padded_tokens[2]} = '{tokenizer.decode([padded_tokens[2]])}'")
    print(f"   ...")

    print(f"\n6. What happens during inference:")
    print(f"   Start with: [{tokenizer.bos_token_id}] (BOS)")
    print(f"   Model should predict: {padded_tokens[1]} = '{tokenizer.decode([padded_tokens[1]])}' ← This is what it learned!")

    print(f"\n{'='*60}\n")


# # ============================================
# # USAGE EXAMPLE
# # ============================================
# if __name__ == "__main__":
#     from transformers import GPT2Tokenizer

#     # Initialize tokenizer
#     tokenizer = GPT2Tokenizer.from_pretrained('gpt2')

#     # GPT2 doesn't have BOS/EOS/PAD by default, so add them
#     if tokenizer.pad_token is None:
#         tokenizer.add_special_tokens({'pad_token': '[PAD]'})
#     if tokenizer.bos_token is None:
#         tokenizer.add_special_tokens({'bos_token': '<|startoftext|>'})
#     if tokenizer.eos_token is None:
#         tokenizer.add_special_tokens({'eos_token': '<|endoftext|>'})

#     # Verify tokenization
#     verify_tokenization(tokenizer)

#     # Test with the dataset
#     print("\nTesting dataset with a sample caption:")
#     test_caption = "A dog playing in the park"
#     tokens = tokenizer.encode(test_caption, add_special_tokens=False)
#     tokens = [tokenizer.bos_token_id] + tokens + [tokenizer.eos_token_id]
#     print(f"Tokens: {tokens}")
#     print(f"Decoded: '{tokenizer.decode(tokens, skip_special_tokens=False)}'")