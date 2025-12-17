import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================
# Agent A: Classic Transformer Decoder
# ============================================
class TransformerDecoderAgent(nn.Module):
    """Classic transformer decoder with multi-head self-attention"""
    def __init__(self, vocab_size=50257, hidden_size=768, num_layers=8,
                 num_heads=12, ff_dim=3072, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

        # Token + Positional embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.dropout = nn.Dropout(dropout)

        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        # Output head
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)

        # Tie weights
        self.lm_head.weight = self.token_embedding.weight

        # Config mock for compatibility
        self.config = type('Config', (), {
            'n_embd': hidden_size,
            'hidden_size': hidden_size,
            '_name_or_path': 'custom_transformer_decoder'
        })()

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def generate_square_subsequent_mask(self, sz, device):
        """Generate causal mask for autoregressive decoding (boolean version)"""
        mask = torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def forward(self, input_ids, visual_features, attention_mask=None, output_hidden_states=False, return_dict=True):
        """
        Args:
            input_ids: (B, seq_len)
            visual_features: (B, num_patches, feature_dim) - now feature_dim
            attention_mask: (B, seq_len)
            output_hidden_states: bool
            return_dict: bool

        Returns:
            Object with .logits and .hidden_states attributes
        """
        B, seq_len = input_ids.shape
        device = input_ids.device

        # Embeddings
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(B, -1)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.pos_embedding(positions)
        x = self.dropout(tok_emb + pos_emb)

        # Causal mask for autoregressive generation (boolean)
        causal_mask = self.generate_square_subsequent_mask(seq_len, device)

        # Padding mask (convert attention_mask to boolean)
        if attention_mask is not None:
            # attention_mask: 1 for valid, 0 for padding
            # transformer needs: True for positions to ignore
            key_padding_mask = (attention_mask == 0)
        else:
            key_padding_mask = None

        # Project visual features to decoder hidden size for cross-attention
        # This projection should ideally happen before passing to the decoder,
        # but for demonstration within the decoder class:
        # Assuming visual_features are already projected to the correct hidden_size before this call
        # memory = visual_features # (B, num_patches, hidden_dim)


        # Store hidden states
        hidden_states_list = []

        # Process through transformer with custom hook to capture hidden states
        if output_hidden_states:
            hidden_states_list.append(x)

        # Manual layer-by-layer processing to capture hidden states
        for i, layer in enumerate(self.transformer_decoder.layers):
            # Use visual_features as memory for cross-attention
            x = layer(
                x,
                visual_features, # Use projected visual_features as memory
                tgt_mask=causal_mask,
                tgt_key_padding_mask=key_padding_mask
            )
            if output_hidden_states:
                hidden_states_list.append(x)

        # Final norm
        x = self.norm(x)
        if output_hidden_states and len(hidden_states_list) == len(self.transformer_decoder.layers):
            hidden_states_list.append(x)

        # Output logits
        logits = self.lm_head(x)

        if return_dict:
            output = type('Output', (), {})()
            output.logits = logits
            if output_hidden_states:
                output.hidden_states = tuple(hidden_states_list)
            else:
                output.hidden_states = (x,)
            return output
        else:
            return (logits,) + ((tuple(hidden_states_list),) if output_hidden_states else (x,))


# ============================================
# Agent B: LSTM with Attention Decoder
# ============================================
class LSTMAttentionAgent(nn.Module):
    """LSTM-based decoder with better gradient flow and architecture"""
    def __init__(self, vocab_size=50257, hidden_size=768, num_layers=4, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.vocab_size = vocab_size

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

        # Add positional encoding (LSTM doesn't have built-in position info like transformers)
        self.pos_embedding = nn.Embedding(512, hidden_size)

        # LSTM layers with layer normalization after each layer
        self.lstm_layers = nn.ModuleList()
        self.lstm_norms = nn.ModuleList()

        for i in range(num_layers):
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=hidden_size,
                    hidden_size=hidden_size,
                    num_layers=1,  # Single layer per module for better control
                    dropout=0,
                    batch_first=True
                )
            )
            self.lstm_norms.append(nn.LayerNorm(hidden_size))

        # Self-attention mechanism (applied after LSTM stack)
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(hidden_size)

        # Cross-attention for visual features
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_size)

        # Feed-forward network (like in transformer)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)

        # Output head
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.token_embedding.weight

        # Config mock
        self.config = type('Config', (), {
            'n_embd': hidden_size,
            'hidden_size': hidden_size,
            '_name_or_path': 'custom_lstm_attention'
        })()

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with better defaults for LSTM"""
        for name, p in self.named_parameters():
            if 'weight_ih' in name:  # Input weights
                nn.init.xavier_uniform_(p)
            elif 'weight_hh' in name:  # Hidden weights
                nn.init.orthogonal_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
                # Initialize forget gate bias to 1 (helps learning)
                if 'bias_ih' in name or 'bias_hh' in name:
                    n = p.size(0)
                    p.data[n//4:n//2].fill_(1.0)
            elif 'weight' in name and p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids, visual_features, attention_mask=None,
                output_hidden_states=False, return_dict=True):
        """
        Args:
            input_ids: (B, seq_len)
            visual_features: (B, num_patches, hidden_dim)
            attention_mask: (B, seq_len)
            output_hidden_states: bool
            return_dict: bool
        """
        B, seq_len = input_ids.shape
        device = input_ids.device

        # Embeddings with positional encoding
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(B, -1)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.pos_embedding(positions)
        x = self.dropout(tok_emb + pos_emb)

        hidden_states_list = []
        if output_hidden_states:
            hidden_states_list.append(x)

        # LSTM layers with layer norm and residual connections
        for lstm, norm in zip(self.lstm_layers, self.lstm_norms):
            residual = x
            lstm_out, _ = lstm(x)
            # Post-norm with residual
            x = norm(residual + self.dropout(lstm_out))

            if output_hidden_states:
                hidden_states_list.append(x)

        # Self-attention with residual
        residual = x
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1
        )
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None

        self_attn_out, _ = self.self_attention(
            x, x, x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask
        )
        x = self.self_attn_norm(residual + self.dropout(self_attn_out))

        if output_hidden_states:
            hidden_states_list.append(x)

        # Cross-attention with visual features and residual
        residual = x
        cross_attn_out, _ = self.cross_attention(
            x,  # Query from text
            visual_features,  # Key & Value from visual
            visual_features
        )
        x = self.cross_attn_norm(residual + self.dropout(cross_attn_out))

        if output_hidden_states:
            hidden_states_list.append(x)

        # Feed-forward network with residual
        residual = x
        ffn_out = self.ffn(x)
        x = self.ffn_norm(residual + ffn_out)

        if output_hidden_states:
            hidden_states_list.append(x)

        # Generate logits
        logits = self.lm_head(x)

        if return_dict:
            result = type('Output', (), {})()
            result.logits = logits
            result.hidden_states = tuple(hidden_states_list) if output_hidden_states else (x,)
            return result
        else:
            return (logits,) + ((tuple(hidden_states_list),) if output_hidden_states else (output,))


# ============================================
# Agent C: Convolutional Seq2Seq Decoder
# ============================================
class ConvSeq2SeqAgent(nn.Module):
    """Convolutional sequence-to-sequence decoder"""
    def __init__(self, vocab_size=50257, hidden_size=768, num_layers=8,
                 kernel_size=5, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.kernel_size = kernel_size

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.pos_embedding = nn.Embedding(512, hidden_size)  # max 512 positions
        self.dropout = nn.Dropout(dropout)

        # Convolutional layers with GLU activation
        self.conv_layers = nn.ModuleList()
        for _ in range(num_layers):
            conv = nn.Conv1d(
                in_channels=hidden_size,
                out_channels=hidden_size * 2,  # For GLU
                kernel_size=kernel_size,
                padding=0  # We'll handle padding manually for causality
            )
            self.conv_layers.append(conv)

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(num_layers)
        ])

        # Simple attention for global context (self-attention)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        # Cross-attention for visual features
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        self.final_norm = nn.LayerNorm(hidden_size)
        self.cross_attn_norm = nn.LayerNorm(hidden_size)


        # Output head
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.token_embedding.weight

        # Config mock
        self.config = type('Config', (), {
            'n_embd': hidden_size,
            'hidden_size': hidden_size,
            '_name_or_path': 'custom_conv_seq2seq'
        })()

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids, visual_features, attention_mask=None, output_hidden_states=False, return_dict=True):
        """
        Args:
            input_ids: (B, seq_len)
            visual_features: (B, num_patches, hidden_dim) # Assuming projected
            attention_mask: (B, seq_len)
            output_hidden_states: bool
            return_dict: bool

        Returns:
            Object with .logits and .hidden_states attributes
        """
        B, seq_len = input_ids.shape
        device = input_ids.device

        # Embeddings
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(B, -1)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.pos_embedding(positions)
        x = self.dropout(tok_emb + pos_emb)

        hidden_states_list = []
        if output_hidden_states:
            hidden_states_list.append(x)

        # Convolutional layers with residual connections
        for i, (conv, norm) in enumerate(zip(self.conv_layers, self.layer_norms)):
            residual = x

            # Conv expects (B, C, L) format
            x_conv = x.transpose(1, 2)  # (B, hidden_size, seq_len)

            # Apply causal padding: pad left only
            padding = self.kernel_size - 1
            x_conv = F.pad(x_conv, (padding, 0))

            x_conv = conv(x_conv)  # (B, hidden_size*2, seq_len)
            x_conv = x_conv.transpose(1, 2)  # (B, seq_len, hidden_size*2)

            # GLU activation: split channels and apply gating
            x_a, x_b = x_conv.chunk(2, dim=-1)  # Each (B, seq_len, hidden_size)
            x = x_a * torch.sigmoid(x_b)

            # Residual and norm
            x = norm(x + residual)
            x = self.dropout(x)

            if output_hidden_states:
                hidden_states_list.append(x)

        # Apply self-attention for global context
        # Create causal mask for attention (boolean)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1
        )

        # Create key padding mask (boolean)
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None

        self_attn_out, _ = self.attention(
            x, x, x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask
        )

        # Apply cross-attention with visual features (using projected features)
        cross_attn_out, _ = self.cross_attention(
            x, # Query: from text
            visual_features, # Key & Value: from visual (projected)
            visual_features
        )

        # Combine self-attention and cross-attention
        combined_attn = self.final_norm(x + self_attn_out + cross_attn_out)


        if output_hidden_states:
            hidden_states_list.append(combined_attn)

        # Generate logits
        logits = self.lm_head(combined_attn)

        if return_dict:
            result = type('Output', (), {})()
            result.logits = logits
            if output_hidden_states:
                result.hidden_states = tuple(hidden_states_list)
            else:
                result.hidden_states = (combined_attn,)
            return result
        else:
            return (logits,) + ((tuple(hidden_states_list),) if output_hidden_states else (output,))


# ============================================
# Example usage in your combining module
# ============================================
# if __name__ == "__main__":
#     # Initialize the three agents
#     vocab_size = 50257  # GPT-2 vocab size for compatibility
#     hidden_size = 768
#     feature_dim = 256 # Assume encoder outputs 256 dim features

#     agent_a = TransformerDecoderAgent(vocab_size=vocab_size, hidden_size=hidden_size)
#     agent_b = LSTMAttentionAgent(vocab_size=vocab_size, hidden_size=hidden_size)
#     agent_c = ConvSeq2SeqAgent(vocab_size=vocab_size, hidden_size=hidden_size)

#     # Test forward pass
#     B, seq_len = 4, 32
#     num_patches = 49 # Example: 7x7 patches for 224x224 / 32 patch size
#     input_ids = torch.randint(0, vocab_size, (B, seq_len))
#     attention_mask = torch.ones(B, seq_len)
#     # Dummy visual features with feature_dim
#     visual_features = torch.randn(B, num_patches, feature_dim)

#     # Project visual features to match decoder hidden size for testing
#     visual_features_d1 = torch.nn.Linear(feature_dim, hidden_size)(visual_features)
#     visual_features_d2 = torch.nn.Linear(feature_dim, hidden_size)(visual_features)
#     visual_features_d3 = torch.nn.Linear(feature_dim, hidden_size)(visual_features)

#     print("Testing all agents with consistent mask types...")

#     # All agents should produce compatible outputs
#     outputs_a = agent_a(input_ids, visual_features_d1, attention_mask, output_hidden_states=True, return_dict=True)
#     outputs_b = agent_b(input_ids, visual_features_d2, attention_mask, output_hidden_states=True, return_dict=True)
#     outputs_c = agent_c(input_ids, visual_features_d3, attention_mask, output_hidden_states=True, return_dict=True)

#     print(f"\nAgent A (Transformer) logits: {outputs_a.logits.shape}")
#     print(f"Agent A hidden states: {len(outputs_a.hidden_states)} layers")
#     print(f"Agent A last hidden: {outputs_a.hidden_states[-1].shape}")

#     print(f"\nAgent B (LSTM) logits: {outputs_b.logits.shape}")
#     print(f"Agent B hidden states: {len(outputs_b.hidden_states)} layers")
#     print(f"Agent B last hidden: {outputs_b.hidden_states[-1].shape}")

#     print(f"\nAgent C (Conv) logits: {outputs_c.logits.shape}")
#     print(f"Agent C hidden states: {len(outputs_c.hidden_states)} layers")
#     print(f"Agent C last hidden: {outputs_c.hidden_states[-1].shape}")

#     # Check they all have the required attributes
#     print("\nCompatibility checks:")
#     for name, agent in [("A", agent_a), ("B", agent_b), ("C", agent_c)]:
#         assert hasattr(agent, 'config'), f"Agent {name} missing config"
#         assert hasattr(agent.config, 'n_embd') or hasattr(agent.config, 'hidden_size'), \
#             f"Agent {name} config missing hidden size"
#         assert hasattr(agent, 'lm_head'), f"Agent {name} missing lm_head"
#         print(f"Agent {name}: ✓ Compatible with combining module")

#     print("\n✅ All tests passed! No warnings expected.")