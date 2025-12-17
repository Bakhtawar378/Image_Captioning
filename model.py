import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

# ============================================
# GUIDED COMMUNICATION (UNCHANGED)
# ============================================
class GuidedCommunication(nn.Module):
    """
    Transformer guides LSTM and ConvSeq during communication.
    Configurable communication patterns for ablation studies.
    """
    def __init__(self, hidden_dims, num_heads=8, dropout=0.1,
                 guidance_strength=0.2,
                 allow_lateral=True,
                 allow_feedback=False):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.guidance_strength = guidance_strength
        self.allow_lateral = allow_lateral
        self.allow_feedback = allow_feedback

        # DOWNWARD GUIDANCE (Leader → Followers)
        self.guidance_proj_d2 = nn.Linear(hidden_dims['d1'], hidden_dims['d2'])
        self.guidance_attn_d2 = nn.MultiheadAttention(
            embed_dim=hidden_dims['d2'],
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )

        self.guidance_proj_d3 = nn.Linear(hidden_dims['d1'], hidden_dims['d3'])
        self.guidance_attn_d3 = nn.MultiheadAttention(
            embed_dim=hidden_dims['d3'],
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )

        # LATERAL COMMUNICATION (Follower ↔ Follower)
        if allow_lateral:
            self.lateral_proj_d2_to_d3 = nn.Linear(hidden_dims['d2'], hidden_dims['d3'])
            self.lateral_proj_d3_to_d2 = nn.Linear(hidden_dims['d3'], hidden_dims['d2'])

            self.lateral_attn_d2 = nn.MultiheadAttention(
                embed_dim=hidden_dims['d2'],
                num_heads=num_heads,
                batch_first=True,
                dropout=dropout
            )

            self.lateral_attn_d3 = nn.MultiheadAttention(
                embed_dim=hidden_dims['d3'],
                num_heads=num_heads,
                batch_first=True,
                dropout=dropout
            )

            self.lateral_gate_d2 = nn.Sequential(
                nn.Linear(hidden_dims['d2'] * 2, hidden_dims['d2']),
                nn.Sigmoid()
            )

            self.lateral_gate_d3 = nn.Sequential(
                nn.Linear(hidden_dims['d3'] * 2, hidden_dims['d3']),
                nn.Sigmoid()
            )

            self.lateral_scale_d2 = nn.Parameter(torch.tensor(0.3))
            self.lateral_scale_d3 = nn.Parameter(torch.tensor(0.3))

        # UPWARD FEEDBACK (Followers → Leader)
        if allow_feedback:
            self.feedback_proj_d2_to_d1 = nn.Linear(hidden_dims['d2'], hidden_dims['d1'])
            self.feedback_proj_d3_to_d1 = nn.Linear(hidden_dims['d3'], hidden_dims['d1'])
            self.feedback_attn_d1 = nn.MultiheadAttention(
                embed_dim=hidden_dims['d1'],
                num_heads=num_heads,
                batch_first=True,
                dropout=dropout
            )
            self.feedback_gate = nn.Sequential(
                nn.Linear(hidden_dims['d1'] * 2, hidden_dims['d1']),
                nn.Sigmoid()
            )
            self.feedback_scale = nn.Parameter(torch.tensor(0.1))

        # GUIDANCE GATES
        self.guidance_gate_d2 = nn.Sequential(
            nn.Linear(hidden_dims['d2'] * 2, hidden_dims['d2']),
            nn.LayerNorm(hidden_dims['d2']),
            nn.Sigmoid()
        )

        self.guidance_gate_d3 = nn.Sequential(
            nn.Linear(hidden_dims['d3'] * 2, hidden_dims['d3']),
            nn.LayerNorm(hidden_dims['d3']),
            nn.Sigmoid()
        )

        # NORMALIZATION
        self.norm_d1 = nn.LayerNorm(hidden_dims['d1'])
        self.norm_d2 = nn.LayerNorm(hidden_dims['d2'])
        self.norm_d3 = nn.LayerNorm(hidden_dims['d3'])

        self.guidance_scale_d2 = nn.Parameter(torch.tensor(guidance_strength))
        self.guidance_scale_d3 = nn.Parameter(torch.tensor(guidance_strength))

        self.dropout = nn.Dropout(dropout)

    def forward(self, h_d1, h_d2, h_d3):
        # PHASE 1: LEADER GUIDANCE
        h_d1_for_d2 = self.guidance_proj_d2(h_d1)
        h_d1_for_d3 = self.guidance_proj_d3(h_d1)

        guidance_d2, attn_guidance_d2 = self.guidance_attn_d2(
            h_d2, h_d1_for_d2, h_d1_for_d2
        )
        guidance_d2 = self.dropout(guidance_d2)

        guidance_d3, attn_guidance_d3 = self.guidance_attn_d3(
            h_d3, h_d1_for_d3, h_d1_for_d3
        )
        guidance_d3 = self.dropout(guidance_d3)

        # PHASE 2: LATERAL COMMUNICATION
        lateral_d2 = None
        lateral_d3 = None
        attn_lateral_d2 = None
        attn_lateral_d3 = None

        if self.allow_lateral:
            h_d2_for_d3 = self.lateral_proj_d2_to_d3(h_d2)
            h_d3_for_d2 = self.lateral_proj_d3_to_d2(h_d3)

            lateral_d2, attn_lateral_d2 = self.lateral_attn_d2(h_d2, h_d3_for_d2, h_d3_for_d2)
            lateral_d2 = self.dropout(lateral_d2)

            lateral_d3, attn_lateral_d3 = self.lateral_attn_d3(h_d3, h_d2_for_d3, h_d2_for_d3)
            lateral_d3 = self.dropout(lateral_d3)

        # PHASE 3: GATED INTEGRATION
        guidance_gate_d2 = self.guidance_gate_d2(torch.cat([h_d2, guidance_d2], dim=-1))
        h_d2_new = h_d2 + self.guidance_scale_d2 * guidance_gate_d2 * guidance_d2

        if self.allow_lateral and lateral_d2 is not None:
            lateral_gate_d2 = self.lateral_gate_d2(torch.cat([h_d2, lateral_d2], dim=-1))
            h_d2_new = h_d2_new + self.lateral_scale_d2 * lateral_gate_d2 * lateral_d2

        guidance_gate_d3 = self.guidance_gate_d3(torch.cat([h_d3, guidance_d3], dim=-1))
        h_d3_new = h_d3 + self.guidance_scale_d3 * guidance_gate_d3 * guidance_d3

        if self.allow_lateral and lateral_d3 is not None:
            lateral_gate_d3 = self.lateral_gate_d3(torch.cat([h_d3, lateral_d3], dim=-1))
            h_d3_new = h_d3_new + self.lateral_scale_d3 * lateral_gate_d3 * lateral_d3

        # PHASE 4: OPTIONAL FEEDBACK
        h_d1_new = h_d1
        attn_feedback = None

        if self.allow_feedback:
            h_d2_for_d1 = self.feedback_proj_d2_to_d1(h_d2_new)
            h_d3_for_d1 = self.feedback_proj_d3_to_d1(h_d3_new)

            followers_feedback = torch.cat([h_d2_for_d1, h_d3_for_d1], dim=1)

            feedback, attn_feedback = self.feedback_attn_d1(
                h_d1, followers_feedback, followers_feedback
            )
            feedback = self.dropout(feedback)

            feedback_gate = self.feedback_gate(torch.cat([h_d1, feedback], dim=-1))
            h_d1_new = h_d1 + self.feedback_scale * feedback_gate * feedback

        # NORMALIZATION
        h_d1_final = self.norm_d1(h_d1_new)
        h_d2_final = self.norm_d2(h_d2_new)
        h_d3_final = self.norm_d3(h_d3_new)

        attn_weights = {
            'guidance_d2': attn_guidance_d2,
            'guidance_d3': attn_guidance_d3,
        }

        if self.allow_lateral:
            attn_weights['lateral_d2'] = attn_lateral_d2
            attn_weights['lateral_d3'] = attn_lateral_d3

        if self.allow_feedback:
            attn_weights['feedback_d1'] = attn_feedback

        return h_d1_final, h_d2_final, h_d3_final, attn_weights


# ============================================
# ATTENTION FUSION (Inspired by pLSTM-A)
# ============================================
class AttentionFusion(nn.Module):
    """
    Attention-based fusion where decoders jointly guide attention weights.

    Inspired by pLSTM-A: Each decoder's hidden state influences which other
    decoders to attend to, creating a dynamic, context-aware fusion.

    Key differences from DiversityAwareFusion:
    - Uses cross-attention between decoders instead of diversity metrics
    - Leader (d1) guides fusion attention, followers (d2, d3) provide context
    - More robust when one decoder underperforms (won't zero out completely)
    """
    def __init__(self, vocab_size, hidden_dims, num_heads=4, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dims = hidden_dims

        # Project all hidden states to common dimension for fusion attention
        fusion_dim = 512
        self.proj_d1 = nn.Linear(hidden_dims['d1'], fusion_dim)
        self.proj_d2 = nn.Linear(hidden_dims['d2'], fusion_dim)
        self.proj_d3 = nn.Linear(hidden_dims['d3'], fusion_dim)

        # ========================================
        # JOINT ATTENTION MECHANISM
        # Leader (d1) acts as query, followers (d2, d3) as keys/values
        # ========================================
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )

        # Additional context from followers influences attention
        self.context_combiner = nn.Sequential(
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # ========================================
        # FUSION WEIGHT PREDICTOR
        # Outputs attention weights for combining logits
        # ========================================
        self.weight_predictor = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # 3 fusion weights
        )

        # Adaptive temperature for fusion
        self.temperature = nn.Parameter(torch.ones(1))

        # Minimum weight to prevent complete zeroing
        self.min_weight = 0.05

    def forward(self, logits_list, hidden_states_list):
        """
        Args:
            logits_list: [logits_d1, logits_d2, logits_d3], each (B, seq_len, vocab)
            hidden_states_list: [h_d1, h_d2, h_d3], each (B, seq_len, hidden)
        Returns:
            fused_logits: (B, seq_len, vocab)
            weights: (B, seq_len, 3)
        """
        h_d1, h_d2, h_d3 = hidden_states_list
        B, seq_len, _ = h_d1.shape

        # Project to common fusion dimension
        h_d1_proj = self.proj_d1(h_d1)  # (B, seq_len, fusion_dim)
        h_d2_proj = self.proj_d2(h_d2)
        h_d3_proj = self.proj_d3(h_d3)

        # ========================================
        # JOINT ATTENTION: Leader queries followers
        # Similar to pLSTM-A where attribute LSTM guides visual attention
        # ========================================

        # Stack followers as key-value pairs
        followers_kv = torch.stack([h_d2_proj, h_d3_proj], dim=2)  # (B, seq_len, 2, fusion_dim)
        followers_kv = followers_kv.reshape(B, seq_len * 2, -1)  # (B, seq_len*2, fusion_dim)

        # Leader attends to followers
        attended_context, attention_weights = self.fusion_attention(
            h_d1_proj,      # Query: leader's understanding
            followers_kv,   # Key/Value: followers' representations
            followers_kv
        )  # attended_context: (B, seq_len, fusion_dim)

        # ========================================
        # COMBINE ALL CONTEXTS
        # Joint representation from all decoders
        # ========================================
        combined_context = self.context_combiner(
            torch.cat([h_d1_proj, h_d2_proj, h_d3_proj], dim=-1)
        )  # (B, seq_len, fusion_dim)

        # Add attended context (residual connection)
        fusion_features = combined_context + attended_context

        # ========================================
        # PREDICT FUSION WEIGHTS
        # ========================================
        raw_weights = self.weight_predictor(fusion_features)  # (B, seq_len, 3)

        # Apply temperature and softmax
        weights = F.softmax(raw_weights / self.temperature, dim=-1)

        # ========================================
        # ENSURE MINIMUM WEIGHT (Prevents complete zeroing)
        # Critical for robustness when one decoder underperforms
        # ========================================
        weights = weights * (1 - 3 * self.min_weight) + self.min_weight

        # ========================================
        # FUSE LOGITS
        # ========================================
        logits_stack = torch.stack(logits_list, dim=-1)  # (B, seq_len, vocab, 3)
        fused_logits = (logits_stack * weights.unsqueeze(-2)).sum(dim=-1)

        return fused_logits, weights


# ============================================
# AGREEMENT REGULARIZATION (UNCHANGED)
# ============================================
def agreement_loss(hidden_states_list, target_similarity=0.3):
    """
    Encourage moderate agreement between decoders.
    """
    h1, h2, h3 = hidden_states_list

    cos_12 = F.cosine_similarity(h1, h2, dim=-1).mean()
    cos_13 = F.cosine_similarity(h1, h3, dim=-1).mean()
    cos_23 = F.cosine_similarity(h2, h3, dim=-1).mean()

    avg_similarity = (cos_12 + cos_13 + cos_23) / 3.0
    agreement_loss = (avg_similarity - target_similarity) ** 2

    return agreement_loss


# ============================================
# UPDATED MODEL WITH ATTENTION FUSION
# ============================================
class NegotiationBasedEnsemble(pl.LightningModule):
    """Ensemble with guided communication and attention-based fusion"""
    def __init__(
        self,
        encoder,
        tokenizer,
        d1_decoder,
        d2_decoder,
        d3_decoder,
        hidden_dims={'d1': 768, 'd2': 768, 'd3': 768},
        lr=5e-5,
        communication_enabled=True,
        guidance_strength=0.7,
        allow_lateral=False,
        allow_feedback=False,
        warmup_epochs=3,
        guidance_warmup_start=0.3
    ):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.lr = lr
        self.vocab_size = len(tokenizer)
        self.hidden_dims = hidden_dims
        self.communication_enabled = communication_enabled
        self.warmup_epochs = warmup_epochs
        self.guidance_warmup_start = guidance_warmup_start
        self.target_guidance_strength = guidance_strength

        self.save_hyperparameters(ignore=[
            'encoder', 'tokenizer',
            'd1_decoder', 'd2_decoder', 'd3_decoder'
        ])

        if communication_enabled:
            self.save_hyperparameters({
                'communication_type': 'guided',
                'fusion_type': 'attention',
                'allow_lateral': allow_lateral,
                'allow_feedback': allow_feedback,
                'guidance_strength': guidance_strength,
                'guidance_warmup_start': guidance_warmup_start
            })

        # Decoders
        self.d1_decoder = d1_decoder
        self.d2_decoder = d2_decoder
        self.d3_decoder = d3_decoder

        # Visual projections
        self.visual_proj_d1 = nn.Linear(encoder.feature_dim, hidden_dims['d1'])
        self.visual_proj_d2 = nn.Linear(encoder.feature_dim, hidden_dims['d2'])
        self.visual_proj_d3 = nn.Linear(encoder.feature_dim, hidden_dims['d3'])

        # Guided communication
        if communication_enabled:
            self.communication = GuidedCommunication(
                hidden_dims=hidden_dims,
                num_heads=8,
                dropout=0.1,
                guidance_strength=guidance_strength,
                allow_lateral=allow_lateral,
                allow_feedback=allow_feedback
            )

        # ATTENTION FUSION (replaces DiversityAwareFusion)
        self.fusion = AttentionFusion(
            vocab_size=self.vocab_size,
            hidden_dims=hidden_dims,
            num_heads=4,
            dropout=0.1
        )

        # Loss weights
        self.lambda_ce = 1.25
        self.lambda_fusion = 0.1
        self.lambda_agreement = 0.4
        self.lambda_diversity = 0.05

    def get_guidance_warmup_factor(self):
        """Progressive guidance warmup"""
        if not self.communication_enabled:
            return 0.0

        current_epoch = self.current_epoch
        if current_epoch < self.warmup_epochs:
            progress = current_epoch / self.warmup_epochs
            warmup_factor = self.guidance_warmup_start + \
                           (self.target_guidance_strength - self.guidance_warmup_start) * (progress ** 2)
            return warmup_factor
        return self.target_guidance_strength

    def cross_entropy_loss(self, logits, labels):
        """Standard cross-entropy with padding mask"""
        logits_flat = logits.reshape(-1, logits.size(-1))
        labels_flat = labels.reshape(-1)

        loss = F.cross_entropy(
            logits_flat,
            labels_flat,
            ignore_index=self.tokenizer.pad_token_id,
            reduction='mean'
        )
        return loss

    def forward(self, images, input_ids, attention_mask=None):
        # Encode visual features
        visual_features = self.encoder(images)
        visual_d1 = self.visual_proj_d1(visual_features)
        visual_d2 = self.visual_proj_d2(visual_features)
        visual_d3 = self.visual_proj_d3(visual_features)

        # Decoder forward passes
        outputs_d1 = self.d1_decoder(
            input_ids=input_ids,
            visual_features=visual_d1,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        outputs_d2 = self.d2_decoder(
            input_ids=input_ids,
            visual_features=visual_d2,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        outputs_d3 = self.d3_decoder(
            input_ids=input_ids,
            visual_features=visual_d3,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        # Extract logits and hidden states
        logits_d1_orig = outputs_d1.logits
        logits_d2_orig = outputs_d2.logits
        logits_d3_orig = outputs_d3.logits

        h_d1 = outputs_d1.hidden_states[-1]
        h_d2 = outputs_d2.hidden_states[-1]
        h_d3 = outputs_d3.hidden_states[-1]

        # Guided communication with progressive warmup
        if self.communication_enabled:
            warmup_factor = self.get_guidance_warmup_factor()

            h_d1_guided, h_d2_guided, h_d3_guided, attn_weights = \
                self.communication(h_d1, h_d2, h_d3)

            h_d1_final = warmup_factor * h_d1_guided + (1 - warmup_factor) * h_d1
            h_d2_final = warmup_factor * h_d2_guided + (1 - warmup_factor) * h_d2
            h_d3_final = warmup_factor * h_d3_guided + (1 - warmup_factor) * h_d3
        else:
            h_d1_final, h_d2_final, h_d3_final = h_d1, h_d2, h_d3
            attn_weights = None

        # ATTENTION FUSION
        fused_logits, fusion_weights = self.fusion(
            [logits_d1_orig, logits_d2_orig, logits_d3_orig],
            [h_d1_final, h_d2_final, h_d3_final]
        )

        return {
            'logits_d1': logits_d1_orig,
            'logits_d2': logits_d2_orig,
            'logits_d3': logits_d3_orig,
            'fused_logits': fused_logits,
            'fusion_weights': fusion_weights,
            'hidden_states': [h_d1_final, h_d2_final, h_d3_final],
            'attn_weights': attn_weights
        }

    def training_step(self, batch, batch_idx):
        images, input_ids, attention_mask = batch

        outputs = self.forward(images, input_ids, attention_mask)

        # Shift for language modeling
        labels = input_ids[:, 1:].contiguous()
        logits_d1 = outputs['logits_d1'][:, :-1, :].contiguous()
        logits_d2 = outputs['logits_d2'][:, :-1, :].contiguous()
        logits_d3 = outputs['logits_d3'][:, :-1, :].contiguous()
        fused_logits = outputs['fused_logits'][:, :-1, :].contiguous()

        # Individual losses
        ce_d1 = self.cross_entropy_loss(logits_d1, labels)
        ce_d2 = self.cross_entropy_loss(logits_d2, labels)
        ce_d3 = self.cross_entropy_loss(logits_d3, labels)
        ce_individual_avg = (ce_d1 + ce_d2 + ce_d3) / 3.0

        # Fusion loss
        ce_fusion = self.cross_entropy_loss(fused_logits, labels)

        # Agreement regularization
        agree_loss = agreement_loss(outputs['hidden_states'], target_similarity=0.3)

        # Diversity preservation
        probs_list = [F.softmax(l, dim=-1) for l in [logits_d1, logits_d2, logits_d3]]

        def js_div(p, q):
            m = 0.5 * (p + q)
            kl_pm = F.kl_div(m.log(), p, reduction='batchmean')
            kl_qm = F.kl_div(m.log(), q, reduction='batchmean')
            return 0.5 * (kl_pm + kl_qm)

        js_12 = js_div(probs_list[0], probs_list[1])
        js_13 = js_div(probs_list[0], probs_list[2])
        js_23 = js_div(probs_list[1], probs_list[2])
        avg_diversity = (js_12 + js_13 + js_23) / 3.0

        diversity_loss = F.relu(0.05 - avg_diversity)

        # Total loss
        total_loss = (
            self.lambda_ce * ce_individual_avg +
            self.lambda_fusion * ce_fusion +
            self.lambda_agreement * agree_loss +
            self.lambda_diversity * diversity_loss
        )

        # Logging
        self.log("train_loss", total_loss, prog_bar=True)
        self.log("ce_avg", ce_individual_avg)
        self.log("ce_fusion", ce_fusion, prog_bar=True)
        self.log("ce_d1", ce_d1)
        self.log("ce_d2", ce_d2)
        self.log("ce_d3", ce_d3)
        self.log("agreement_loss", agree_loss)
        self.log("diversity_loss", diversity_loss)

        # Log fusion weights
        mean_weights = outputs['fusion_weights'].mean(dim=[0, 1])
        self.log("weight_d1", mean_weights[0])
        self.log("weight_d2", mean_weights[1])
        self.log("weight_d3", mean_weights[2])

        # Log minimum fusion weight (robustness check)
        min_weights = outputs['fusion_weights'].min(dim=-1)[0].mean()
        self.log("min_fusion_weight", min_weights)

        # Communication-specific logging
        if self.communication_enabled:
            warmup_factor = self.get_guidance_warmup_factor()
            self.log("guidance_warmup", warmup_factor, prog_bar=True)

            self.log("guidance_scale_d2", self.communication.guidance_scale_d2)
            self.log("guidance_scale_d3", self.communication.guidance_scale_d3)

            if self.communication.allow_lateral:
                self.log("lateral_scale_d2", self.communication.lateral_scale_d2)
                self.log("lateral_scale_d3", self.communication.lateral_scale_d3)

                attn_weights = outputs['attn_weights']
                if 'lateral_d2' in attn_weights:
                    self.log("lateral_attention_d2", attn_weights['lateral_d2'].mean())
                    self.log("lateral_attention_d3", attn_weights['lateral_d3'].mean())

            if self.communication.allow_feedback:
                self.log("feedback_scale", self.communication.feedback_scale)
                if 'feedback_d1' in outputs['attn_weights']:
                    self.log("feedback_attention", outputs['attn_weights']['feedback_d1'].mean())

            attn_weights = outputs['attn_weights']
            self.log("guidance_attention_d2", attn_weights['guidance_d2'].mean())
            self.log("guidance_attention_d3", attn_weights['guidance_d3'].mean())

        # Log fusion temperature
        self.log("fusion_temperature", self.fusion.temperature)

        return total_loss

    def validation_step(self, batch, batch_idx):
        images, input_ids, attention_mask = batch

        outputs = self.forward(images, input_ids, attention_mask)

        labels = input_ids[:, 1:].contiguous()
        logits_d1 = outputs['logits_d1'][:, :-1, :].contiguous()
        logits_d2 = outputs['logits_d2'][:, :-1, :].contiguous()
        logits_d3 = outputs['logits_d3'][:, :-1, :].contiguous()
        fused_logits = outputs['fused_logits'][:, :-1, :].contiguous()

        if logits_d1.size(1) == 0:
            return None

        ce_d1 = self.cross_entropy_loss(logits_d1, labels)
        ce_d2 = self.cross_entropy_loss(logits_d2, labels)
        ce_d3 = self.cross_entropy_loss(logits_d3, labels)
        ce_fusion = self.cross_entropy_loss(fused_logits, labels)

        self.log("val_ce_d1", ce_d1)
        self.log("val_ce_d2", ce_d2)
        self.log("val_ce_d3", ce_d3)
        self.log("val_loss", ce_fusion, prog_bar=True)

        return ce_fusion
    #
    def cooperative_decode_info_gain(self, images, max_length=50, use_fusion=True, lambda_coop=0.3):
      """
      Cooperative decoding using information gain - FAST and theoretically sound.
      This is what the original paper likely used.

      Information gain measures uncertainty reduction when decoders communicate.
      Lower entropy = more confident predictions.
      """
      self.eval()
      with torch.no_grad():
          batch_size = images.size(0)
          device = images.device

          visual_features = self.encoder(images)
          visual_d1 = self.visual_proj_d1(visual_features)
          visual_d2 = self.visual_proj_d2(visual_features)
          visual_d3 = self.visual_proj_d3(visual_features)

          input_ids = torch.full(
              (batch_size, 1),
              self.tokenizer.bos_token_id,
              dtype=torch.long,
              device=device
          )

          info_gains = []  # Track information gain over time

          for step in range(max_length):
              # Get decoder outputs WITHOUT communication
              outputs_d1_iso = self.d1_decoder(
                  input_ids=input_ids,
                  visual_features=visual_d1,
                  output_hidden_states=True,
                  return_dict=True
              )
              outputs_d2_iso = self.d2_decoder(
                  input_ids=input_ids,
                  visual_features=visual_d2,
                  output_hidden_states=True,
                  return_dict=True
              )
              outputs_d3_iso = self.d3_decoder(
                  input_ids=input_ids,
                  visual_features=visual_d3,
                  output_hidden_states=True,
                  return_dict=True
              )

              # Compute entropy of isolated predictions (uncertainty)
              probs_d1 = F.softmax(outputs_d1_iso.logits[:, -1, :], dim=-1)
              probs_d2 = F.softmax(outputs_d2_iso.logits[:, -1, :], dim=-1)
              probs_d3 = F.softmax(outputs_d3_iso.logits[:, -1, :], dim=-1)

              entropy_isolated = -(probs_d1 * torch.log(probs_d1 + 1e-10)).sum(dim=-1) + \
                                -(probs_d2 * torch.log(probs_d2 + 1e-10)).sum(dim=-1) + \
                                -(probs_d3 * torch.log(probs_d3 + 1e-10)).sum(dim=-1)
              entropy_isolated = entropy_isolated / 3  # Average

              # Get outputs WITH communication
              h_d1 = outputs_d1_iso.hidden_states[-1]
              h_d2 = outputs_d2_iso.hidden_states[-1]
              h_d3 = outputs_d3_iso.hidden_states[-1]

              if self.communication_enabled:
                  h_d1_comm, h_d2_comm, h_d3_comm, _ = self.communication(h_d1, h_d2, h_d3)
              else:
                  h_d1_comm, h_d2_comm, h_d3_comm = h_d1, h_d2, h_d3

              # Recompute logits after communication
              logits_d1_comm = self.d1_decoder.lm_head(h_d1_comm[:, -1, :])
              logits_d2_comm = self.d2_decoder.lm_head(h_d2_comm[:, -1, :])
              logits_d3_comm = self.d3_decoder.lm_head(h_d3_comm[:, -1, :])

              # Compute entropy after communication
              probs_d1_comm = F.softmax(logits_d1_comm, dim=-1)
              probs_d2_comm = F.softmax(logits_d2_comm, dim=-1)
              probs_d3_comm = F.softmax(logits_d3_comm, dim=-1)

              entropy_comm = -(probs_d1_comm * torch.log(probs_d1_comm + 1e-10)).sum(dim=-1) + \
                            -(probs_d2_comm * torch.log(probs_d2_comm + 1e-10)).sum(dim=-1) + \
                            -(probs_d3_comm * torch.log(probs_d3_comm + 1e-10)).sum(dim=-1)
              entropy_comm = entropy_comm / 3

              # Information gain = reduction in entropy
              info_gain = (entropy_isolated - entropy_comm).mean()
              info_gains.append(info_gain.item())

              # Decide whether to use communication based on information gain
              # High info gain = communication is beneficial
              if info_gain > lambda_coop:
                  # Use communicated predictions
                  if use_fusion:
                      fused_logits, _ = self.fusion(
                          [logits_d1_comm.unsqueeze(1), logits_d2_comm.unsqueeze(1), logits_d3_comm.unsqueeze(1)],
                          [h_d1_comm, h_d2_comm, h_d3_comm]
                      )
                      next_token_logits = fused_logits[:, -1, :]
                  else:
                      next_token_logits = logits_d2_comm
              else:
                  # Use isolated predictions (no communication overhead)
                  if use_fusion:
                      fused_logits, _ = self.fusion(
                          [outputs_d1_iso.logits, outputs_d2_iso.logits, outputs_d3_iso.logits],
                          [h_d1, h_d2, h_d3]
                      )
                      next_token_logits = fused_logits[:, -1, :]
                  else:
                      next_token_logits = outputs_d1_iso.logits[:, -1, :]

              next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
              input_ids = torch.cat([input_ids, next_token], dim=1)

              if (next_token == self.tokenizer.eos_token_id).all():
                  break

          # Decode captions
          captions = []
          for pred in input_ids[:, 1:]:
              pred_list = pred.cpu().tolist()
              valid_tokens = [t for t in pred_list if 0 <= t < self.vocab_size]
              try:
                  caption = self.tokenizer.decode(
                      valid_tokens,
                      skip_special_tokens=True,
                      clean_up_tokenization_spaces=True
                  )
                  captions.append(caption)
              except:
                  captions.append("")

          return captions, info_gains

    def generate_caption(self, images, max_length=50, use_fusion=True):
        """Generate captions with autoregressive decoding"""
        self.eval()
        with torch.no_grad():
            batch_size = images.size(0)
            device = images.device

            visual_features = self.encoder(images)
            visual_d1 = self.visual_proj_d1(visual_features)
            visual_d2 = self.visual_proj_d2(visual_features)
            visual_d3 = self.visual_proj_d3(visual_features)

            input_ids = torch.full(
                (batch_size, 1),
                self.tokenizer.bos_token_id,
                dtype=torch.long,
                device=device
            )

            for _ in range(max_length):
                outputs_d1 = self.d1_decoder(
                    input_ids=input_ids,
                    visual_features=visual_d1,
                    output_hidden_states=True,
                    return_dict=True
                )

                outputs_d2 = self.d2_decoder(
                        input_ids=input_ids,
                        visual_features=visual_d2,
                        output_hidden_states=True,
                        return_dict=True
                    )

                outputs_d3 = self.d3_decoder(
                        input_ids=input_ids,
                        visual_features=visual_d3,
                        output_hidden_states=True,
                        return_dict=True
                    )
                if use_fusion:


                    h_d1 = outputs_d1.hidden_states[-1]
                    h_d2 = outputs_d2.hidden_states[-1]
                    h_d3 = outputs_d3.hidden_states[-1]

                    if self.communication_enabled:
                        h_d1, h_d2, h_d3, _ = self.communication(h_d1, h_d2, h_d3)

                    fused_logits, _ = self.fusion(
                        [outputs_d1.logits, outputs_d2.logits, outputs_d3.logits],
                        [h_d1, h_d2, h_d3]
                    )
                    next_token_logits = fused_logits[:, -1, :]
                else:
                    next_token_logits = outputs_d1.logits[:, -1, :]

                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=1)

                if (next_token == self.tokenizer.eos_token_id).all():
                    break

            # Decode to text
            captions = []
            for pred in input_ids[:, 1:]:
                pred_list = pred.cpu().tolist()
                valid_tokens = [t for t in pred_list if 0 <= t < self.vocab_size]
                try:
                    caption = self.tokenizer.decode(
                        valid_tokens,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True
                    )
                    captions.append(caption)
                except:
                    captions.append("")

            return captions
    #
    def competitive_decode_nash(self, images, max_length=50, use_fusion=True, competition_strength=0.5):
      """
      COMPETITIVE: Decoders compete for dominance based on prediction quality.

      Philosophy: "May the best decoder win at each step"
      - Each decoder wants to maximize its influence on the final output
      - Nash equilibrium: decoder with highest confidence/quality gets more weight
      - Decoders compete to produce better predictions

      Game Theory Formulation:
      - Players: 3 decoders (D1, D2, D3)
      - Strategy: Each decoder's token prediction
      - Payoff: Weighted contribution to final output based on prediction quality
      - Nash Equilibrium: Stable state where no decoder can improve by changing strategy
      """
      self.eval()
      with torch.no_grad():
          batch_size = images.size(0)
          device = images.device

          visual_features = self.encoder(images)
          visual_d1 = self.visual_proj_d1(visual_features)
          visual_d2 = self.visual_proj_d2(visual_features)
          visual_d3 = self.visual_proj_d3(visual_features)

          input_ids = torch.full(
              (batch_size, 1),
              self.tokenizer.bos_token_id,
              dtype=torch.long,
              device=device
          )

          competition_stats = {
              'nash_weights': [],  # Who won at each step
              'quality_scores': [],  # Quality of each decoder
              'dominant_decoder': [],  # Which decoder dominated
              'diversity_scores': []  # How diverse were predictions
          }

          for step in range(max_length):
              # Get predictions from all decoders
              outputs_d1 = self.d1_decoder(
                  input_ids=input_ids,
                  visual_features=visual_d1,
                  output_hidden_states=True,
                  return_dict=True
              )
              outputs_d2 = self.d2_decoder(
                  input_ids=input_ids,
                  visual_features=visual_d2,
                  output_hidden_states=True,
                  return_dict=True
              )
              outputs_d3 = self.d3_decoder(
                  input_ids=input_ids,
                  visual_features=visual_d3,
                  output_hidden_states=True,
                  return_dict=True
              )

              # Compute quality scores for each decoder
              # Quality = Confidence - Diversity penalty (encourage unique predictions)
              probs_d1 = F.softmax(outputs_d1.logits[:, -1, :], dim=-1)
              probs_d2 = F.softmax(outputs_d2.logits[:, -1, :], dim=-1)
              probs_d3 = F.softmax(outputs_d3.logits[:, -1, :], dim=-1)

              # Quality Score 1: Prediction confidence (max probability)
              conf_d1 = probs_d1.max(dim=-1)[0]
              conf_d2 = probs_d2.max(dim=-1)[0]
              conf_d3 = probs_d3.max(dim=-1)[0]

              # Quality Score 2: Sharpness (negative entropy = more decisive)
              entropy_d1 = -(probs_d1 * torch.log(probs_d1 + 1e-10)).sum(dim=-1)
              entropy_d2 = -(probs_d2 * torch.log(probs_d2 + 1e-10)).sum(dim=-1)
              entropy_d3 = -(probs_d3 * torch.log(probs_d3 + 1e-10)).sum(dim=-1)

              sharpness_d1 = -entropy_d1  # Higher is better
              sharpness_d2 = -entropy_d2
              sharpness_d3 = -entropy_d3

              # Quality Score 3: Diversity bonus (encourage different perspectives)
              # KL divergence between decoders
              kl_d1_d2 = (probs_d1 * (torch.log(probs_d1 + 1e-10) - torch.log(probs_d2 + 1e-10))).sum(dim=-1)
              kl_d1_d3 = (probs_d1 * (torch.log(probs_d1 + 1e-10) - torch.log(probs_d3 + 1e-10))).sum(dim=-1)
              kl_d2_d3 = (probs_d2 * (torch.log(probs_d2 + 1e-10) - torch.log(probs_d3 + 1e-10))).sum(dim=-1)

              # Each decoder gets bonus for being different from others
              diversity_d1 = (kl_d1_d2 + kl_d1_d3) / 2
              diversity_d2 = (kl_d1_d2 + kl_d2_d3) / 2
              diversity_d3 = (kl_d1_d3 + kl_d2_d3) / 2

              # Combined quality score (Nash payoff function)
              quality_d1 = conf_d1 + 0.3 * sharpness_d1 + competition_strength * diversity_d1
              quality_d2 = conf_d2 + 0.3 * sharpness_d2 + competition_strength * diversity_d2
              quality_d3 = conf_d3 + 0.3 * sharpness_d3 + competition_strength * diversity_d3

              # Nash equilibrium: Compute competitive weights
              # Softmax of quality scores = probability of winning
              quality_stack = torch.stack([quality_d1, quality_d2, quality_d3], dim=1)  # [batch, 3]
              nash_weights = F.softmax(quality_stack * 3.0, dim=1)  # Temperature=3 for sharper competition

              # Store statistics
              competition_stats['nash_weights'].append(nash_weights.mean(dim=0).cpu().tolist())
              competition_stats['quality_scores'].append([
                  quality_d1.mean().item(),
                  quality_d2.mean().item(),
                  quality_d3.mean().item()
              ])
              dominant = nash_weights.mean(dim=0).argmax().item()
              competition_stats['dominant_decoder'].append(dominant)
              competition_stats['diversity_scores'].append([
                  diversity_d1.mean().item(),
                  diversity_d2.mean().item(),
                  diversity_d3.mean().item()
              ])

              # Competitive fusion: Weight logits by Nash equilibrium weights
              if use_fusion:
                  # Weight each decoder's contribution by its quality
                  weighted_logits = (
                      nash_weights[:, 0:1, None] * outputs_d1.logits +
                      nash_weights[:, 1:2, None] * outputs_d2.logits +
                      nash_weights[:, 2:3, None] * outputs_d3.logits
                  )
                  next_token_logits = weighted_logits[:, -1, :]
              else:
                  # Winner-takes-all: Use decoder with highest weight
                  # winner_idx = nash_weights.argmax(dim=1)
                  # logits_stack = torch.stack([
                  #     outputs_d1.logits[:, -1, :],
                  #     outputs_d2.logits[:, -1, :],
                  #     outputs_d3.logits[:, -1, :]
                  # ], dim=1)
                  next_token_logits = outputs_d2.logits[:, -1, :]

              next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
              input_ids = torch.cat([input_ids, next_token], dim=1)

              if (next_token == self.tokenizer.eos_token_id).all():
                  break

          # Decode captions
          captions = []
          for pred in input_ids[:, 1:]:
              pred_list = pred.cpu().tolist()
              valid_tokens = [t for t in pred_list if 0 <= t < self.vocab_size]
              try:
                  caption = self.tokenizer.decode(
                      valid_tokens,
                      skip_special_tokens=True,
                      clean_up_tokenization_spaces=True
                  )
                  captions.append(caption)
              except:
                  captions.append("")

          return captions, competition_stats

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1
            }
        }


