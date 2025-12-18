import torch
import torch.nn as nn
from transformers import AutoModelForSeq2SeqLM

"""
Prefix-Based Multimodal BART for Abstractive Video Summarization

This module implements a prefix-conditioned abstractive summarization model
that integrates video information into a pretrained BART sequence-to-sequence
model. Video features are projected into a fixed-length continuous prefix
that is prepended to the textual encoder embeddings, allowing the model to
condition text generation on visual content without modifying the core BART
architecture.

Architecture Overview:
    1. Video frame features are temporally pooled into a single vector.
    2. The pooled video representation is projected into a sequence of
       `prefix_len` embeddings in the BART hidden space.
    3. The prefix embeddings are concatenated with token embeddings from
       the text input.
    4. The combined embeddings are passed to the BART encoder for
       sequence-to-sequence training or generation.

This approach follows the prefix-tuning paradigm for multimodal conditioning
and enables efficient integration of video features for abstractive
summarization.

Inputs:
    - video_feats: Tensor of shape (B, T, feat_dim)
    - input_ids: Tensor of shape (B, L)
    - attention_mask: Tensor of shape (B, L)
    - labels (optional): Tensor of shape (B, L)

Outputs:
    - During training: Seq2SeqLMOutput containing loss and logits.
    - During generation: Token IDs of generated summaries.

Dependencies:
    - torch
    - transformers

Intended Use:
    This model is used in the abstractive stage of a multi-step video
    summarization pipeline, following extractive inference and pseudo
    text-pair construction.
"""

class PrefixVideoBART(nn.Module):
    def __init__(self, bart_name="sshleifer/distilbart-cnn-12-6", feat_dim=1024, prefix_len=16):
        super().__init__()
        self.bart = AutoModelForSeq2SeqLM.from_pretrained(bart_name)
        d_model = self.bart.model.config.d_model
        self.prefix_len = prefix_len
        self.video_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.Tanh(),
            nn.Linear(d_model, d_model * prefix_len),
        )

    def forward(self, input_ids, attention_mask, video_feats, labels=None):
        """
        video_feats: (B, T, feat_dim)
        """
        B = video_feats.size(0)
        pooled = video_feats.mean(dim=1)                      # (B, feat_dim)
        prefix = self.video_proj(pooled).view(B, self.prefix_len, -1)  # (B, P, d_model)

        # Build encoder inputs_embeds: [prefix || token_embeds]
        tok_embeds = self.bart.model.encoder.embed_tokens(input_ids)
        inputs_embeds = torch.cat([prefix, tok_embeds], dim=1)

        # Extend attention mask for prefix
        prefix_mask = torch.ones(B, self.prefix_len, device=attention_mask.device, dtype=attention_mask.dtype)
        attn = torch.cat([prefix_mask, attention_mask], dim=1)

        return self.bart(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            labels=labels
        )
    
    def generate(
        self,
        input_ids,
        attention_mask,
        video_feats,
        **gen_kwargs
    ):
        """
        Prefix-conditioned generation.
        """
        B = video_feats.size(0)

        pooled = video_feats.mean(dim=1)  # (B, feat_dim)
        prefix = self.video_proj(pooled).view(B, self.prefix_len, -1)

        tok_embeds = self.bart.model.encoder.embed_tokens(input_ids)
        inputs_embeds = torch.cat([prefix, tok_embeds], dim=1)

        prefix_mask = torch.ones(
            B,
            self.prefix_len,
            device=attention_mask.device,
            dtype=attention_mask.dtype
        )
        attn = torch.cat([prefix_mask, attention_mask], dim=1)

        return self.bart.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            **gen_kwargs
        )

