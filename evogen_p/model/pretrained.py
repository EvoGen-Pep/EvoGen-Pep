import torch
import json
# from sequence_models.esm import MSATransformer
from sequence_models.constants import MSA_ALPHABET, MSA_PAD, MASK
from evodiff.utils import Tokenizer
from sequence_models.collaters import MSAAbsorbingCollater
from evogen_p.model.collaters import PerSampleMaskCollater
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from sequence_models.constants import PROTEIN_ALPHABET, PAD, MASK
from esm.modules import LearnedPositionalEmbedding, AxialTransformerLayer, RobertaLMHead


class MSATransformer(nn.Module):
    """
    Based on implementation described by Rao et al. in "MSA Transformer"
    https://doi.org/10.1101/2021.02.12.430858

    Args:
        d_model: int,
            embedding dimension of model
        d_hidden: int,
            embedding dimension of feed forward network
       n_layers: int,
           number of layers
       n_heads: int,
           number of attention heads
   """

    def __init__(self, d_model, d_hidden, n_layers, n_heads, use_ckpt=False, n_tokens=len(PROTEIN_ALPHABET),
                 padding_idx=PROTEIN_ALPHABET.index(PAD), mask_idx=PROTEIN_ALPHABET.index(MASK),
                 max_positions=1024, tie_weights=True):
        super(MSATransformer, self).__init__()
        self.embed_tokens = nn.Embedding(
            n_tokens, d_model, padding_idx=mask_idx
        )
        self.layers = nn.ModuleList(
            [
                AxialTransformerLayer(
                    d_model, d_hidden, n_heads
                )
                for _ in range(n_layers)
            ]
        )
        self.padding_idx = padding_idx

        # self.contact_head = ContactPredictionHead()
        self.embed_positions = LearnedPositionalEmbedding(max_positions, d_model, padding_idx)
        self.emb_layer_norm_before = nn.LayerNorm(d_model)
        self.emb_layer_norm_after = nn.LayerNorm(d_model)
        if tie_weights:
            self.lm_head = RobertaLMHead(
                embed_dim=d_model,
                output_dim=n_tokens,
                weight=self.embed_tokens.weight
            )
        else:
            self.lm_head = RobertaLMHead(
                embed_dim=d_model,
                output_dim=n_tokens,
                weight=nn.Linear(d_model, n_tokens).weight
            )

        self.use_ckpt = use_ckpt

    def forward(self, tokens):
        assert tokens.ndim == 3
        batch_size, num_alignments, seqlen = tokens.size()
        padding_mask = tokens.eq(self.padding_idx)  # B, R, C

        x = self.embed_tokens(tokens)
        x = x + self.embed_positions(tokens.view(batch_size * num_alignments, seqlen)).view(x.size())

        x = self.emb_layer_norm_before(x)
        x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))

        # B x R x C x D -> R x C x B x D
        x = x.permute(1, 2, 0, 3)

        # for layer_idx, layer in enumerate(self.layers):
        #     x = checkpoint(layer, x, None, padding_mask, False, use_reentrant=True)
        for layer_idx, layer in enumerate(self.layers):
            if self.use_ckpt and self.training and any(t.requires_grad for t in [x]):
                x = checkpoint(layer, x, None, padding_mask, False, use_reentrant=True)
            else:
                x = layer(x, None, padding_mask, False)

        x = self.emb_layer_norm_after(x)
        x = x.permute(2, 0, 1, 3)  # R x C x B x D -> B x R x C x D
        x = self.lm_head(x)
        return x

def load_EVODIFF_MSA(config_path, checkpoint_path):
    with open(config_path, 'r') as f:
        config = json.load(f)
    d_embed = config['d_embed']
    d_hidden = config['d_hidden']
    n_layers = config['n_layers']
    n_heads = config['n_heads']
    # Initialize tokenizer
    tokenizer = Tokenizer()
    # Choose model class based on diffusion_timesteps
    model = MSATransformer(
        d_embed, d_hidden, n_layers, n_heads,
        use_ckpt=True,
        n_tokens=len(MSA_ALPHABET),
        padding_idx=MSA_ALPHABET.index(MSA_PAD),
        mask_idx=MSA_ALPHABET.index(MASK)
    )
    
    # Load state dict
    state = torch.load(checkpoint_path, map_location="cpu")
    msd = state['model_state_dict']
    new_msd = {}
    for k, v in msd.items():
        name = k[len('module.'):] if k.startswith('module.') else k
        new_msd[name] = v
    model.load_state_dict(new_msd, strict=False)

    # Initialize collater and scheme
    collater = MSAAbsorbingCollater(alphabet=MSA_ALPHABET)
    scheme = 'mask'
    return model, collater, tokenizer, 'mask'

def load_EVOGEN_P(config_path, checkpoint_path,use_ckpt=True):
    with open(config_path, 'r') as f:
        config = json.load(f)
    d_embed = config['d_embed']
    d_hidden = config['d_hidden']
    n_layers = config['n_layers']
    n_heads = config['n_heads']
    # Initialize tokenizer
    tokenizer = Tokenizer()
    # Choose model class based on diffusion_timesteps
    model = MSATransformer(
        d_embed, d_hidden, n_layers, n_heads,
        use_ckpt=use_ckpt,
        n_tokens=len(MSA_ALPHABET),
        padding_idx=MSA_ALPHABET.index(MSA_PAD),
        mask_idx=MSA_ALPHABET.index(MASK)
    )
    
    # Load state dict
    state = torch.load(checkpoint_path, map_location="cpu")
    msd = state['model_state_dict']
    new_msd = {}
    for k, v in msd.items():
        name = k[len('module.'):] if k.startswith('module.') else k
        new_msd[name] = v
    model.load_state_dict(new_msd, strict=False)

    # Initialize collater and scheme
    collater = PerSampleMaskCollater(alphabet=MSA_ALPHABET)
    scheme = 'mask'
    return model, collater, tokenizer, 'mask'