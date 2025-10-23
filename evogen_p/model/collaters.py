#!/usr/bin/env python3

import numpy as np
from sequence_models.constants import MSA_ALPHABET, MSA_PAD, MASK,PROTEIN_ALPHABET, GAP
from sequence_models.collaters import MSAAbsorbingCollater


class PerSampleMaskCollater(MSAAbsorbingCollater):
    def __init__(self, alphabet: str, pad_token=MSA_PAD, num_seqs=64):
        super().__init__(alphabet, pad_token=pad_token, num_seqs=num_seqs)

    def __call__(self, batch):
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return None
        msas, mask_list = zip(*batch)
        src, tgt, mask = super().__call__(msas)
        B, S, L = src.shape
        for i, cols in enumerate(mask_list):
            if not cols:
                continue
            token_indices = [(seq_idx, c) for seq_idx in range(S) for c in cols]
            d = len(token_indices)
            if d == 0:
                continue
            t = np.random.randint(0, d)
            t += 1
            num_masked = d - t + 1
            if num_masked > 0:
                mask_indices = np.random.choice(range(d), num_masked, replace=False)
                for idx in mask_indices:
                    seq_idx, c = token_indices[idx]
                    if 0 <= c < L:
                        src[i, seq_idx, c] = self.tokenizer.mask_id
                        mask[i, seq_idx, c] = True
        return src, tgt, mask