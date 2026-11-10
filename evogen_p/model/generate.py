import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from tqdm import tqdm
from evodiff.utils import Tokenizer
from sequence_models.constants import GAP
from evogen_p.model.utils import save_a3m

def subsample_msa(path_to_msa, n_sequences=64, max_seq_len=512, selection_type='random'):
    """
    Parse an A3M, slice or pad to max_seq_len columns, then subsample or pad rows to n_sequences,
    filling any missing rows with mask_id. Supports 'random' and 'MaxHamming' row selection.

    Returns:
        msa_array: np.ndarray of shape (n_sequences, max_seq_len)
        actual_n: int, number of non-padded sequences before padding
    """
    if not os.path.exists(path_to_msa):
        raise FileNotFoundError(f"A3M file not found: {path_to_msa}")

    tokenizer = Tokenizer()
    mask_id = tokenizer.mask_id
    gap_idx = tokenizer.alphabet.index(GAP)

    # Read and clean sequences
    parsed = []
    with open(path_to_msa) as f:
        for line in f:
            if line.startswith('>'):
                continue
            seq = line.strip()
            parsed.append(''.join([c for c in seq if (c.isupper() or c == '-')]))

    # Tokenize each sequence
    tokenized = [torch.tensor(tokenizer.tokenizeMSA(s), dtype=torch.long) for s in parsed]
    if not tokenized:
        raise ValueError(f"No sequences parsed from: {path_to_msa}")
    L0 = tokenized[0].size(0)

    # Slice or pad to max_seq_len
    if L0 > max_seq_len:
        start = np.random.randint(0, L0 - max_seq_len + 1)
        tokenized = [t[start:start + max_seq_len] for t in tokenized]
    else:
        pad_w = max_seq_len - L0
        tokenized = [F.pad(t, (0, pad_w), value=mask_id) for t in tokenized]

    msa_arr = np.stack([t.numpy() for t in tokenized], axis=0)
    # remove all-gap rows
    non_gap = [row for row in msa_arr if not np.all(row == gap_idx)]
    actual_n = len(non_gap)

    # subsample or pad rows
    if actual_n >= n_sequences:
        if selection_type == 'random':
            idx = np.random.choice(actual_n - 1, size=n_sequences - 1, replace=False) + 1
            selected = [non_gap[0]] + [non_gap[i] for i in idx]
        elif selection_type == 'MaxHamming':
            arr = np.stack(non_gap, axis=0)
            selected = [arr[0]]
            subset = arr[1:]
            # start from random
            init = np.random.randint(subset.shape[0])
            selected.append(subset[init])
            subset = np.delete(subset, init, axis=0)
            # greedy max-min hamming
            for _ in range(n_sequences - 2):
                d = cdist(np.stack(selected), subset, metric='hamming')
                mins = d.min(axis=0)
                nxt = np.argmax(mins)
                selected.append(subset[nxt])
                subset = np.delete(subset, nxt, axis=0)
        else:
            selected = non_gap[:n_sequences]
    else:
        selected = non_gap + [np.full(max_seq_len, mask_id, dtype=int)] * (n_sequences - actual_n)

    return np.stack(selected, axis=0), actual_n


def fill_non_query_msa(msa_tokens, model, penalty_value=2, device='cuda'):
    """
    Fill masked tokens in non-query rows (1:), sampling with the model.
    Returns filled msa Tensor on device.
    """
    tokenizer = Tokenizer()
    mask_id = tokenizer.mask_id
    msa = msa_tokens.clone().to(device)
    N, L = msa.shape

    coords = ((msa[1:] == mask_id).nonzero(as_tuple=False) + torch.tensor([1, 0], device=device))
    coords = coords[torch.randperm(len(coords), device=device)]

    with torch.no_grad():
        for x, y in tqdm(coords,desc="Filling non-query rows",position=2, leave=False):
            preds = model(msa.unsqueeze(0))  # expect (1, N, L, K)
            # Exclude mask/padding/control tokens when synthesizing homologs.
            p = preds[0, x, y, :tokenizer.K]
            probs = F.softmax(p, dim=-1)
            pen = torch.ones_like(probs)
            pen[-1] += penalty_value
            probs = probs / pen
            msa[x, y] = torch.multinomial(probs, 1)
    return msa


def condition_generate_msa(path_to_msa, model, 
                        #    sequence_id,out_path,csv_file,
                           n_sequences=64, seq_length=512,selection_type='random', device='cuda', penalty_value=2,fill=True):
    """
    Generate a query sequence conditioned on A3M: subsample, fill non-query masks, then mask+generate query row.
    """
    tokenizer = Tokenizer()
    mask_id = tokenizer.mask_id

    if n_sequences < 2:
        raise ValueError("Conditional generation requires n_sequences >= 2 to retain query context.")
    msa_arr, actual_n = subsample_msa(path_to_msa, n_sequences, seq_length, selection_type)
    msa_t = torch.tensor(msa_arr, dtype=torch.long, device=device)
    if actual_n == 0:
        raise ValueError("The input MSA must contain a non-gap query sequence.")

    # With a single query, mask-only rows carry no sequence information. Fill
    # them while the original query is still visible, even when fill=False.
    if (actual_n == 1 or fill) and (msa_t[1:] == mask_id).any():
        msa_t = fill_non_query_msa(msa_t, model, penalty_value, device)

    msa_t[0] = mask_id
    # print(msa_t.shape)
    # middle_msa = [[tokenizer.untokenize(msa_t.flatten())]]
    # save_a3m(msa_t, middle_msa, n_sequences, seq_length, sequence_id, out_path, csv_file)

    #only focus on first row
    all_pos = np.transpose([np.tile(np.arange(0,1), len(np.arange(seq_length))), np.repeat(np.arange(seq_length), len(np.arange(0,1)))])
    np.random.shuffle(all_pos)

    with torch.no_grad():
        for x, y in tqdm(all_pos,desc="Generating query row",position=3, leave=False):
            preds = model(msa_t.unsqueeze(0))
            p = preds[0, x, y, :tokenizer.K-1] if x == 0 else preds[0, x, y, :]
            probs = F.softmax(p, dim=-1)
            pen = torch.ones_like(probs)
            pen[-1] += penalty_value
            probs = probs / pen
            msa_t[x, y] = torch.multinomial(probs, 1)

    aa = tokenizer.untokenize(msa_t[0].cpu().numpy())
    clean = re.sub(r"[!-]", "", aa)
    return clean, len(clean)


def uncondition_generate_msa(model, batch_size=1, n_sequences=64, seq_length=512,
                             penalty_value=2, device='cuda'):
    """
    Generate full MSA from scratch (no A3M input), sampling all entries.

    Returns:
        msa_t: Tensor shape (batch_size, n_sequences, seq_length)
        sequences: List[str] of untokenized query sequences per batch
    """
    tokenizer = Tokenizer()
    mask_id = tokenizer.mask_id

    msa_t = torch.full((batch_size, n_sequences, seq_length), fill_value=mask_id,
                       dtype=torch.long, device=device)

    all_pos = np.transpose([np.tile(np.arange(n_sequences), seq_length),
                            np.repeat(np.arange(seq_length), n_sequences)])
    np.random.shuffle(all_pos)

    with torch.no_grad():
        for x, y in tqdm(all_pos):
            preds = model(msa_t)  # expect (batch_size, n_sequences, seq_length, K)
            p = preds[:, x, y, :]
            # prevent predicting gaps for first row
            if x == 0:
                p = p[:, :tokenizer.K-1]
            probs = F.softmax(p, dim=-1)
            pen = torch.ones_like(probs)
            pen[..., -1] += penalty_value
            probs = probs / pen
            # sample for each batch
            bs, K = probs.shape
            probs_flat = probs.view(bs, K)
            samples = torch.multinomial(probs_flat, num_samples=1).squeeze(1)
            msa_t[:, x, y] = samples
    untokenized = [[tokenizer.untokenize(msa.flatten())] for msa in msa_t]

    # # untokenize query rows
    # seqs = []
    # for i in range(batch_size):
    #     aa = tokenizer.untokenize(msa_t[i, 0].cpu().numpy())
    #     seqs.append(re.sub(r"[!-]", "", aa))

    return msa_t, untokenized

def evo_designer_generate_msa(path_to_msa, model, position,
                        #    sequence_id,out_path,csv_file,
                           n_sequences=64, seq_length=512,selection_type='random', device='cuda', penalty_value=2,beam_size=5,fill=True):
    """
    Generate a query sequence conditioned on A3M: subsample, fill non-query masks, then mask+generate query row.
    """
    tokenizer = Tokenizer()
    mask_id = tokenizer.mask_id

    msa_arr, actual_n = subsample_msa(path_to_msa, n_sequences, seq_length, selection_type)
    msa_t = torch.tensor(msa_arr, dtype=torch.long, device=device)

    if fill and (actual_n < n_sequences or (msa_t[1:] == mask_id).any()):
    # if actual_n < n_sequences or (msa_t[1:] == mask_id).any():
        msa_t = fill_non_query_msa(msa_t, model, penalty_value, device)
    
    if isinstance(position, int):
        positions = [position]
    else:
        positions = list(position)
    positions = [p - 1 for p in positions]
    
    for pos in positions:
        msa_t[0, pos] = mask_id

    # msa_t[0] = mask_id
    # print(msa_t.shape)
    # middle_msa = [[tokenizer.untokenize(msa_t.flatten())]]
    # save_a3m(msa_t, middle_msa, n_sequences, seq_length, sequence_id, out_path, csv_file)

    #only focus on first row
    # all_pos = np.transpose([np.tile(np.arange(0,1), len(np.arange(seq_length))), np.repeat(np.arange(seq_length), len(np.arange(0,1)))])
    # np.random.shuffle(all_pos)

    # with torch.no_grad():
    #     for x, y in tqdm(all_pos,desc="Generating query row",position=3, leave=False):
    #         preds = model(msa_t.unsqueeze(0))
    #         p = preds[0, x, y, :tokenizer.K-1] if x == 0 else preds[0, x, y, :]
    #         probs = F.softmax(p, dim=-1)
    #         pen = torch.ones_like(probs)
    #         pen[-1] += penalty_value
    #         probs = probs / pen
    #         msa_t[x, y] = torch.multinomial(probs, 1)

    # aa = tokenizer.untokenize(msa_t[0].cpu().numpy())
    # clean = re.sub(r"[!-]", "", aa)
    # return clean, len(clean)
    # all_pos = np.array([[0, y] for y in range(seq_length)])
    all_pos = np.array([[0, y] for y in positions])
    np.random.shuffle(all_pos)
    beams = [{'msa': msa_t.clone(), 'score': 0.0}]

    with torch.no_grad():
        for x, y in all_pos:
            new_beams = []
            for beam in beams:
                preds = model(beam['msa'].unsqueeze(0))                   # (1, N, L, K)
                p     = preds[0, x, y, :tokenizer.K-1] if x==0 else preds[0, x, y, :]
                probs = F.softmax(p, dim=-1)
                pen = torch.ones_like(probs)
                pen[-1] += penalty_value
                probs = probs / pen
                top_vals, top_idxs = torch.topk(probs, beam_size)
                for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
                    m = beam['msa'].clone()
                    m[x, y] = idx
                    new_beams.append({
                        'msa':   m,
                        'score': beam['score'] + np.log(val + 1e-12)
                    })

            new_beams.sort(key=lambda b: b['score'], reverse=True)
            beams = new_beams[:beam_size]
    seqs, lengths = [], []
    for b in beams:
        aa    = tokenizer.untokenize(b['msa'][0].cpu().numpy())
        clean = re.sub(r"[!-]", "", aa)
        seqs.append(clean)
        lengths.append(len(clean))

    return seqs, lengths