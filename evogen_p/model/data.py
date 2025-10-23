#!/usr/bin/env python3

import json
import os
import pandas as pd

import numpy as np

from torch.utils.data import  Dataset
from evodiff.utils import Tokenizer
# from evodiff.model import MSATransformerTime
from evodiff.data import read_openfold_files, parse_fasta
from sequence_models.constants import MSA_ALPHABET, MSA_PAD, MASK,PROTEIN_ALPHABET, GAP
from scipy.spatial.distance import cdist

class MaskedA3MMSADataset(Dataset):
    """
    Refine Dataset: filtered both depth & gap_depth, then return(list of seq_strings, mask_pos)
    """
    def __init__(self,
                 selection_type: str,
                 n_sequences: int,
                 max_seq_len: int,
                 data_dir: str,
                 mask_map_json: str,
                 min_depth: int = 64):
        self.selection_type = selection_type
        self.n_sequences   = n_sequences
        self.max_seq_len   = max_seq_len
        self.tokenizer = Tokenizer(PROTEIN_ALPHABET)
        self.alpha     = np.array(list(PROTEIN_ALPHABET))
        self.gap_idx   = self.tokenizer.alphabet.index(GAP)
        if not data_dir.endswith(os.sep):
            data_dir += os.sep
        self.data_dir = data_dir
        self.min_depth = min_depth


        # Get all files (excluding .npz files)
        all_files = sorted(f for f in os.listdir(data_dir) if not f.endswith('.npz'))
        
        ## Filter based on depth (keep > min_depth seqs/MSA)
        if not os.path.exists(data_dir + 'openfold_lengths.npz'):
            raise Exception("Missing openfold_lengths.npz in openfold/")
        if not os.path.exists(data_dir + 'openfold_depths.npz'):
            raise Exception("Missing openfold_depths.npz in openfold/")
        
        if min_depth is not None:  # reindex, filtering out MSAs < min_depth
            _depths = np.load(data_dir + 'openfold_depths.npz')['arr_0']
            depths = pd.DataFrame(_depths, columns=['depth'])
            depths = depths[depths['depth'] >= min_depth]
            keep_idx = depths.index

            _lengths = np.load(data_dir + 'openfold_lengths.npz')['ells']
            lengths = np.array(_lengths)[keep_idx]
            all_files = np.array(all_files)[keep_idx]
            print(f"filter MSA depth > {min_depth}: {len(all_files)} remain")

        # Re-filter based on high gap-containing rows
        if not os.path.exists(data_dir + 'openfold_gap_depths.npz'):
            raise Exception("Missing openfold_gap_depths.npz in openfold/")
        
        _gap_depths = np.load(data_dir + 'openfold_gap_depths.npz')['arr_0']
        
        if min_depth is not None:
            _gap_depths = _gap_depths[keep_idx]
        
        gap_depths = pd.DataFrame(_gap_depths, columns=['gapdepth'])
        gap_depths = gap_depths[gap_depths['gapdepth'] >= min_depth]
        filter_gaps_idx = gap_depths.index
        lengths = np.array(lengths)[filter_gaps_idx]
        all_files = np.array(all_files)[filter_gaps_idx]
        print(f"filter rows with GAPs > {min_depth}: {len(all_files)} remain")

        self.filenames = all_files
        self.lengths = lengths

        # open mask_map.json
        with open(mask_map_json) as f:
            self.mask_map = json.load(f)  # { filename: [pos1,pos2,...] }

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        try:
            path = read_openfold_files(self.data_dir, fname)
            parsed = parse_fasta(path)
            aligned = [
                ''.join([c for c in seq if (c.isupper() or c == '-') and c != '.'])
                for seq in parsed
            ]
            max_len = max(len(s) for s in aligned)
            aligned = [s.ljust(max_len, '-') for s in aligned]
            tokenized = np.stack([self.tokenizer.tokenizeMSA(s) for s in aligned], axis=0)
            full_len = tokenized.shape[1]
            raw_mask = self.mask_map[fname]
            if not raw_mask:
                raise ValueError("Empty mask")

            M = self.max_seq_len
            if full_len > M:
                lo = max(0, raw_mask[-1] - M + 1)
                hi = min(raw_mask[0], full_len - M)
                if lo <= hi:
                    start = np.random.randint(lo, hi + 1)
                else:
                    lo = max(0, raw_mask[0] - M + 1)
                    hi = min(raw_mask[0], full_len - M)
                    start = np.random.randint(lo, hi + 1)
                L = M
            else:
                start, L = 0, full_len

            sliced = tokenized[:, start:start + L]
            sliced = [row.tolist() for row in sliced if set(row.tolist()) != {self.gap_idx}]
            D = len(sliced)

            if D < self.n_sequences:
                raise RuntimeError(f"{fname}: only {D} seqs < required {self.n_sequences}")
            elif D > self.n_sequences:
                anchor = np.array(sliced)[0]
                if self.selection_type == 'random':
                    idxs = np.random.choice(D - 1, self.n_sequences - 1, replace=False) + 1
                    chosen = np.array(sliced)[idxs]
                    output_ids = np.vstack([anchor, chosen])
                else:
                    msa_arr = np.array(sliced)
                    output_ids = [anchor.copy()]
                    subset = msa_arr[1:]
                    for _ in range(self.n_sequences - 1):
                        dists = cdist(output_ids[-1][None, :], subset, metric='hamming').flatten()
                        pick = np.argmax(dists)
                        output_ids.append(subset[pick].copy())
                        subset = np.delete(subset, pick, axis=0)
                    output_ids = np.stack(output_ids, axis=0)
            else:
                output_ids = np.stack(sliced, axis=0)

            mask_pos = [p - start for p in raw_mask if start <= p < start + L]
            if not mask_pos:
                raise ValueError("No valid mask position after slicing")
            # Return all maskable positions
            output_strs = [''.join(self.alpha[row_ids]) for row_ids in output_ids]
            return output_strs, mask_pos

        except Exception as e:
            print(f"[WARNING] Skip sample {fname} due to: {e}")
            return None

class Custom3MMSADataset(Dataset):
    """Build dataset for A3M data: MSA Absorbing Diffusion model"""

    def __init__(self, selection_type, n_sequences, max_seq_len, data_dir=None, min_depth=None):
        """
        Args:
            selection_type: str,
                MSA selection strategy of random or MaxHamming
            n_sequences: int,
                number of sequences to subsample down to
            max_seq_len: int,
                maximum MSA sequence length
            data_dir: str,
                if you have a specified data directory
        """
        alphabet = PROTEIN_ALPHABET
        self.tokenizer = Tokenizer(alphabet)
        self.alpha = np.array(list(alphabet))
        self.gap_idx = self.tokenizer.alphabet.index(GAP)

        # Get npz_data dir
        if data_dir is not None:
            self.data_dir = data_dir
        else:
            raise FileNotFoundError(data_dir)

        [print("Excluding", x) for x in os.listdir(self.data_dir) if x.endswith('.npz')]
        all_files = [x for x in os.listdir(self.data_dir) if not x.endswith('.npz')]
        all_files = sorted(all_files)
        print("unfiltered length", len(all_files))

        ## Filter based on depth (keep > 64 seqs/MSA)
        if not os.path.exists(data_dir + 'openfold_lengths.npz'):
            raise Exception("Missing openfold_lengths.npz in openfold/")
        if not os.path.exists(data_dir + 'openfold_depths.npz'):
            #get_msa_depth_openfold(data_dir, sorted(all_files), 'openfold_depths.npz')
            raise Exception("Missing openfold_depths.npz in openfold/")
        if min_depth is not None: # reindex, filtering out MSAs < min_depth
            _depths = np.load(data_dir+'openfold_depths.npz')['arr_0']
            depths = pd.DataFrame(_depths, columns=['depth'])
            depths = depths[depths['depth'] >= min_depth]
            keep_idx = depths.index

            _lengths = np.load(data_dir+'openfold_lengths.npz')['ells']
            lengths = np.array(_lengths)[keep_idx]
            all_files = np.array(all_files)[keep_idx]
            print("filter MSA depth > 64", len(all_files))

        # Re-filter based on high gap-contining rows
        if not os.path.exists(data_dir + 'openfold_gap_depths.npz'):
            #get_sliced_gap_depth_openfold(data_dir, all_files, 'openfold_gap_depths.npz', max_seq_len=max_seq_len)
            raise Exception("Missing openfold_gap_depths.npz in openfold/")
        _gap_depths = np.load(data_dir + 'openfold_gap_depths.npz')['arr_0']
        gap_depths = pd.DataFrame(_gap_depths, columns=['gapdepth'])
        gap_depths = gap_depths[gap_depths['gapdepth'] >= min_depth]
        filter_gaps_idx = gap_depths.index
        lengths = np.array(lengths)[filter_gaps_idx]
        all_files = np.array(all_files)[filter_gaps_idx]
        print("filter rows with GAPs > 512", len(all_files))

        self.filenames = all_files  # IDs of samples to include
        self.lengths = lengths # pass to batch sampler
        self.n_sequences = n_sequences
        self.max_seq_len = max_seq_len
        self.selection_type = selection_type

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        path = read_openfold_files(self.data_dir, filename)
        parsed_msa = parse_fasta(path)

        aligned_msa = [[char for char in seq if (char.isupper() or char == '-') and not char == '.'] for seq in parsed_msa]
        aligned_msa = [''.join(seq) for seq in aligned_msa]
        #add for padding all sequences to same length
        max_len = max(len(seq) for seq in aligned_msa)
        aligned_msa = [seq.ljust(max_len, '-') for seq in aligned_msa]

        tokenized_msa = [self.tokenizer.tokenizeMSA(seq) for seq in aligned_msa]
        tokenized_msa = np.array([l.tolist() for l in tokenized_msa])
        msa_seq_len = len(tokenized_msa[0])

        if msa_seq_len > self.max_seq_len:
            slice_start = np.random.choice(msa_seq_len - self.max_seq_len + 1)
            seq_len = self.max_seq_len
        else:
            slice_start = 0
            seq_len = msa_seq_len

        # Slice to 512
        sliced_msa_seq = tokenized_msa[:, slice_start: slice_start + self.max_seq_len]
        anchor_seq = sliced_msa_seq[0]  # This is the query sequence in MSA

        # slice out all-gap rows
        sliced_msa = [seq for seq in sliced_msa_seq if (list(set(seq)) != [self.gap_idx])]
        msa_num_seqs = len(sliced_msa)

        if msa_num_seqs < self.n_sequences:
            print("before for len", len(sliced_msa_seq))
            print("msa_num_seqs < self.n_sequences should not be called")
            print("tokenized msa shape", tokenized_msa.shape)
            print("tokenized msa depth", len(tokenized_msa))
            print("sliced msa depth", msa_num_seqs)
            print("used to set slice")
            print("msa_seq_len", msa_seq_len)
            print("self max seq len", self.max_seq_len)
            print(slice_start)
            import pdb; pdb.set_trace()
            output = np.full(shape=(self.n_sequences, seq_len), fill_value=self.tokenizer.pad_id)
            output[:msa_num_seqs] = sliced_msa
            raise Exception("msa num_seqs < self.n_sequences, indicates dataset not filtered properly")
        elif msa_num_seqs > self.n_sequences:
            if self.selection_type == 'random':
                random_idx = np.random.choice(msa_num_seqs - 1, size=self.n_sequences - 1, replace=False) + 1
                anchor_seq = np.expand_dims(anchor_seq, axis=0)
                output = np.concatenate((anchor_seq, np.array(sliced_msa)[random_idx.astype(int)]), axis=0)
            elif self.selection_type == "MaxHamming":
                output = [list(anchor_seq)]
                msa_subset = sliced_msa[1:]
                msa_ind = np.arange(msa_num_seqs)[1:]
                random_ind = np.random.choice(msa_ind)
                random_seq = sliced_msa[random_ind]
                output.append(list(random_seq))
                random_seq = np.expand_dims(random_seq, axis=0)
                msa_subset = np.delete(msa_subset, (random_ind - 1), axis=0)
                m = len(msa_ind) - 1
                distance_matrix = np.ones((self.n_sequences - 2, m))

                for i in range(self.n_sequences - 2):
                    curr_dist = cdist(random_seq, msa_subset, metric='hamming')
                    curr_dist = np.expand_dims(np.array(curr_dist), axis=0)  # shape is now (1,msa_num_seqs)
                    distance_matrix[i] = curr_dist
                    col_min = np.min(distance_matrix, axis=0)  # (1,num_choices)
                    max_ind = np.argmax(col_min)
                    random_ind = max_ind
                    random_seq = msa_subset[random_ind]
                    output.append(list(random_seq))
                    random_seq = np.expand_dims(random_seq, axis=0)
                    msa_subset = np.delete(msa_subset, random_ind, axis=0)
                    distance_matrix = np.delete(distance_matrix, random_ind, axis=1)
        else:
            output = sliced_msa

        output = [''.join(seq) for seq in self.alpha[output]]
        return output