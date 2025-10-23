import torch
import argparse
import evodiff
import os
import numpy as np
from tqdm import tqdm
import pathlib
import glob
from evodiff.data import A3MMSADataset, IDRDataset
from torch.utils.data import Subset
from torch.utils.data import DataLoader
import torch
from sequence_models.collaters import MSAAbsorbingCollater
from evodiff.collaters import D3PMCollaterMSA
from sequence_models.constants import MSA_ALPHABET
from evodiff.utils import Tokenizer
import warnings
import re
from sequence_models.constants import PROTEIN_ALPHABET, trR_ALPHABET, PAD, GAP
from sequence_models.utils import parse_fasta
from scipy.spatial.distance import hamming, cdist

def get_info_from_a3m(path_to_msa):
    with open(path_to_msa, 'r') as file:
        msa_content = file.read()
        reference_sequence = re.search(r"^>[^\n]*\n([^>]*)", msa_content, re.MULTILINE).group(1).replace('\n', '')
        reference_length = len(reference_sequence)
        sequences = [line.strip() for line in file if line.startswith(">")]
        n_sequences = len(sequences)
        MSA_depth= n_sequences
    return MSA_depth, reference_length, reference_sequence

def save_a3m(sample,untokenized, n_sequences,seq_len,sequence_id, out_path, csv_file):
    os.makedirs(out_path, exist_ok=True)
    os.makedirs(os.path.join(out_path, 'a3m'), exist_ok=True)
    os.makedirs(os.path.join(out_path, 'npy'), exist_ok=True)
    for count, msa in enumerate(untokenized):
        # Save A3M format
        a3m_filename = os.path.join(out_path, f'a3m/generated_msa_{sequence_id}.a3m')
        with open(a3m_filename, 'w') as f:
            for seq_idx in range(n_sequences):
                seq_start = seq_idx * seq_len
                seq_end = (seq_idx + 1) * seq_len
                seq_string = str(msa[0][seq_start:seq_end]).replace('!', '')
                
                if seq_idx == 0:
                    # First sequence is the query
                    f.write(f">query_{sequence_id}\n{seq_string}\n")
                    # Log query sequence to CSV
                    with open(csv_file, mode='a') as csvf:
                        csvf.write(f"seq_{sequence_id},{seq_string},{seq_len}\n")
                else:
                    # Other sequences are homologs
                    f.write(f">homolog_{seq_idx}\n{seq_string}\n")
        
        # Save raw numpy array
        np.save(
            os.path.join(out_path, f'npy/generated_msa_{sequence_id}.npy'), 
            np.array(sample.cpu())
                    )

def training_diagnostic_report(model):
    report = {'param_grad_status': {}}
    for name, param in model.named_parameters():
        if param.requires_grad:
            grad = param.grad
            report['param_grad_status'][name] = (
                "None" if grad is None else f"{torch.norm(grad).item():.6f}"
            )
    return report

def freeze_model_layers(model: torch.nn.Module, freeze_layers: int) -> torch.nn.Module:
    """
    Freeze the first N transformer layers, supporting plain, DDP, and LoRA-wrapped models.
    """
    def resolve_raw_model(m):
        if hasattr(m, 'base_model') and hasattr(m.base_model, 'model'):
            return m.base_model.model  # LoRA wrapper
        if isinstance(m, torch.nn.parallel.DistributedDataParallel):
            return m.module  # DDP
        return m

    raw_model = resolve_raw_model(model)

    if hasattr(raw_model, 'layers') and isinstance(raw_model.layers, torch.nn.ModuleList):
        print(f"Freezing the first {freeze_layers} layers of the model.")
        for idx, layer in enumerate(raw_model.layers):
            for param in layer.parameters():
                param.requires_grad = (idx >= freeze_layers)
    else:
        raise ValueError("Model does not have a recognizable 'layers' structure to freeze.")

    # if torch.distributed.get_rank() == 0 or not torch.distributed.is_initialized():
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:  
        print("\n[Freeze Layer Summary]")
        for name, param in raw_model.named_parameters():
            print(f"{name}: requires_grad={param.requires_grad}")

    return model



                   
def get_info_from_a3m(path_to_msa):
    with open(path_to_msa, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    MSA_depth = len(lines) // 2
    reference_sequence = lines[1] if len(lines) > 1 else ""
    reference_length = len(reference_sequence)
    return MSA_depth, reference_length, reference_sequence

def save_a3m(sample,untokenized, n_sequences,seq_len,sequence_id, out_path, csv_file):
    os.makedirs(out_path, exist_ok=True)
    os.makedirs(os.path.join(out_path, 'a3m'), exist_ok=True)
    os.makedirs(os.path.join(out_path, 'npy'), exist_ok=True)
    for count, msa in enumerate(untokenized):
        # Save A3M format
        a3m_filename = os.path.join(out_path, f'a3m/generated_msa_{sequence_id}.a3m')
        with open(a3m_filename, 'w') as f:
            for seq_idx in range(n_sequences):
                seq_start = seq_idx * seq_len
                seq_end = (seq_idx + 1) * seq_len
                seq_string = str(msa[0][seq_start:seq_end]).replace('!', '')
                
                if seq_idx == 0:
                    # First sequence is the query
                    f.write(f">query_{sequence_id}\n{seq_string}\n")
                    # Log query sequence to CSV
                    with open(csv_file, mode='a') as csvf:
                        csvf.write(f"seq_{sequence_id},{seq_string},{seq_len}\n")
                else:
                    # Other sequences are homologs
                    f.write(f">homolog_{seq_idx}\n{seq_string}\n")
        
        # Save raw numpy array
        np.save(
            os.path.join(out_path, f'npy/generated_msa_{sequence_id}.npy'), 
            np.array(sample.cpu())
                    )