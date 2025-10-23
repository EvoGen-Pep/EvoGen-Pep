#!/usr/bin/env python3
"""
Unconditional MSA generation using trained model
Use:python unconditional_generator.py --config_path ./configs/config.json \
                                    --model_path ./evogen_p/model/model_weight/evogen_p.tar \
                                    --output_path ./results/unconditional_generated_q_seqs \
                                    --total_sequences 2500 \
                                    --min_seq_len 5 \
                                    --max_seq_len 50 \
                                    --n_sequences 64 \
                                    --device cuda \
"""
import argparse
import os
import json
import random
import torch
import numpy as np
from evogen_p.model.pretrained import load_EVOGEN_P, load_EVODIFF_MSA
from sequence_models.constants import MSA_ALPHABET
# from evodiff.generate_msa import generate_msa
from evogen_p.model.generate import uncondition_generate_msa
from evogen_p.model.utils import save_a3m


def main():
    parser = argparse.ArgumentParser(description="Generate MSA sequences with trained model")
    parser.add_argument('--config_path', type=str, default='./configs/config.json', help='Path to config.json')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model weights')
    parser.add_argument('--output_path', type=str, required=True, help='Output directory folder for results')
    parser.add_argument('--total_sequences', type=int, default=2500, help='Number of MSAs to generate')
    parser.add_argument('--min_seq_len', type=int, default=5, help='Minimum sequence length')
    parser.add_argument('--max_seq_len', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--n_sequences', type=int, default=64, help='Number of sequences per MSA')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for generation')
    parser.add_argument('--seed',  action='store_true',help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    if args.seed:
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
    
    
    print(f"Loading model from: {args.model_path}")
    print(f"Using config: {args.config_path}")
    
    # load shortpepdiff model
    checkpoint = load_EVOGEN_P(args.config_path, args.model_path)
    # load fine-tuned evodiff-msa model
    # checkpoint = load_EVODIFF_MSA(args.config_path, args.checkpoint_path) 
   
    model, collater, tokenizer, scheme = checkpoint
    model.to(args.device)
    model.eval()
    
    # Create output dir if not exists
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # Create CSV file for logging generated sequences
    csv_file = os.path.join(args.output_path, 'generated_q_seqs.csv')
    if not os.path.exists(csv_file):
        with open(csv_file, 'w') as csvf:
            csvf.write("sequence_id,amino_acid_sequence,seq_len\n")
    
    print(f"Starting generation of {args.total_sequences} MSAs...")
    print(f"Sequence length range: {args.min_seq_len}-{args.max_seq_len}")
    print(f"Sequences per MSA: {args.n_sequences}")
    print(f"Output directory: {args.output_path}")
    
    # Generation loop
    for sequence_id in range(1, args.total_sequences + 1):
        if sequence_id % 100 == 0:
            print(f"Generated {sequence_id}/{args.total_sequences} MSAs...")
        
        # Random sequence length
        seq_len = random.randint(args.min_seq_len, args.max_seq_len)
        
        try:
            # Generate MSA
            sample, untokenized = uncondition_generate_msa(
                model,  
                n_sequences=args.n_sequences, 
                seq_length=seq_len,
                device=args.device
            )
            
            # Save results
            save_a3m(sample, untokenized, args.n_sequences, seq_len, sequence_id, args.output_path, csv_file)
                
        except Exception as e:
            print(f"Error generating MSA {sequence_id}: {e}")
            continue
    
    print(f"\nGeneration completed!")
    print(f"Generated {args.total_sequences} MSAs")
    print(f"A3M files saved to: {os.path.join(args.output_path, 'a3m')}")
    print(f"NumPy files saved to: {os.path.join(args.output_path, 'npy')}")
    print(f"Sequence log saved to: {csv_file}")


if __name__ == "__main__":
    main() 