#!/usr/bin/env python3
"""
Conditional MSA generation using trained model
Use:python conditional_generator.py --config_path ./configs/config.json \
                                    --model_path ./evogen_p/model/model_weight/evogen_p.tar \
                                    --output_path ./results/conditional_generated_q_seqs/ \
                                    --input_path ./data/MSA_files \
                                    --min_seq_len 5 \
                                    --max_seq_len 50 \
                                    --batch_size 10 \
                                    --n_sequences 64 \
                                    --selection_type MaxHamming \
                                    --seed \
                                    --fill
"""
import argparse
import os
import random
import torch
import numpy as np
from evogen_p.model.pretrained import load_EVODIFF_MSA, load_EVOGEN_P
from evogen_p.model.utils import get_info_from_a3m
from evogen_p.model.generate import condition_generate_msa   
from tqdm import tqdm



def main():
    parser = argparse.ArgumentParser(description="Generate MSA sequences with trained model")
    parser.add_argument('--config_path', type=str, default='./configs/config.json', help='Path to config.json')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_path', type=str, required=True, help='Output directory folder for results')
    parser.add_argument('--input_path', type=str, required=True,help='The path to the directory folder containing MSA files')
    parser.add_argument('--min_seq_len', type=int, default=5, help='Minimum sequence length')
    parser.add_argument('--max_seq_len', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size for generation')
    parser.add_argument('--n_sequences', type=int, default=64, help='Number of sequences per MSA')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for generation')
    parser.add_argument('--selection_type', type=str, default='MaxHamming', 
                       choices=['MaxHamming', 'random'], help='MSA selection strategy')
    parser.add_argument('--seed', action='store_true',help='Random seed for reproducibility')
    parser.add_argument('--fill', action='store_true',help='Fill non-query masks for multi-sequence inputs; single-sequence inputs are always filled')
    
    args = parser.parse_args()
    if args.n_sequences < 2:
        parser.error("--n_sequences must be at least 2 for conditional generation")
    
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
    csv_file = os.path.join(args.output_path, 'conditional_generated_q_seqs.csv')
    # middle_csv_file = os.path.join(args.output_path, 'middle_conditional_generated_q_seqs.csv')
    if not os.path.exists(csv_file):
        with open(csv_file, 'w') as csvf:
            csvf.write("sequence_id,filename,depth,ref_seq,ref_len,amino_acid_sequence,seq_len\n")
    

    print(f"Sequence length range: {args.min_seq_len}-{args.max_seq_len}")
    print(f"Generated Sequences per MSA: {args.batch_size}")
    print(f"Output directory: {args.output_path}")
    
    # Loop through each file in the directory
    msa_files = [f for f in os.listdir(args.input_path) if f.endswith('.a3m')]
    for file_index, filename in enumerate(tqdm(msa_files, desc="MSA Files", position=0)):
        if filename.endswith(".a3m"):
            path_to_msa = os.path.join(args.input_path, filename)
            MSA_depth, reference_length, reference_sequence = get_info_from_a3m(path_to_msa)
            n_sequences = min(args.n_sequences, 64)

            if args.batch_size is not None:
                curr_batch_size = args.batch_size
            else:
                curr_batch_size = max(MSA_depth * 10, 10)

            # Run the model with random seq_length each time
            for sequence_id in tqdm(range(curr_batch_size),desc=f"Batch for file_{file_index+1}", position=1, leave=False):
                sequence_id = sequence_id + 1
                curr_id = sequence_id + curr_batch_size * file_index
                seq_length = random.randint(args.min_seq_len, args.max_seq_len)
                selection_type = args.selection_type  # MSA subsampling scheme
                # Running the model (Note: Ensure 'model' and 'tokenizer' are defined)
                mark = True
                while mark:
                    try:
                        clean_generated_sequence, generated_length = condition_generate_msa(
                            path_to_msa, model, n_sequences=n_sequences, seq_length=seq_length, selection_type=selection_type,device=args.device,fill=args.fill)
                        with open(csv_file, mode='a') as csvf:
                                        csvf.write(f"seq_{curr_id},{filename},{MSA_depth},{reference_sequence},{reference_length},{clean_generated_sequence},{generated_length}\n")
                    except KeyError as e:
                        print(f'[ERR]')
                        continue
                    except RuntimeError as e:
                        mark = False
                        print(f'[RERR]')
                        break
                    break
                if mark is False:
                    break
               
                    

        
    print(f"\nGeneration completed!")
    print(f"Sequence log saved to: {csv_file}")
    


if __name__ == "__main__":
    main() 