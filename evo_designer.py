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
import os,sys
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, proj_root)
import random
import torch
import numpy as np
from evogen_p.model.pretrained  import load_EVODIFF_MSA, load_EVOGEN_P
from evogen_p.model.utils import get_info_from_a3m
from evogen_p.model.generate import evo_designer_generate_msa  
from tqdm import tqdm



def main():
    parser = argparse.ArgumentParser(description="Generate MSA sequences with trained model")
    parser.add_argument('--config_path', type=str, default='../configs/config.json', help='Path to config.json')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_path', type=str, required=True, help='Output directory folder for results')
    parser.add_argument('--input_path', type=str, required=True,help='The path to the MSA file')
    # parser.add_argument('--min_seq_len', type=int, default=5, help='Minimum sequence length')
    # parser.add_argument('--max_seq_len', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--position', type=str, required=True,help='A single index "42" or comma-separated "10,20,30"')
    # parser.add_argument('--batch_size', type=int, default=10, help='Batch size for generation')
    parser.add_argument('--n_sequences', type=int, default=64, help='Number of sequences per MSA')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for generation')
    parser.add_argument('--selection_type', type=str, default='MaxHamming', 
                       choices=['MaxHamming', 'random'], help='MSA selection strategy')
    parser.add_argument('--seed', action='store_true',help='Random seed for reproducibility')
    parser.add_argument('--fill', action='store_true',help='Fill non-query masks')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    if args.seed:
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)

    positions = [int(x) for x in args.position.split(',')]
    print(f"Loading model from: {args.model_path}")
    print(f"Using config: {args.config_path}")
    
    # load shortpepdiff model
    checkpoint = load_EVOGEN_P(args.config_path, args.model_path)
    # load fine-tuned evodiff-msa model
    # checkpoint = load_EVODIFF_MSA(args.config_path, args.checkpoint_path) 
   
    model, collater, tokenizer, scheme = checkpoint
    model.to(args.device)
    model.eval()
    
    # Create CSV file for logging generated sequences
    os.makedirs(args.output_path, exist_ok=True)
    csv_file = os.path.join(args.output_path, 'evo_designer_generated_q_seqs.csv')
    if not os.path.exists(csv_file):
        with open(csv_file, 'w') as csvf:
            csvf.write("rank_id,filename,depth,ref_seq,ref_len,amino_acid_sequence,seq_len,position\n")
 
    
    path_to_msa = os.path.join(args.input_path)
    MSA_depth, reference_length, reference_sequence = get_info_from_a3m(path_to_msa)
    n_sequences = min(args.n_sequences, 64)
    # Run the model with random seq_length each time
    selection_type = args.selection_type  # MSA subsampling scheme
    # Running the model (Note: Ensure 'model' and 'tokenizer' are defined)
    mark = True
    while mark:
        try:
            seqs, seq_lens = evo_designer_generate_msa(
                path_to_msa, model, positions, n_sequences=n_sequences, seq_length=reference_length, selection_type=selection_type,device=args.device,fill=args.fill)
            with open(csv_file, 'a') as csvf:
                for beam_id, (seq, length) in enumerate(zip(seqs, seq_lens), start=1):
                    csvf.write(",".join([
                        str(beam_id),
                        os.path.basename(path_to_msa),
                        str(MSA_depth),
                        reference_sequence,
                        str(reference_length),
                        seq,
                        str(length),
                        args.position
                    ]) + "\n")
        except KeyError as e:
            print(f'[ERR]')
            continue
        except RuntimeError as e:
            mark = False
            print(f'[RERR]')
            break
        break

               
                    

        
    print(f"\nGeneration completed!")
    print(f"Sequence log saved to: {csv_file}")
    


if __name__ == "__main__":
    main() 