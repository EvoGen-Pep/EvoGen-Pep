#!/usr/bin/env python3
import argparse
import numpy as np
import torch
import torch.multiprocessing as mp
import json
import os
import evogen_p.model.trainer as trainer
from torch.utils.data import DataLoader
from sequence_models.samplers import SortishSampler, ApproxBatchSampler
from evodiff.utils import Tokenizer
from sequence_models.collaters import MSAAbsorbingCollater
from sequence_models.constants import MSA_ALPHABET
import evogen_p.model.utils as utils

def main():
    torch.manual_seed(1)
    np.random.seed(1)

    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True, help='Path to your training config')
    parser.add_argument('--checkpoint_path', type=str, required=True,  help='Path to the pretrained MSA checkpoint tar (state_dict)')
    parser.add_argument('--out_path', type=str, default='/tmp/')
    parser.add_argument('-g','--gpus', type=int, default=1)
    parser.add_argument('--dataset', type=str, required=True, help='Path to the dataset directory containing .a3m files')
    parser.add_argument('--selection_type', type=str, default='MaxHamming')
    parser.add_argument('--weight_save_freq', type=float, default=None)
    parser.add_argument('--checkpoint_freq', type=float, default=None)
    parser.add_argument('--step_save_freq', type=int, default=None, help='Save checkpoint every N steps (optional)')
    parser.add_argument('--log_freq', type=float, default=1)
    parser.add_argument('--decay', action='store_true')
    parser.add_argument('-sd', '--state_dict', default=None)
    parser.add_argument('-off', '--offset', default=0, type=int, help='Number of GPU devices to skip')
    parser.add_argument('--use_amp', action='store_true', help='Enable Automatic Mixed Precision (AMP)')
    parser.add_argument('--freeze_layers', type=int, default=0,
                    help='Number of initial Transformer layers to freeze (default: 0 = train all layers)')
    args = parser.parse_args()
    trainer.validate_devices(args)
    os.makedirs(args.out_path, exist_ok=True)

    if args.gpus > 1:
        mp.spawn(train_loop, nprocs=args.gpus, args=(args,))
    else:
        train_loop(0, args)


def prepare_dataset(args, config, rank):
    """Load and prepare the dataset, train/validation splits, and DataLoaders."""
    dataset = trainer.init_CustomA3MMSADataset(args, config)
    collater = MSAAbsorbingCollater(alphabet=MSA_ALPHABET)
    tokenizer = Tokenizer()
    masking_idx = tokenizer.mask_id
    gap_idx = tokenizer.gap_id
    padding_idx = tokenizer.pad_id


    # Train/validation split
    train_size = len(dataset)
    random_ind = np.random.default_rng(1).choice(train_size, train_size - 10000, replace=False)
    ds_train = torch.utils.data.Subset(dataset, random_ind)
    ds_valid = None
    if rank == 0:
        val_ind = np.delete(np.arange(train_size), random_ind)
        ds_valid = torch.utils.data.Subset(dataset, val_ind)

    # Train DataLoader
    metadata   = np.array(dataset.lengths)
    len_train  = np.minimum(metadata[ds_train.indices], config['max_seq_len'])
    train_sampler = ApproxBatchSampler(
        SortishSampler(len_train, config['bucket_size'], num_replicas=args.gpus, rank=rank),
        config['max_tokens'], config['max_batch_size'],
        len_train, max_square_tokens=config['max_square_tokens'], msa_depth=config['n_sequences']
    )
    dl_train = DataLoader(
        ds_train,
        batch_sampler=train_sampler,
        collate_fn=collater,
        num_workers=8
    )

    # Validation DataLoader
    dl_valid = None
    if rank == 0 and ds_valid is not None:
        len_valid = np.minimum(metadata[ds_valid.indices], config['max_seq_len'])
        valid_sampler = ApproxBatchSampler(
            SortishSampler(len_valid, config['bucket_size'], num_replicas=1, rank=0),
            config['max_tokens'], config['max_batch_size'],
            len_valid, max_square_tokens=config['max_square_tokens'], msa_depth=config['n_sequences']
        )
        dl_valid = DataLoader(
            ds_valid,
            batch_sampler=valid_sampler,
            collate_fn=collater,
            num_workers=8
        )

    return dataset, ds_train, ds_valid, dl_train, dl_valid, padding_idx, masking_idx, gap_idx,

def train_loop(gpu, args):
    rank = gpu
    device = trainer.worker_device(rank, args.offset)
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    if args.gpus > 1:
        trainer.init_distributed(args, rank)
    try:
        with open(args.config_path, 'r') as f:
            config = json.load(f)

        dataset, ds_train, ds_valid, dl_train, dl_valid, padding_idx, masking_idx, gap_idx = \
            prepare_dataset(args, config, rank)

        model, optimizer, scheduler, scaler, loss_func, accu_func = trainer.init_MSA_OA_DM_MAXSUB(
            config_path=args.config_path, checkpoint_path=args.checkpoint_path, device=device, rank=rank, args=args, padding_idx=padding_idx
        )

        initial_epoch = 0
        total_steps = 0
        total_tokens = 0

        if rank == 0:
            with open(args.config_path, 'r') as f_from:
                with open(os.path.join(args.out_path, "config.json"), "w") as f_to:
                    f_to.write(f_from.read())
        n_parameters = sum(p.numel() for p in model.parameters())
        if rank == 0:
            print(f'{n_parameters} model parameters')
        for e in range(initial_epoch, config['epochs']):
            dl_train.batch_sampler.sampler.set_epoch(e)
            print("Epoch:", e + 1, "Rank:", rank)
            s, t = trainer.epoch(
                model, e, 'train', total_steps, total_tokens,
                dl_train, dl_valid, ds_train, args, config,
                optimizer, scheduler, scaler, config['clip'],
                loss_func, accu_func, masking_idx, padding_idx, rank=rank, device=device
            )
            total_steps += s
            total_tokens = t

            if rank == 0:
                trainer.save_epoch_checkpoint(args, model, optimizer, scheduler, scaler, total_steps, total_tokens, e+1)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
