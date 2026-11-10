#!/usr/bin/env python3

import os
from datetime import datetime, timedelta
import torch
from torch import amp
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from evodiff.utils import Tokenizer
from evogen_p.model.pretrained import MSATransformer
from sequence_models.constants import MSA_ALPHABET, MSA_PAD, MASK
from sequence_models.losses import MaskedCrossEntropyLossMSA
from evodiff.metrics import MaskedAccuracyMSA
from sequence_models.utils import warmup, transformer_lr
from evogen_p.model.collaters import PerSampleMaskCollater
from evogen_p.model.data import MaskedA3MMSADataset, Custom3MMSADataset
import json

def init_collater_and_tokenizer():
    """
    Initialize and return tokenizer, collater, and special token indices.
    """
    tokenizer = Tokenizer()
    collater = PerSampleMaskCollater(alphabet=MSA_ALPHABET)
    padding_idx = tokenizer.pad_id
    masking_idx = tokenizer.mask_id
    gap_idx = tokenizer.gap_id
    return tokenizer, collater, padding_idx, masking_idx, gap_idx

def init_MaskedA3MMSADataset(args, config):
    """
    Load and return the MaskedA3MMSADataset based on args and config.
    """
    data_dir = os.path.join(args.dataset, '')
    if config.get('dataset', 'MSA') != 'MSA':
        raise ValueError(f"Unsupported dataset: {config.get('dataset')}")
    return MaskedA3MMSADataset(
        args.selection_type,
        config['n_sequences'],
        config['max_seq_len'],
        data_dir=data_dir,
        min_depth=config.get('min_depth', 64),
        mask_map_json=args.mask_map
    )
def init_CustomA3MMSADataset(args, config):
    """
    Load and return the CustomA3MMSADataset based on args and config.
    """
    data_dir = os.path.join(args.dataset, '')
    if config.get('dataset', 'MSA') != 'MSA':
        raise ValueError(f"Unsupported dataset: {config.get('dataset')}")
    return Custom3MMSADataset(
        args.selection_type,
        config['n_sequences'],
        config['max_seq_len'],
        data_dir=data_dir,
        min_depth=config.get('min_depth', 64)
    )

def init_MSA_OA_DM_MAXSUB(config_path: str, checkpoint_path: str, device, rank, args, padding_idx):
    """
    Initialize the MSA_OA_DM_MAXSUB model, collater, tokenizer, and scheme.
    Returns the same values as the original MSA_OA_DM_MAXSUB function.
    """
    # Load model and tokenizer from checkpoint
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
    # collater = MSAAbsorbingCollater(alphabet=MSA_ALPHABET)
    scheme = 'mask'
    model = model.to(device)
    from evogen_p.model.utils import freeze_model_layers
    model = freeze_model_layers(model, args.freeze_layers)
    if args.gpus > 1:
        model = DDP(model, device_ids=[device.index], output_device=device.index)
    optimizer = Adam(model.parameters(), lr=config['lr'])
    if args.decay:
        scheduler = LambdaLR(optimizer, transformer_lr(config['warmup']) if args.decay else warmup(config['warmup']))
    else:
        scheduler = LambdaLR(optimizer, warmup(config['warmup']))
    scaler = amp.GradScaler(enabled=args.use_amp) 
    loss_fn = MaskedCrossEntropyLossMSA(ignore_index=padding_idx)
    accu_fn = MaskedAccuracyMSA()
    return model, optimizer, scheduler, scaler, loss_fn, accu_fn

def init_distributed(args, rank):
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')
    dist.init_process_group(backend='nccl', init_method='env://', world_size=args.gpus, rank=rank)


def init_model_components(config, args, device, rank, padding_idx):
    """
    Initialize model, optimizer, scheduler, and scaler.
    """
    model = MSATransformer(
        config['d_embed'], config['d_hidden'],
        config['n_layers'], config['n_heads'],
        use_ckpt=True,
        n_tokens=len(MSA_ALPHABET),
        padding_idx=MSA_ALPHABET.index(MSA_PAD),
        mask_idx=MSA_ALPHABET.index(MASK)
    ).to(device)
    if args.gpus > 1:
        model = DDP(model, device_ids=[device.index], output_device=device.index)
    optimizer = Adam(model.parameters(), lr=config['lr'])
    scheduler = LambdaLR(
        optimizer,
        transformer_lr(config['warmup']) if args.decay else warmup(config['warmup'])
    )
    scaler = amp.GradScaler(enabled=args.use_amp)
    # initialize loss and accuracy
    loss_fn = MaskedCrossEntropyLossMSA(ignore_index=padding_idx)
    accu_fn = MaskedAccuracyMSA()
    return model, optimizer, scheduler, scaler, loss_fn, accu_fn

def step(model, batch, split, step_id, device, masking_idx, padding_idx,
         loss_func, accu_func, optimizer, scheduler, scaler, clip, USE_AMP):
    src, tgt, mask = batch
    mask = mask.to(device)
    src = src.to(device)
    tgt = tgt.to(device)
    input_mask = (src != masking_idx).float()
    nonpad_mask = (src != padding_idx).float()
    n_tokens = mask.sum()
    if n_tokens == 0:
        raise ValueError("Number of tokens is 0!")
    n_processed = input_mask.sum()

    with amp.autocast(device_type=device.type, enabled=USE_AMP):
        outputs = model(src)
        # print(f"[Step {step_id}] outputs.requires_grad = {outputs.requires_grad}")
        ce_loss, nll_loss = loss_func(outputs, tgt, mask, nonpad_mask)
        loss = ce_loss
        accu = accu_func(outputs, tgt, mask) * n_tokens

    if split == 'train':
        optimizer.zero_grad()
        if USE_AMP:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()
            skip_scheduler = (scale > scaler.get_scale())
            if not skip_scheduler:
                scheduler.step()
        else:
            loss.backward()
            clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            scheduler.step()
    if torch.isnan(loss):
        print("[NaN DETECTED] in loss!")
        print("src:", src)
        print("tgt:", tgt)
        print("mask:", mask)
        raise RuntimeError("Loss is NaN")

    n_seqs = torch.tensor(len(src), device=device)
    return loss, nll_loss, accu, n_tokens, n_seqs, n_processed

def save_epoch_checkpoint(args, model, optimizer, scheduler, scaler, total_steps, total_tokens, epoch):
    """Save a checkpoint at the end of a training epoch."""
    ckpt_path = os.path.join(args.out_path, f'checkpoint_epoch{epoch}.tar')
    print(f'Auto-saving checkpoint at end of epoch {epoch}: {ckpt_path}')
    with torch.no_grad():
        torch.save({
            'step': total_steps,
            'tokens': total_tokens,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'epoch': epoch,
        }, ckpt_path)
    print(f'Checkpoint saved: {ckpt_path}')


def validate_devices(args):
    if args.gpus < 1 or args.offset < 0:
        raise ValueError("--gpus must be positive and --offset must be nonnegative")
    if torch.cuda.is_available():
        if args.offset + args.gpus > torch.cuda.device_count():
            raise ValueError("--offset + --gpus exceeds the number of visible CUDA devices")
    elif args.gpus != 1 or args.offset != 0 or args.use_amp:
        raise ValueError("Multiple GPUs, --offset and --use_amp require CUDA")


def worker_device(rank, offset):
    return torch.device(f"cuda:{rank + offset}" if torch.cuda.is_available() else "cpu")


def _batches(loader, device, distributed):
    sentinel = object()
    iterator = iter(loader)
    while True:
        batch = next(iterator, sentinel)
        available = batch is not sentinel
        usable = available and batch is not None and bool(batch[2].sum() > 0)
        flags = torch.tensor([int(available), int(usable)], device=device)
        if distributed:
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
        if not flags[0].item():
            break
        if flags[1].item():
            yield batch


def epoch(model, e, split, current_step, current_tokens,
          dl_train, dl_valid, ds_train, args, config,
          optimizer, scheduler, scaler, clip,
          loss_func, accu_func, masking_idx, padding_idx, *, rank, device):
    """Return successful step count and cumulative token count."""
    if split not in ('train', 'valid'):
        raise ValueError(f"Unsupported split: {split}")
    if split == 'valid' and rank != 0:
        return 0, current_tokens
    # Rank-zero validation must bypass DDP forward hooks/collectives.
    active_model = model.module if split == 'valid' and isinstance(model, DDP) else model
    previous_mode = active_model.training
    active_model.train(split == 'train')
    try:
        with torch.set_grad_enabled(split == 'train'):
            return _epoch(active_model, e, split, current_step, current_tokens,
                          dl_train, dl_valid, ds_train, args, config,
                          optimizer, scheduler, scaler, clip, loss_func, accu_func,
                          masking_idx, padding_idx, rank=rank, device=device)
    finally:
        active_model.train(previous_mode)


def _epoch(model, e, split, current_step, current_tokens,
           dl_train, dl_valid, ds_train, args, config,
           optimizer, scheduler, scaler, clip,
           loss_func, accu_func, masking_idx, padding_idx, *, rank, device):
    distributed = split == 'train' and dist.is_initialized() and dist.get_world_size() > 1
    loader = dl_train if split == 'train' else dl_valid
    if loader is None:
        return 0, current_tokens
    chunk_time = weight_chunk_time = datetime.now()
    totals = [0.0] * 5
    steps = 0
    tokens_trained = current_tokens
    for batch in _batches(loader, device, distributed):
        values = step(model, batch, split, current_step + steps, device,
                      masking_idx, padding_idx, loss_func, accu_func,
                      optimizer, scheduler, scaler, clip, args.use_amp)
        metrics = torch.stack([value.detach().to(dtype=torch.float64) for value in values])
        if distributed:
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        loss, nll, accuracy, tokens, sequences, processed = metrics.tolist()
        totals = [a + b for a, b in zip(totals, [loss, nll, accuracy, tokens, sequences])]
        steps += 1
        if split == 'train':
            tokens_trained += processed
        nsteps = current_step + steps
        averages = [totals[j] / totals[3] for j in range(3)]
        if rank == 0:
            print(f"{split}: Epoch {e+1} Step {nsteps} loss={averages[0]:.4f} "
                  f"nll={averages[1]:.4f} accuracy={averages[2]:.4f}")
        if split != 'train':
            continue
        if rank == 0 and nsteps % args.log_freq == 0:
            with open(os.path.join(args.out_path, 'metrics_train.csv'), 'a') as f:
                f.write(','.join(map(str, [*averages, int(tokens_trained), nsteps, e])) + '\n')

        # Only rank 0 decides wall-clock triggers; broadcast before branching so
        # every rank pauses at the same step for checkpointing and validation.
        action = torch.zeros(1, dtype=torch.long, device=device)
        if rank == 0:
            now = datetime.now()
            if ((args.checkpoint_freq is not None and
                 now - chunk_time > timedelta(minutes=args.checkpoint_freq)) or
                (args.step_save_freq is not None and nsteps % args.step_save_freq == 0)):
                action[0] = 2
            elif (args.weight_save_freq is not None and
                  now - weight_chunk_time > timedelta(minutes=args.weight_save_freq)):
                action[0] = 1
        if distributed:
            dist.broadcast(action, src=0)
        if action.item():
            if rank == 0:
                torch.save({
                    'step': nsteps, 'tokens': tokens_trained,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(), 'epoch': e,
                }, os.path.join(args.out_path, f'checkpoint{nsteps}.tar'))
                if action.item() == 2:
                    epoch(model, e, 'valid', nsteps, tokens_trained,
                          dl_train, dl_valid, ds_train, args, config,
                          optimizer, scheduler, scaler, clip, loss_func, accu_func,
                          masking_idx, padding_idx, rank=rank, device=device)
            if distributed:
                dist.barrier()
            weight_chunk_time = datetime.now()
            if action.item() == 2:
                chunk_time = weight_chunk_time
    if split == 'valid' and rank == 0 and steps:
        with open(os.path.join(args.out_path, 'metrics.csv'), 'a') as f:
            f.write(','.join(map(str, [*averages, int(current_tokens), current_step, e])) + '\n')
    return steps, tokens_trained
