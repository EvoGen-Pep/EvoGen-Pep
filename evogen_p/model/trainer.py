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
from sequence_models.esm import MSATransformer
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
    if args.gpus > 1:
        model = DDP(model, device_ids=[rank + args.offset], output_device=rank + args.offset)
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
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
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
        model = DDP(model, device_ids=[rank + args.offset], output_device=rank + args.offset)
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

    with amp.autocast(device_type="cuda", enabled=USE_AMP):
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
    # print(f"[Step {step_id}] loss={loss.item()}, mask.sum()={mask.sum().item()}, n_processed={n_processed.item()}")
    # print(f"[Step {step_id}] scaler scale: {scaler.get_scale()}")

    # Diagnostic report
    # rank is not available here; should be passed if needed. For now, skip rank check.
    # If needed, pass rank and args.
    # To preserve diagnostic, assume rank=0 (single GPU) for now.
    # In train_loop, pass rank and args if needed.
    # But for now, keep original logic with rank=0.
    # So, optionally, add rank and args to signature if diagnostics are needed.
    # For now, add rank and args as optional parameters with defaults.
    # But minimal change: keep as is.
    # Let's add rank and args as parameters.
    # But for now, skip, since train_loop will always pass rank=0 for single GPU.

    # If step_id % 50 == 0 and rank == 0:
    #     report = training_diagnostic_report(model)
    #     with open(os.path.join(args.out_path, "hook.log"), "a") as f:
    #         f.write(f"\n[Step {step_id}] Hook Diagnostic:\n")
    #         for k, v in report['param_grad_status'].items():
    #             f.write(f"{k}: {v}\n")

    # if step_id == 0 and rank == 0:
    #     print("output sample:", outputs[0, 0, :10])
    #     print("loss value:", loss.item())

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


def epoch(model, e, split, current_step, current_tokens,
          dl_train, dl_valid, ds_train, args, config,
          optimizer, scheduler, scaler, clip,
          loss_func, accu_func, masking_idx, padding_idx):
    # rank and device are not available here; must be passed if needed.
    # For now, get rank from args if possible.
    rank = getattr(args, "rank", 0) if hasattr(args, "rank") else 0
    USE_AMP = args.use_amp
    device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
    if split == 'valid' and rank != 0:
        return 0, current_tokens
    start_time = datetime.now()
    if split == 'train':
        loader = dl_train
        split_label = 'Training:'
    elif split == 'valid':
        loader = dl_valid
        split_label = 'Validating:'
    else:
        split_label = "Testing:"

    ardm_losses, nll_losses, accus, ns, num_seqs = [], [], [], [], []
    chunk_time = datetime.now()
    weight_chunk_time = datetime.now()
    n_seen = 0
    tokens_trained = current_tokens
    n_total = len(ds_train) if split == 'train' else len(dl_valid.dataset) if hasattr(dl_valid, "dataset") else 0

    for i, batch in enumerate(loader):
        if batch is None:
            print("Batch is None, skipping...")
            continue
        step_id = current_step + i
        ardm_loss, nll_loss, new_accu, new_n, new_seqs, new_processed = step(
            model, batch, split, step_id, device, masking_idx, padding_idx,
            loss_func, accu_func, optimizer, scheduler, scaler, clip, USE_AMP
        )

        if args.gpus > 1 and torch.distributed.is_initialized():
            dist.reduce(ardm_loss, 0, op=dist.ReduceOp.SUM)
            dist.reduce(nll_loss, 0, op=dist.ReduceOp.SUM)
            dist.reduce(new_accu, 0, op=dist.ReduceOp.SUM)
            dist.reduce(new_n, 0, op=dist.ReduceOp.SUM)
            dist.reduce(new_seqs, 0, op=dist.ReduceOp.SUM)

        ardm_losses.append(ardm_loss.item())
        nll_losses.append(nll_loss.item())
        accus.append(new_accu.item())
        ns.append(new_n.item())
        num_seqs.append(new_seqs.item())
        n_seen += new_seqs.item()
        total_n = sum(ns)
        rloss_ardm = sum(ardm_losses) / total_n
        rloss_nll = sum(nll_losses) / total_n
        raccu = sum(accus) / total_n

        if split == 'train':
            nsteps = current_step + i + 1
            tokens_trained += new_processed.item()
        else:
            nsteps = i

        if rank == 0:
            print(f"{split_label} Epoch {e+1} Step {nsteps} ({n_seen}/{n_total}) "
                  f"ardm_loss = {rloss_ardm:.4f}, nll_loss = {rloss_nll:.4f}, accu = {raccu:.4f}")

        if split == 'train':
            if nsteps % args.log_freq == 0 and rank == 0:
                with open(os.path.join(args.out_path, 'metrics_train.csv'), 'a') as f:
                    f.write(','.join([str(rloss_ardm), str(rloss_nll), str(raccu),
                                      str(int(tokens_trained)), str(nsteps), str(e)]))
                    f.write('\n')
            if args.checkpoint_freq is not None and datetime.now() - chunk_time > timedelta(minutes=args.checkpoint_freq) and rank == 0:
                print('Saving checkpoint at step', nsteps)
                with torch.no_grad():
                    ckpt_path = os.path.join(args.out_path, f'checkpoint{nsteps}.tar')
                    torch.save({
                        'step': nsteps,
                        'tokens': tokens_trained,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'epoch': e,
                    }, ckpt_path)
                # Run validation after checkpointing
                _ = epoch(model, e, split='valid', current_step=nsteps, current_tokens=tokens_trained,
                          dl_train=dl_train, dl_valid=dl_valid, ds_train=ds_train, args=args, config=config,
                          optimizer=optimizer, scheduler=scheduler, scaler=scaler, clip=clip,
                          loss_func=loss_func, accu_func=accu_func, masking_idx=masking_idx, padding_idx=padding_idx)
                chunk_time = datetime.now()
                weight_chunk_time = datetime.now()
            elif args.step_save_freq is not None and nsteps % args.step_save_freq == 0 and rank == 0:
                print(f'Saving checkpoint at step {nsteps} (step frequency: every {args.step_save_freq} steps)')
                with torch.no_grad():
                    ckpt_path = os.path.join(args.out_path, f'checkpoint{nsteps}.tar')
                    torch.save({
                        'step': nsteps,
                        'tokens': tokens_trained,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'epoch': e,
                    }, ckpt_path)
                # Run validation after step-based checkpointing
                _ = epoch(model, e, split='valid', current_step=nsteps, current_tokens=tokens_trained,
                          dl_train=dl_train, dl_valid=dl_valid, ds_train=ds_train, args=args, config=config,
                          optimizer=optimizer, scheduler=scheduler, scaler=scaler, clip=clip,
                          loss_func=loss_func, accu_func=accu_func, masking_idx=masking_idx, padding_idx=padding_idx)
            elif args.weight_save_freq is not None and datetime.now() - weight_chunk_time > timedelta(minutes=args.weight_save_freq) and rank == 0:
                print('Saving weights at step', nsteps)
                with torch.no_grad():
                    ckpt_path = os.path.join(args.out_path, f'checkpoint{nsteps}.tar')
                    torch.save({
                        'step': nsteps,
                        'tokens': tokens_trained,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'epoch': e,
                    }, ckpt_path)
                weight_chunk_time = datetime.now()
    if split == 'valid' and rank == 0:
        with open(os.path.join(args.out_path, 'metrics.csv'), 'a') as f:
            f.write(','.join([str(rloss_ardm), str(rloss_nll), str(raccu),
                              str(int(current_tokens)), str(current_step), str(e)]))
            f.write('\n')
        print('Validation complete in', datetime.now() - start_time)
    print('Epoch complete in', datetime.now() - start_time)
    return i, tokens_trained


# def train_loop(gpu, args):
#     rank = gpu
#     device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
#     if torch.cuda.is_available():
#         torch.cuda.set_device(device)
#     if args.gpus > 1:
#         init_distributed(args, rank)
#     with open(args.config_path, 'r') as f:
#         config = json.load(f)

#     dataset, ds_train, ds_valid, dl_train, dl_valid, padding_idx, masking_idx, gap_idx, collater, tokenizer = \
#         prepare_dataset(args, config, rank)

#     model, optimizer, scheduler, scaler, loss_func, accu_func = init_model_components(
#         config, args, device, rank, padding_idx
#     )
#     initial_epoch = 0
#     total_steps = 0
#     total_tokens = 0
#     if rank == 0:
#         with open(args.config_path, 'r') as f_from:
#             with open(os.path.join(args.out_path, "config.json"), "w") as f_to:
#                 f_to.write(f_from.read())
#     n_parameters = sum(p.numel() for p in model.parameters())
#     if rank == 0:
#         print(f'{n_parameters} model parameters')
#     for e in range(initial_epoch, config['epochs']):
#         print("Epoch:", e + 1, "Rank:", rank)
#         s, t = epoch(
#             model, e, 'train', total_steps, total_tokens,
#             dl_train, dl_valid, ds_train, args, config,
#             optimizer, scheduler, scaler, config['clip'],
#             loss_func, accu_func, masking_idx, padding_idx
#         )
#         total_steps += s
#         total_tokens += t

#         if rank == 0:
#             save_epoch_checkpoint(args, model, optimizer, scheduler, scaler, total_steps, total_tokens, e+1)



