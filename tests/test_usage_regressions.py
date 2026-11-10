"""Regression coverage for documented commands, conditioning and DDP control flow."""
import importlib
import json
import re
import shlex
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from evogen_p.model import generate, trainer
from evogen_p.model.pretrained import MSATransformer
from sequence_models.constants import MSA_ALPHABET, MSA_PAD, MASK

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('script', ['unconditional_generator.py', 'conditional_generator.py', 'evo_designer.py'])
def test_readme_generation_commands_parse(script, monkeypatch):
    blocks = re.findall(r'```bash\n(.*?)```', (ROOT / 'README.md').read_text(), re.S)
    block = next(b for b in blocks if 'uv run ' + script in b)
    command = block.strip().replace('\\\n', '')
    assert len(command.splitlines()) == 1, 'Missing shell continuation'
    argv = shlex.split(command)[3:]
    module = importlib.import_module(script[:-3])
    class Parsed(Exception):
        pass
    def stop_before_loading(*args, **kwargs):
        raise Parsed
    monkeypatch.setattr(module, 'load_EVOGEN_P', stop_before_loading)
    monkeypatch.setattr(sys, 'argv', [script, *argv])
    with pytest.raises(Parsed):
        module.main()
    if '--input_path' in argv:
        path = ROOT / argv[argv.index('--input_path') + 1]
        assert path.is_file() if script == 'evo_designer.py' else path.is_dir()


class RecordingGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.tokenizer = generate.Tokenizer()

    def forward(self, tokens):
        self.inputs.append(tokens.detach().clone())
        out = torch.full((*tokens.shape, len(MSA_ALPHABET)), -100.0)
        out[..., 0] = 100.0
        # The filler must never sample mask even if a model scores it highest.
        out[..., self.tokenizer.mask_id] = 200.0
        return out


def test_single_query_is_retained_until_homologs_are_filled(tmp_path):
    path = tmp_path / 'single.a3m'
    path.write_text('>query\nAC\n')
    model = RecordingGenerator()
    sequence, length = generate.condition_generate_msa(
        str(path), model, n_sequences=3, seq_length=2, device='cpu', fill=False)
    query = torch.tensor(model.tokenizer.tokenizeMSA('AC'))
    mask = model.tokenizer.mask_id
    # Four homolog positions are filled before either query position is masked.
    assert len(model.inputs) == 6
    assert all(torch.equal(t[0, 0], query) for t in model.inputs[:4])
    assert (model.inputs[4][0, 0] == mask).all()
    assert not (model.inputs[4][0, 1:] == mask).any()
    assert length == len(sequence) == 2


def test_existing_homologs_are_preserved_without_fill(tmp_path):
    path = tmp_path / 'two.a3m'
    path.write_text('>query\nAC\n>homolog\nDE\n')
    model = RecordingGenerator()
    generate.condition_generate_msa(str(path), model, n_sequences=2,
                                   seq_length=2, device='cpu', fill=False)
    assert len(model.inputs) == 2
    expected = torch.tensor(model.tokenizer.tokenizeMSA('DE'))
    assert all(torch.equal(t[0, 1], expected) for t in model.inputs)


def test_no_room_for_homolog_is_rejected():
    with pytest.raises(ValueError, match='n_sequences >= 2'):
        generate.condition_generate_msa('unused', RecordingGenerator(), n_sequences=1)


def test_small_real_transformer_single_query_generation(tmp_path):
    torch.manual_seed(1)
    path = tmp_path / 'single.a3m'
    path.write_text('>query\nAC\n')
    model = MSATransformer(16, 32, 1, 2, use_ckpt=False,
                           n_tokens=len(MSA_ALPHABET),
                           padding_idx=MSA_ALPHABET.index(MSA_PAD),
                           mask_idx=MSA_ALPHABET.index(MASK)).eval()
    sequence, length = generate.condition_generate_msa(
        str(path), model, n_sequences=2, seq_length=2, device='cpu', fill=False)
    assert len(sequence) == length == 2


def test_cuda_rank_offset_and_device_validation(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 4)
    assert trainer.worker_device(1, 2) == torch.device('cuda:3')
    trainer.validate_devices(SimpleNamespace(gpus=2, offset=2, use_amp=False))
    with pytest.raises(ValueError, match='visible CUDA'):
        trainer.validate_devices(SimpleNamespace(gpus=3, offset=2, use_amp=False))


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(5, 5)
        self.events = []

    def forward(self, src):
        self.events.append((self.training, torch.is_grad_enabled()))
        return self.embedding(src)


def loss_fn(outputs, target, mask, nonpad):
    loss = torch.nn.functional.cross_entropy(outputs.reshape(-1, 5), target.reshape(-1), reduction='sum')
    return loss, loss.detach().clone()


def accuracy_fn(outputs, target, mask):
    return (outputs.argmax(-1) == target).float().mean()


def ddp_worker(rank, rendezvous, output, trigger):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        model = DDP(ToyModel())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        scaler = torch.amp.GradScaler(enabled=False)
        args = SimpleNamespace(gpus=2, use_amp=False, out_path=output, log_freq=1,
                               checkpoint_freq=-1 if trigger == 'time' else None,
                               step_save_freq=1 if trigger == 'step' else None,
                               weight_save_freq=-1 if trigger == 'weight' else None)
        batch = (torch.ones((1, 2, 3), dtype=torch.long),
                 torch.zeros((1, 2, 3), dtype=torch.long), torch.ones((1, 2, 3)))
        # Rank 1 rejects the first batch and exhausts one batch before rank 0.
        train_batches = [batch] * 4 if rank == 0 else [None, batch, batch]
        valid_batches = [batch] if rank == 0 else None
        steps, tokens = trainer.epoch(
            model, 0, 'train', 0, 0, train_batches, valid_batches, range(4), args, {},
            optimizer, scheduler, scaler, 1.0, loss_fn, accuracy_fn, 4, 3,
            rank=rank, device=torch.device('cpu'))
        assert steps == 2 and tokens == 24
        assert model.module.training
        valid_events = [event for event in model.module.events if not event[0]]
        expected_validations = 2 if rank == 0 and trigger != 'weight' else 0
        assert len(valid_events) == expected_validations
        assert all(not grad for _, grad in valid_events)
        Path(output, f'rank{rank}.json').write_text(json.dumps({'steps': steps, 'tokens': tokens}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('trigger', ['step', 'time', 'weight'])
def test_real_two_process_ddp_checkpoint_and_validation(tmp_path, trigger):
    ctx = mp.spawn(ddp_worker, args=((tmp_path / 'rendezvous').as_uri(), str(tmp_path), trigger),
                   nprocs=2, join=False)
    deadline = time.monotonic() + 90
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail('DDP workers did not complete within 90 seconds')
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    assert (tmp_path / 'rank0.json').read_text() == (tmp_path / 'rank1.json').read_text()
    assert (tmp_path / 'checkpoint2.tar').is_file()
    if trigger != 'weight':
        assert len((tmp_path / 'metrics.csv').read_text().splitlines()) == 2


@pytest.mark.parametrize('trigger', ['step', 'time', 'weight'])
def test_cpu_training_checkpoint_validation_and_resume_counts(tmp_path, trigger):
    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    scaler = torch.amp.GradScaler(enabled=False)
    args = SimpleNamespace(gpus=1, use_amp=False, out_path=str(tmp_path), log_freq=1,
                           checkpoint_freq=-1 if trigger == 'time' else None,
                           step_save_freq=1 if trigger == 'step' else None,
                           weight_save_freq=-1 if trigger == 'weight' else None)
    batch = (torch.ones((1, 2, 3), dtype=torch.long),
             torch.zeros((1, 2, 3), dtype=torch.long), torch.ones((1, 2, 3)))
    before = model.embedding.weight.detach().clone()
    steps, tokens = trainer.epoch(
        model, 0, 'train', 4, 100, [None, batch, batch], [batch], range(3), args, {},
        optimizer, scheduler, scaler, 1.0, loss_fn, accuracy_fn, 4, 3,
        rank=0, device=torch.device('cpu'))
    assert steps == 2 and tokens == 112
    assert not torch.equal(before, model.embedding.weight)
    assert model.training
    checkpoint = torch.load(tmp_path / 'checkpoint6.tar', weights_only=True)
    assert checkpoint['step'] == 6 and checkpoint['tokens'] == 112
    validations = [event for event in model.events if not event[0]]
    assert len(validations) == (0 if trigger == 'weight' else 2)
    assert all(not grad for _, grad in validations)


@pytest.mark.parametrize('module_name', ['evogen_p.train', 'evogen_p.finetune-evodiffmsa'])
def test_training_entry_passes_worker_rank_and_offset(module_name, tmp_path, monkeypatch):
    module = importlib.import_module(module_name)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'epochs': 1, 'clip': 1}))
    args = SimpleNamespace(gpus=2, offset=2, config_path=str(config),
                           checkpoint_path='unused', freeze_layers=0)
    observed = {}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: observed.update(device=device))
    monkeypatch.setattr(trainer, 'init_distributed', lambda args, rank: observed.update(init_rank=rank))
    epochs = []
    loader = SimpleNamespace(batch_sampler=SimpleNamespace(sampler=SimpleNamespace(set_epoch=epochs.append)))
    def prepare(*args):
        result = (None, None, None, loader, None, 3, 4, 2)
        return result + (None, None) if module_name == 'evogen_p.train' else result
    monkeypatch.setattr(module, 'prepare_dataset', prepare)
    def components(*positional, **kwargs):
        device = positional[2] if positional else kwargs['device']
        assert device == torch.device('cuda:3')
        return ToyModel(), None, None, None, None, None
    monkeypatch.setattr(trainer, 'init_model_components', components)
    monkeypatch.setattr(trainer, 'init_MSA_OA_DM_MAXSUB', components)
    def run_epoch(*positional, **kwargs):
        observed.update(kwargs)
        return 1, 6
    monkeypatch.setattr(trainer, 'epoch', run_epoch)
    module.train_loop(1, args)
    assert observed == {'device': torch.device('cuda:3'), 'rank': 1, 'init_rank': 1}
    assert epochs == [0]


@pytest.mark.parametrize('module_name', ['evogen_p.train', 'evogen_p.finetune-evodiffmsa'])
def test_distributed_workers_use_same_training_split(module_name, monkeypatch):
    module = importlib.import_module(module_name)
    class Dataset:
        lengths = [2] * 10004
        def __len__(self):
            return len(self.lengths)
        def __getitem__(self, index):
            return ['AC', 'AC']
    monkeypatch.setattr(trainer, 'init_MaskedA3MMSADataset', lambda *a: Dataset())
    monkeypatch.setattr(trainer, 'init_CustomA3MMSADataset', lambda *a: Dataset())
    config = dict(max_seq_len=2, bucket_size=10, max_tokens=1000, max_batch_size=2,
                  max_square_tokens=1000, n_sequences=2)
    args = SimpleNamespace(gpus=2)
    np.random.seed(10)
    rank0 = module.prepare_dataset(args, config, 0)
    np.random.seed(99)
    rank1 = module.prepare_dataset(args, config, 1)
    assert np.array_equal(rank0[1].indices, rank1[1].indices)
    assert rank0[3].batch_sampler.sampler.rank == 0
    assert rank1[3].batch_sampler.sampler.rank == 1
    assert rank0[4] is not None and rank1[4] is None


def test_real_model_training_step_and_validation(tmp_path):
    args = SimpleNamespace(gpus=1, offset=0, use_amp=False, decay=False,
                           out_path=str(tmp_path), log_freq=1, checkpoint_freq=None,
                           step_save_freq=1, weight_save_freq=None)
    config = dict(d_embed=16, d_hidden=32, n_layers=1, n_heads=2, lr=1e-3, warmup=1)
    tokenizer, collater, padding, masking, _ = trainer.init_collater_and_tokenizer()
    model, optimizer, scheduler, scaler, loss, accuracy = trainer.init_model_components(
        config, args, torch.device('cpu'), 0, padding)
    batch = collater([(['AC', 'DE'], [0])])
    before = model.lm_head.bias.detach().clone()
    steps, tokens = trainer.epoch(
        model, 0, 'train', 0, 0, [batch], [batch], range(1), args, config,
        optimizer, scheduler, scaler, 1.0, loss, accuracy, masking, padding,
        rank=0, device=torch.device('cpu'))
    assert steps == 1 and tokens >= 0
    assert not torch.equal(before, model.lm_head.bias)
    assert model.training and (tmp_path / 'metrics.csv').exists()
