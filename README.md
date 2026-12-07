# EvoGen-Pep

EvoGen-Pep is an MSA Transformer for short-peptide generation. It supports de novo design, generation conditioned on a sequence or multiple sequence alignment (MSA), and evolution of selected sequence positions.

## System requirements

### Tested environment

The CPU demo was verified on the following desktop configuration:

| Component | Version or configuration |
|---|---|
| Operating system | macOS 15.6.1, Apple Silicon (arm64) |
| Hardware | Apple M4, 10 CPU cores, 24 GB unified memory |
| Python | 3.12.7 |
| PyTorch | 2.15.0 |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| EvoDiff | 1.1.0 |
| fair-esm | 2.0.0 |
| sequence-models | 1.8.0 |
| tqdm / setuptools | 4.70.1 / 80.10.2 |
| pytest | 9.2.0 |

Direct dependencies are declared in [pyproject.toml](pyproject.toml). All tested dependency versions, including transitive dependencies, are recorded in [requirements-tested-macos.txt](requirements-tested-macos.txt). This snapshot is specific to macOS arm64 and Python 3.12.

The demo requires no GPU or specialized hardware. A CUDA-capable NVIDIA GPU is recommended for routine generation at MSA depth 64. Multi-GPU training requires Linux, CUDA-enabled PyTorch and NVIDIA GPUs. CUDA/NCCL execution was not validated in this desktop test. GPU memory use depends on alignment depth, sequence length and batch size; no minimum GPU-memory requirement has been established.

## Installation

Install Python 3.12, Git and Git LFS before proceeding. Run subsequent commands from the repository root.

### 1. Get the code

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/EvoGen-Pep/EvoGen-Pep.git
cd EvoGen-Pep
```

This downloads the code without automatically downloading model checkpoints.

### 2. Install the environment

For the tested macOS environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-tested-macos.txt -e ".[test]"
python -m pip check
```

On Linux, install without the macOS constraints and verify that PyTorch detects the intended GPU:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

**Installation time:** dependency download and editable installation into a fresh environment took **99 seconds** on the tested desktop, with the pip download cache disabled. This excludes installing Python/Git, creating the virtual environment, cloning the repository and downloading model weights. Download speed and platform affect installation time.

### 3. Get the model weights

The demo uses `evogen_p/model/model_weight/evogen_p.tar` (approximately **1.38 GB**). Download only this checkpoint:

```bash
git lfs install --local
git lfs pull --include="evogen_p/model/model_weight/evogen_p.tar" --exclude=""
```

Skip this step if the full checkpoint is already present. A small Git LFS pointer file is not a usable checkpoint. The separate `finetuned.tar` checkpoint is not required for the demo.

## Demo

The bundled [EXAMPLE.a3m](examples/MSAs/MSA_EXAMPLE_hhblits/EXAMPLE.a3m) contains nine aligned sequences of length 10. The demo selects two rows and generates one query sequence on the CPU.

Set four CPU threads to match the timing configuration:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

```bash
python conditional_generator.py \
    --config_path ./configs/config.json \
    --model_path ./evogen_p/model/model_weight/evogen_p.tar \
    --input_path ./examples/MSAs/MSA_EXAMPLE_hhblits \
    --output_path ./outputs/demo_cpu \
    --min_seq_len 10 \
    --max_seq_len 10 \
    --batch_size 1 \
    --n_sequences 2 \
    --device cpu \
    --selection_type MaxHamming \
    --seed
```

### Expected output

The command writes `outputs/demo_cpu/conditional_generated_q_seqs.csv`. A fresh output directory produces a header and one generated-sequence row:

```csv
sequence_id,filename,depth,ref_seq,ref_len,amino_acid_sequence,seq_len
seq_1,EXAMPLE.a3m,9,HKTDSFVGLM,10,HKTDFFVGIL,10
```

The measured output is included in [examples/expected_output](examples/expected_output/conditional_generated_q_seqs.csv). `depth` describes the input MSA; the demo uses two selected rows for inference. `--seed` sets the random seed to 42. Exact sampled sequences can differ across platforms or dependency versions.

**Demo runtime:** **11–23 seconds**, including model loading, on the tested desktop using the existing local checkpoint: 23 seconds in the freshly installed environment and 11 seconds in the existing environment. This is a small functional demo, not a benchmark for depth-64 generation. Use a new output directory for each run: existing CSV files are appended to.

## Usage

### De novo generation

Generate ten MSAs on a CUDA GPU:

```bash
python unconditional_generator.py \
    --config_path ./configs/config.json \
    --model_path ./evogen_p/model/model_weight/evogen_p.tar \
    --output_path ./outputs/unconditional \
    --total_sequences 10 \
    --min_seq_len 5 \
    --max_seq_len 50 \
    --n_sequences 64 \
    --device cuda \
    --seed
```

Outputs are generated A3M alignments in `a3m/`, token arrays in `npy/`, and query sequences in `generated_q_seqs.csv`.

### Conditional generation with your own data

Place your `.a3m` files in `data/custom_msas/`. The first record in each file is the query; remaining records are aligned homologs. Use uppercase amino-acid codes and `-` for alignment gaps. Standard A3M lowercase insertions are removed during preprocessing. For single-sequence input, supply one FASTA-formatted record with an `.a3m` extension.

```bash
python conditional_generator.py \
    --config_path ./configs/config.json \
    --model_path ./evogen_p/model/model_weight/evogen_p.tar \
    --input_path ./data/custom_msas \
    --output_path ./outputs/conditional \
    --min_seq_len 5 \
    --max_seq_len 50 \
    --batch_size 10 \
    --n_sequences 64 \
    --device cuda \
    --selection_type MaxHamming \
    --seed
```

`--batch_size` sets the number of generated queries per input file. `--n_sequences` sets the MSA depth and must be at least 2 for conditional generation. For a single-sequence input, synthetic homolog rows are generated while retaining the query; the query is then resampled using those rows as context. For multi-sequence inputs, `--fill` additionally fills missing non-query entries. Filling adds inference time.

The output is `conditional_generated_q_seqs.csv`, containing the input filename, reference sequence and generated sequence.

### Evolution of selected positions

Supply one A3M file and one-based query-alignment positions. This example evolves position 3 of the bundled query:

```bash
python evo_designer.py \
    --config_path ./configs/config.json \
    --model_path ./evogen_p/model/model_weight/evogen_p.tar \
    --input_path ./examples/MSAs/MSA_EXAMPLE_hhblits/EXAMPLE.a3m \
    --output_path ./outputs/evolution \
    --position 3 \
    --n_sequences 64 \
    --device cuda \
    --selection_type MaxHamming \
    --seed
```

Replace the input file with your own A3M file. Multiple positions can be supplied as a comma-separated list, such as `--position 1,2,3`. Positions outside the selected region remain fixed. Results are written to `evo_designer_generated_q_seqs.csv`.

For small inputs, `--device cpu` can replace `--device cuda` in the generation commands. Use each script's `--help` option for the complete argument list.

## Training

Prepare an A3M dataset in `data/training_msas/`, together with its `openfold_lengths.npz`, `openfold_depths.npz` and `openfold_gap_depths.npz` indices. Supply a mask map matching that dataset; the supplied mask map describes the original training corpus. The current train/validation split requires more than 10,000 samples.

```bash
python -m evogen_p.train \
    --config_path ./configs/config.json \
    --mask_map ./configs/mask_map_MSA_merged_datatrainblastfinal.json \
    --dataset ./data/training_msas \
    --out_path ./outputs/training \
    --gpus 2 \
    --offset 0
```

The training script launches its own workers; do not wrap it in `torchrun`. `--gpus` sets the worker count, and worker `rank` uses CUDA device `rank + offset`. Validation and checkpoint writing run on rank 0. Set `MASTER_PORT` if the default port 29500 is occupied.

Variable-size distributed batches stop at the shortest worker's epoch. A batch invalid on any worker is skipped by all workers. Model dimensions and training settings are defined in [configs/config.json](configs/config.json). Fine-tuning options are available with `python -m evogen_p.finetune-evodiffmsa --help`.

## Training data

EvoGen-Pep was pre-trained on **257,706 MSAs containing approximately 225.6 million aligned sequences**. Alignments were stored in A3M format and retained at depth ≥64.

| Source | Retained MSAs | Aligned sequences |
|---|---:|---:|
| OpenFold: representatives shorter than 50 aa | 174,885 | 143.5 million |
| UniProtKB: peptides of 2–20 aa aligned against UniRef30 | 19,435 | 7.7 million |
| Vessel MSAs: short peptides embedded in longer carrier sequences | 63,386 | 74.4 million |
| **Total** | **257,706** | **225.6 million** |

Short peptides without an MSA were deduplicated against the retained set and searched against a UniRef100 subset with sequences shorter than 200 aa using BLASTP (E-value threshold: 10⁵). The highest-bit-score hit containing the complete peptide at 100% identity was selected as its carrier and aligned against UniRef30 using HHblits.

## Validation

Run the regression suite without local inter-process networking:

```bash
python -m pytest -q -k "not real_two_process"
```

The tests cover documented commands, single-query conditioning, model forward/backward passes, checkpointing, and worker/device mapping. To include the three two-process CPU Gloo tests on a machine permitting local inter-process connections:

```bash
python -m pytest -q
```

The distributed CPU tests do not establish CUDA/NCCL compatibility. The demo validates software operation; reproducing manuscript benchmarks requires their corresponding datasets, checkpoints and evaluation settings.

## License

EvoGen-Pep is released under the [MIT License](LICENSE). Third-party dependencies retain their respective licenses.
