# EvoGen-Pep

## Overview

EvoGen-Pep is an encoder-only, Transformer-based masked language model (MLM) over pepitide sequences, using axial attention (rows × columns) and a tied LM head to predict masked tokens without a causal (left-to-right) mask. It is pretrained on a 257,706 pepitide MSAs t encompassing over 225 million aligned sequences.

EvoGen-Pep supports three peptide generation tasks. (i) De novo design. Starting from an all-mask input, EvoGen-Pep could perform masked-token infilling to produce complete peptides that are diverse, plausible, and consistent with the learned sequence distribution, without requiring a template. (ii) Controlled design. Given an input MSA or single sequence, multiple rounds of random masking and recovery would be performed. Coupling this with external filters (e.g., physicochemical rules or task-specific scorers) enables high-throughput propose-and-screen optimization under explicit constraints. (iii) Region-focused peptide evolution. Users specify one or more regions to evolve in a sequence. EvoGen-Pep would mask only those regions and resamples them, keeping all other positions fixed, allowing localized exploration around a chosen scaffold.

EvoGen-Pep accepts either an MSA or a single peptide sequence as input. For shallow inputs (single sequences or MSAs with depth <64). It could optionally standardize depth to 64 by synthesizing additional alignment rows (model-generated pseudo-homologs). This more aggressive expansion prioritizes exploratory, de novo sequence space when natural homologs are scarce, although with reduced phylogenetic grounding compared with retrieval-based augmentation.

## Methods

### Training data

EvoGen-Pep was pre-trained on **257,706 MSAs containing approximately 225.6 million aligned sequences**. All MSAs were stored in A3M format and filtered to retain an alignment depth of at least 64.

| Source | Construction | Retained MSAs | Aligned sequences |
|---|---|---:|---:|
| OpenFold | MSAs with representative sequences shorter than 50 aa | 174,885 | 143.5 million |
| UniProtKB | Peptides of 2–20 aa aligned against UniRef30 using HHblits | 19,435 | 7.7 million |
| Vessel MSAs | Short peptides mapped to longer carrier sequences, then aligned against UniRef30 using HHblits | 63,386 | 74.4 million |
| **Total** | | **257,706** | **225.6 million** |

For vessel MSAs, short peptides without an MSA were deduplicated against the retained set and searched against UniRef100 sequences shorter than 200 aa using BLASTP (E-value threshold: 10⁵). The highest-bit-score hit containing the complete peptide at 100% identity was selected as its carrier sequence.

## Project structure

```
EvoGen-Pep/
├── configs
│   ├── config.json
│   └── mask_map_MSA_merged_datatrainblastfinal.json
├── evogen_p
│   ├── model
│   │   ├── model_weight
│   │   │   ├── evogen_p.tar
│   │   │   └── finetuned.tar
│   │   ├── collaters.py
│   │   ├── data.py
│   │   ├── generate.py
│   │   ├── __init__.py
│   │   ├── pretrained.py
│   │   ├── trainer.py
│   │   └── utils.py
│   ├── finetune-evodiffmsa.py
│   ├── __init__.py
│   └── train.py
├── conditional_generator.py
├── evo_designer.py
├── LICENSE
├── pyproject.toml
├── README.md
├── structure.txt
├── unconditional_generator.py
└── uv.lock
```

## Getting started

### Installation guide

Welcome to the EvoGen-Pep project! This guide will walk you through the steps required to install and set up the necessary environment and dependencies to run EvoGen-Pep.

### Prerequisites

To use the EvoGen-Pep system, you need Python 3.11 and a few essential libraries. We'll guide you through setting up a clean uv virtual environment, and then the necessary dependencies. 

### Setting up the environment

1. **Create a Python virtual environment**

    Create and activate a new Python virtual environment with Python 3.11 (Python 3.12 has also been tested), which is the recommended version for this project:
    ```bash
    # Create a Python virtual environment in the project root (.venv)
    uv venv --python 3.11

    # Activate the virtual environment
    source .venv/bin/activate
    ```

2. **Synchronize dependencies**

    With the new environment activated, install all dependencies:
    ```bash
    # The specific environment configuration and dependencies are recorded in ./pyproject.toml.
    uv sync
    ```

### Usage guide

1. **De-novo peptide design**

    This project provides a de novo peptide sequence generation approach that can produce diverse, plausible, and consistent peptide sequences without any additional input. Based on the unconditional_generator.py script in the project root, a reference command is as follows: 
    ```bash
    uv run unconditional_generator.py \
           --config_path ./configs/config.json \
           --model_path ./evogen_p/model/model_weight/evogen_p.tar \
           --output_path ./outputs/example_unconditional_generated \
           --total_sequences 10 \
           --min_seq_len 5 \
           --max_seq_len 50 \
           --n_sequences 64 \
           --device cuda
    ```
    #### Arguments:
    - `--config_path` (str, default='./configs/config.json') : Path to config.json.
    - `--model_path` (str, required) : Path to model weights.
    - `--output_path` (str, required) : Output directory folder for results.
    - `--total_sequences` (int, default=2500) : Number of MSAs to generate
    - `--min_seq_len` (int, default=5) : Minimum sequence length
    - `--max_seq_len` (int, default=50) : Maximum sequence length
    - `--n_sequences` (int, default=64) : Number of sequences per MSA
    - `--device` (str, default='cuda') : Device to use for generation
    - `--seed` (flag) : Use a fixed random seed (42)

2. **Controlled peptide design**

    This project provides a peptide sequence generation approach conditioned on input sequences or MSAs, enabling targeted generation of reliable peptide sequences that satisfy multiple constraints. Based on the conditional_generator.py script in the project root, a reference command is as follows:
    ```bash
    uv run conditional_generator.py \
           --config_path ./configs/config.json \
           --model_path ./evogen_p/model/model_weight/evogen_p.tar \
           --output_path ./outputs/example_conditional_generated \
           --input_path ./examples/MSAs/MSA_EXAMPLE_hhblits \
           --min_seq_len 5 \
           --max_seq_len 50 \
           --batch_size 10 \
           --n_sequences 64 \
           --device cuda \
           --selection_type MaxHamming
    ```
    #### Arguments:
    - `--config_path` (str, default='./configs/config.json') : Path to config.json
    - `--model_path` (str, required) : Path to model weights
    - `--output_path` (str, required) : Output directory folder for results
    - `--input_path` (str, required) : The path to the directory folder containing MSA files
    - `--min_seq_len` (int, default=5) : Minimum sequence length
    - `--max_seq_len` (int, default=50) : Maximum sequence length
    - `--batch_size` (int, default=None) : Batch size for generation
    - `--n_sequences` (int, default=64) : Number of sequences per MSA
    - `--device` (str, default='cuda') : Device to use for generation
    - `--selection_type` (str, default='MaxHamming') : MSA selection strategy
    - `--seed` (flag) : Use a fixed random seed (42)

For a single-sequence A3M input, the model automatically fills synthetic homolog rows while retaining the query, then generates a new query conditioned on those rows. This applies even without `--fill`; `--n_sequences` must be at least 2. For deeper MSAs, `--fill` optionally fills missing non-query entries. Filling is autoregressive and adds inference time.

3. **Peptides evolution**
    This project provides a region-focused peptide evolution prediction approach. Based on the evo_designer.py script in the project root, a reference command is as follows:
    ```bash
    uv run evo_designer.py \
           --config_path ./configs/config.json \
           --model_path ./evogen_p/model/model_weight/evogen_p.tar \
           --output_path ./outputs/example_conditional_generated \
           --input_path ./examples/MSAs/MSA_EXAMPLE_hhblits/EXAMPLE.a3m \
           --position 1,2,3,4,5 \
           --n_sequences 64 \
           --device cuda \
           --selection_type MaxHamming
    ```
    #### Arguments:
    - `--config_path` (str, default='./configs/config.json') : Path to config.json
    - `--model_path` (str, required) : Path to model weights
    - `--output_path` (str, required) : Output directory folder for results
    - `--input_path` (str, required) : Path to a single A3M file
    - `--position` (str, required) : A single index "42" or comma-separated "10,20,30"
    - `--n_sequences` (int, default=64) : Number of sequences per MSA
    - `--device` (str, default='cuda') : Device to use for generation
    - `--selection_type` (str, default='MaxHamming') : MSA selection strategy
    - `--seed` (flag) : Use a fixed random seed (42)

### Multi-GPU training

Run training from the repository root after preparing the A3M dataset and its `openfold_lengths.npz`, `openfold_depths.npz`, and `openfold_gap_depths.npz` indices:

```bash
uv run python -m evogen_p.train \
    --config_path ./configs/config.json \
    --mask_map ./configs/mask_map_MSA_merged_datatrainblastfinal.json \
    --dataset /path/to/prepared_training_data \
    --out_path ./outputs/training \
    --gpus 2 --offset 0
```

`--gpus` is the number of local CUDA workers; `--offset` selects the first visible CUDA device. Each worker uses device `rank + offset`. Do not launch this command with `torchrun`: the script spawns its own workers. Validation and checkpoint writing run on rank 0 while other workers wait. Variable-size distributed training batches stop at the shortest worker's epoch, and batches invalid on any worker are skipped by all workers. The current split requires more than 10,000 samples. Set `MASTER_PORT` if the default port 29500 is occupied.

### Regression tests

```bash
uv run --extra test python -m pytest -q
```

The tests cover README commands, single-query conditioning, worker/device mapping, and checkpoint/validation behavior. The three `real_two_process` tests use CPU Gloo and require local inter-process networking; they do not replace validation on multiple CUDA GPUs. To run only tests that do not need networking:

```bash
uv run --extra test python -m pytest -q -k "not real_two_process"
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.