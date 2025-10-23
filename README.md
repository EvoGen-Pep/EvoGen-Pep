# EvoGen-Pep

## Overview

EvoGen-Pep is an encoder-only, Transformer-based masked language model (MLM) over pepitide sequences, using axial attention (rows × columns) and a tied LM head to predict masked tokens without a causal (left-to-right) mask. It is pretrained on a 257,706 pepitide MSAs t encompassing over 225 million aligned sequences.

EvoGen-Pep supports three peptide generation tasks. (i) De novo design. Starting from an all-mask input, EvoGen-Pep could perform masked-token infilling to produce complete peptides that are diverse, plausible, and consistent with the learned sequence distribution, without requiring a template. (ii) Controlled design. Given an input MSA or single sequence, multiple rounds of random masking and recovery would be performed. Coupling this with external filters (e.g., physicochemical rules or task-specific scorers) enables high-throughput propose-and-screen optimization under explicit constraints. (iii) Region-focused peptide evolution. Users specify one or more regions to evolve in a sequence. EvoGen-Pep would mask only those regions and resamples them, keeping all other positions fixed, allowing localized exploration around a chosen scaffold.

EvoGen-Pep accepts either an MSA or a single peptide sequence as input. For shallow inputs (single sequences or MSAs with depth <64). It could optionally standardize depth to 64 by synthesizing additional alignment rows (model-generated pseudo-homologs). This more aggressive expansion prioritizes exploratory, de novo sequence space when natural homologs are scarce, although with reduced phylogenetic grounding compared with retrieval-based augmentation.

## Methods

### Data acquisition and processing

**EvoGen-Pep training data**

We assembled a general peptide dataset for the pre-training of EvoGen-Pep. The training dataset consisted of multiple sequence alignments (MSAs) in the A3M format, comprising (i) conventional MSAs constructed from peptide homologs and (ii) "vessel" MSAs- synthetic alignments in which each peptide was embedded into longer carrier sequences to increase alignment depth and contextual evolutionary signal.

First, we screened the OpenFold database for MSAs whose representative sequence was shorter than 50 residues, yielding approximately 1.19 million MSAs. Of these, 174,885 MSAs had a depth ≥64 and were retained and included in the pre-training dataset. Notably, only over 7,000 representatives were <20 amino acids, indicating under-representation of very short peptides. To enrich this length range, we retrieved 2–20 aa peptide sequences from UniProtKB (n=127,784) and built MSAs against UniRef30 using HHblits. After filtering for depth ≥64, totally 19,435 MSAs were retained and included in the pre-training dataset.

We further augmented short peptides using vessel MSAs: sequences (2–20 aa) that failed to produce an MSA were deduplicated against the retained set and used as queries in batch BLASTP (NCBI BLAST+) against a local UniRef100 subset containing sequences <200 aa (64 threads; E-value threshold 1e5). For each query, we selected the 100%-identity hit with the highest bit score as its carrier (vessel) sequence—i.e., a longer protein containing the exact peptide. These carrier sequences were then aligned against UniRef30 with HHblits3 to construct A3M MSAs. This procedure yielded 84,942 vessel MSAs, of which 63,386 had depth ≥64 and were retained and included in the pre-training dataset. In total, the training dataset comprised 317,883 MSAs.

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
    - `--seed` (int, optional) : Random seed for reproducibility

2. **Controlled peptide design**

    This project provides a peptide sequence generation approach conditioned on input sequences or MSAs, enabling targeted generation of reliable peptide sequences that satisfy multiple constraints. Based on the conditional_generator.py script in the project root, a reference command is as follows:
    ```bash
    uv run conditional_generator.py \
           --config_path ./configs/config.json \
           --model_path ./evogen_p/model/model_weight/evogen_p.tar \
           --output_path ./outputs/example_conditional_generated \
           --input_path ./examples/MSAs/MSA_EXAMPLE_hhblits
           --total_sequences 10 \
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
    - `--seed` (int, optional) : Random seed for reproducibility

3. **Peptides evolution**
    This project provides a region-focused peptide evolution prediction approach. Based on the evo_designer.py script in the project root, a reference command is as follows:
    ```bash
    uv run evo_designer.py \
           --config_path ./configs/config.json \
           --model_path ./evogen_p/model/model_weight/evogen_p.tar \
           --output_path ./outputs/example_conditional_generated \
           --input_path ./examples/MSAs/MSA_EXAMPLE_hhblits
           --position 1,2,3,4,5 \
           --n_sequences 64 \
           --device cuda \
           --selection_type MaxHamming
    ```
    #### Arguments:
    - `--config_path` (str, default='./configs/config.json') : Path to config.json
    - `--model_path` (str, required) : Path to model weights
    - `--output_path` (str, required) : Output directory folder for results
    - `--input_path` (str, required) : The path to the directory folder containing MSA files
    - `--position` (str, required) : A single index "42" or comma-separated "10,20,30"
    - `--n_sequences` (int, default=64) : Number of sequences per MSA
    - `--device` (str, default='cuda') : Device to use for generation
    - `--selection_type` (str, default='MaxHamming') : MSA selection strategy
    - `--seed` (int, optional) : Random seed for reproducibility

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.