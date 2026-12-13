# Spec-ulative AI

**Spec-ulative AI** is a Generative AI course project from the University of Bern that fine-tunes small open language models to infer a molecular formula from an electron-ionization (EI) mass spectrum.

The project studies whether a compact model can move beyond library lookup: it holds compounds out of training, adds a custom peak tokenizer, fine-tunes Gemma 3 270M and Qwen2.5 0.5B with LoRA, applies basic chemistry constraints at inference time, and measures model size, FLOPs, and CPU latency.

| Component | Details |
|---|---|
| Models | Gemma 3 270M, Qwen2.5 0.5B, plus Gemma 3 1B for scaling |
| Task | Generate a molecular formula such as `C6H5Cl` from an EI spectrum |
| Primary data | MassBank EI spectra |
| Optional data | MSP files from MoNA and other open EI libraries |
| Training | LoRA rank 64, 3 epochs, fp32 on a T4 |
| Evaluation | 15% compound-level unseen test split |
| Output | Top-1/top-5 exact formula matches, validity, elemental error, and novel-formula accuracy |

The repository is intentionally notebook-first: the complete pipeline and experiments are in `Spec_ulative_v5_Final.ipynb`. `FINAL_RESULTS.csv` contains the exported experiment results.

## Problem statement

An EI mass spectrum is a list of mass-to-charge ratios (`m/z`) and relative peak intensities. Given a spectrum, the model predicts the atom counts in the compound's molecular formula. For example:

```text
Spectrum peaks: 112:999 77:600 114:330 51:150 50:120
Predicted formula: C6H5Cl
```

This is harder than standard text classification. The output must contain exact element symbols and atom counts, while an unseen compound may have a formula absent from every training spectrum.

The project is motivated by onboard or edge interpretation, such as mass-spectrometry instruments where memory, power, and compute are limited. The notebook therefore reports model size and CPU behavior in addition to prediction accuracy.

## Repository contents

| Path | Description |
|---|---|
| `Spec_ulative_v5_Final.ipynb` | Complete setup, data processing, training, baselines, constraints, experiments, plots, and demo |
| `FINAL_RESULTS.csv` | Exported benchmark rows for fine-tuning, library search, mass checking, and generate-then-verify experiments |
| `README.md` | Project documentation |

The notebook also creates these files in its configured output directory:

- `results.csv` - experiment metrics
- `constraints.csv` - model size and CPU latency measurements
- `massbank_ei.json` - cached parsed MassBank data
- `models/` - saved full-data model and tokenizer

## Approach

### 1. EI spectrum loading

The notebook clones the open MassBank dataset, keeps electron-ionization records, and extracts:

- compound formula
- InChIKey when available
- compound name
- normalized peak list

Spectra are cached after parsing so later runs do not repeat the full import.

### 2. Custom spectrum tokenizer

Default language-model tokenizers split numbers into individual or arbitrary subwords. The project instead adds:

- 1,001 mass tokens: `<mz_0>` through `<mz_1000>`
- 10 intensity bins: `<int_0>` through `<int_9>`

A spectrum is represented by alternating mass and intensity tokens. The notebook keeps the five heaviest peaks and 15 of the strongest remaining peaks, for at most 20 peaks per spectrum.

Each peak is therefore approximately two tokens instead of several numeric subwords. In the notebook, this shortened the average chlorobenzene-style prompt substantially and also provides a direct embedding for every supported `m/z` value.

### 3. Compound-level unseen split

The split is performed at the compound level before model training:

- 15% of compounds are held out as unseen test compounds.
- All spectra for a held-out compound are removed from the training set.
- The remaining compounds are divided into 10%, 25%, 50%, and 100% training subsets.
- Smaller subsets are subsets of larger ones, so scaling by training fraction is comparable.
- 50 unseen spectra are used for the main evaluation; 50 seen spectra are used to check memorization.

This prevents the model or library baseline from receiving a second spectrum of the same compound during training.

### 4. LoRA fine-tuning

The notebook fine-tunes each language model with parameter-efficient LoRA:

- rank: 64
- LoRA alpha: `2 * rank`
- dropout: 0.05
- target modules: all linear layers
- epochs: 3
- learning rate: `2e-4`
- cosine scheduler
- 20 warmup steps
- Adafactor optimizer
- batch size: 32

Training samples are prompt/completion pairs:

```text
Prompt:     Spectrum: <mz_112><int_9>...<mz_50><int_1>
Formula:    C6H5Cl
```

By default, one noisy augmented copy is added per training spectrum. The extra-data experiment disables augmentation to control training time.

### 5. Constrained formula generation

Generation is beam search with a constrained token vocabulary. The allowed output tokens consist of element symbols and digits, plus EOS. This reduces malformed output and prevents arbitrary prose.

For generate-then-verify experiments, the notebook generates 5, 20, or 50 candidates and moves chemically implausible formulas to the end of the candidate ranking. Checks include:

- formula syntax and supported elements
- nominal mass not lower than the heaviest observed peak
- a whole-number, non-negative rings/double-bonds count
- the nitrogen rule
- molecular-ion peak presence when available

### 6. Quantization and edge constraints

The final full-size models can be dynamically quantized to int8 and evaluated on CPU. The notebook measures:

- parameter count
- model memory footprint
- FLOPs per spectrum
- CPU latency
- int8 accuracy

The notebook uses two CPU threads to approximate a small onboard computer. Runtime numbers are hardware- and software-dependent, so the CSV should be interpreted relative to the local Colab environment.

## Metrics

- **Top-1**: exact molecular formula match at rank 1.
- **Top-5**: the correct formula appears among five generated candidates.
- **Valid**: share of outputs that satisfy basic formula syntax and chemistry checks.
- **Element error**: sum of absolute differences across element atom counts.
- **Seen Top-1**: accuracy on a held-out spectrum from a compound that was represented in training.
- **Novel correct**: exact Top-1 correctness when the target formula does not appear in training data.
- **New formula**: share of generated formulas not present in the training data.
- **Within 2 atoms**: the predicted element counts are within two atoms of the target total.
- **Novel relative error**: element error normalized by compound size.

## Results

The exported `FINAL_RESULTS.csv` contains 27 result rows across baselines and model variants.

### Fine-tuning by training fraction

| Model | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Gemma 3 270M Top-1 | 6.5% | 10.0% | 14.0% | 22.0% |
| Gemma 3 270M Top-5 | 9.0% | 18.0% | 21.5% | 37.0% |
| Qwen2.5 0.5B Top-1 | 7.0% | 8.5% | 15.5% | 20.0% |
| Qwen2.5 0.5B Top-5 | 9.5% | 17.5% | 28.0% | 37.5% |

At full training-data coverage, both fine-tuned models reached **100% valid output** in the exported result table. Qwen2.5 0.5B produced 23.0% Top-1 when a nominal-mass check was added; Gemma 3 270M produced 22.0%.

### Library and tokenizer baselines

| Method | Top-1 | Top-5 |
|---|---:|---:|
| Library search, 100% training coverage | 20.5% | 29.0% |
| Fine-tuned Gemma 270M, default tokenizer | 20.0% | 35.0% |
| Fine-tuned Gemma 270M, custom tokenizer | 22.0% | 37.0% |

Library search performs well for formulas seen in the library but cannot score a correct novel formula by construction. The fine-tuned model can generate formulas absent from training.

### Generate-then-verify on formulas that are wholly novel

Verified candidate ranking improved novel-formula Top-1 accuracy for both 270M and 0.5B models:

| Model | Candidates | Raw Top-1 | Verified Top-1 | Verified Top-5 | Verified formula anywhere |
|---|---:|---:|---:|---:|---:|
| Gemma 270M | 5 | 0.42% | 1.91% | 4.25% | 4.25% |
| Gemma 270M | 20 | 0.42% | 4.25% | 8.49% | 12.10% |
| Gemma 270M | 50 | 0.42% | 5.10% | 10.40% | 17.83% |
| Qwen 0.5B | 20 | 1.70% | 5.73% | 10.83% | 12.74% |

Numbers above are from `FINAL_RESULTS.csv` and may differ if the notebook is rerun with changed data or settings.

## Run the notebook

### Recommended environment

- Google Colab is the supported execution environment.
- A GPU is strongly recommended for training (the recipe was tested on a T4).
- Google Drive is used by default to persist downloaded data, models, and result CSVs.
- A Hugging Face account or access approval may be required for Gemma model weights.

### Setup

1. Open `Spec_ulative_v5_Final.ipynb` in Google Colab.
2. Set the runtime to a GPU runtime.
3. In the settings cell, choose:
   - `QUICK_RUN = True` for a reduced smoke test
   - `USE_DRIVE = True` to persist results and models
   - `FORCE_RERUN = True` only to recompute saved experiments
4. Run sections 1–7 once per session.
5. Run sections 8–11 for the experiments.
6. Run section 12 to rebuild the tables and plots.

The notebook removes `torchao`, then installs:

```text
transformers
peft
trl
datasets
accelerate
```

It also relies on Colab-provided PyTorch, NumPy, pandas, and Matplotlib.

### Local-style execution

The notebook can be adapted for a local Jupyter environment by setting:

```python
USE_DRIVE = False
OUT_DIR = "outputs"
```

Hugging Face model downloads then require local network access and, for gated Gemma weights, valid Hugging Face credentials. GPU memory requirements are not guaranteed to match Colab.

## Optional extra EI data

The notebook can improve formula coverage with more open EI spectra.

Put `.msp` files in:

```text
<Google Drive>/spec_ulative/extra_ei/
```

The project tested data sourced from:

- [MoNA GC-MS Spectra](https://mona.fiehnlab.ucdavis.edu/downloads)
- [mzinterpretation free EI library](https://mzinterpretation.com/2023/10/free-ei-and-msms-spectra-in-nist-format/)
- RIKEN MS-DIAL
- SWGDRUG

Before adding extra data to training, the notebook removes:

- spectra whose InChIKey matches a test compound
- formula-only matches for test formulas
- exact duplicate spectra
- near-duplicate spectra already represented in the test set

If the extra-data directory is empty, the optional section makes no changes to the core MassBank workflow.

## Saved artifacts and reruns

Most experiment cells check `results.csv` before retraining. `FORCE_RERUN = False` is therefore useful for resumable runs: completed experiments are skipped, while unfinished cells can be rerun independently.

The default Google Drive location is:

```text
/content/drive/MyDrive/spec_ulative
```

The project also maintains a [Google Drive folder](https://drive.google.com/drive/folders/1vxjte2tuFJXsqhyo5GsxDfVTnlofnr_T?usp=sharing) containing data, model weights, and related artifacts.

## Limitations

- A molecular formula does not determine molecular structure; isomers such as ethanol and dimethyl ether share `C2H6O`.
- EI spectra alone do not cover every compound or instrument condition.
- Laboratory spectra and probe spectra may differ in peak distributions.
- Element-error and nominal-mass checks are coarse chemical constraints, not full structure validation.
- Quantization substantially reduces precision, but int8 dynamic quantization does not eliminate the embedding-table memory cost.
- The notebook's benchmark results depend on the selected data snapshot, random split, model weights, and hardware.

## Authors

Group 10:

- Caeden Motley
- Polina Krupenina
- Ethan Ganz

## License

No license file is currently included. The notebook and data/artifact links may be subject to separate licenses or terms; external datasets and Hugging Face model weights should be used according to their original source licenses.
