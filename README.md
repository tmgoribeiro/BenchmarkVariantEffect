# 🧬 Benchmarking DNA Language Models on Variant Effect Prediction

This repository benchmarks pretrained DNA language models (and sequence-to-function models) on non-coding variant effect prediction. It is built on the [BEND](https://github.com/frederikkemarin/BEND) codebase (Marin et al., ICLR 2024), reduced to the variant effect task and extended with AlphaGenome and Borzoi embedders, TraitGym support, pooling strategies, classifiers and ensembles of several models.

## How it works

For each variant in a bed file:

1. A window of the reference genome around the variant is extracted, and a copy is made with the alternative allele.
2. Both sequences are embedded with the chosen model, and the embedding at the variant position is taken from each.
3. The cosine distance between the two embeddings is the variant's score (zero-shot, no training).
4. The scores are evaluated against the `label` column with AUROC and AUPRC.

The embeddings can then be used to train classifiers or to combine several models (see [Classifiers and ensembles](#classifiers-and-ensembles)).

## Repository structure

```
bend/
├── models/                      # DNABERT-2 and HyenaDNA architectures
└── utils/
    ├── embedders.py             # one wrapper per model, common .embed() interface
    ├── retrieve_from_bed.py     # bed file + FASTA -> DNA sequences
    └── metrics_utils.py         # code shared by scripts/scripts_metrics
scripts/
├── download_bend.py                               # download the BEND data
├── prepare_traitgym.py                            # download a TraitGym dataset as a bed file
├── predict_variant_effects.py                     # zero-shot scoring, embedding at the variant
├── predict_variant_effects_pooling_strategies.py  # same scoring with several poolings, input of the metric scripts (also CADD)
├── run_variant_effects.sh                         # every model on the BEND variant files
├── run_variant_effects_traitgym.sh                # every model on TraitGym
├── run_pooling_strategies_traitgym.sh             # every pooling, classifier and ensemble on TraitGym
├── run_gated_fusion_sweep.sh                      # every configuration of the gated fusion on TraitGym
├── gated_fusion_table.py                          # every result of that sweep in one table
├── get_genes.py                                   # annotate variants with the genes they fall in
├── gated_fusion/                                  # per-variant gating of several models (see its gated_fusion.py)
└── scripts_metrics/
    ├── calculate_cosine_metrics.py      # AUROC/AUPRC of the distances, overall and per consequence
    ├── classifiers/                     # MLP and random forest on the embeddings of one model
    ├── ensemble/                        # strat_1 to strat_6: combinations of several models
    └── ...                              # other metrics (consequence counts, genome check, |logFC| correlation)
```

Outputs go to the git-ignored `results/` (and `embeddings/` for `predict_variant_effects.py`).

## Setup

```bash
git clone https://github.com/tmgoribeiro/BenchmarkVariantEffect.git
cd BenchmarkVariantEffect
pip install -r requirements.txt
pip install -e .
```

- Python 3.10–3.11. `transformers` is pinned to `<=4.33.3` because the local DNABERT-2 and HyenaDNA code needs that API.
- Borzoi: `pip install --no-deps "borzoi-pytorch>=0.5.0" intervaltree sortedcontainers` (without `--no-deps`, pip upgrades `transformers`).
- AlphaGenome needs a CUDA GPU. The other models also run on CPU.
- Optional: `requests beautifulsoup4 lxml` for `download_bend.py`, `pyranges` for `get_genes.py`, `scanpy scikit-misc` for `calculate_gene_metrics.py`, `pysam` for CADD on datasets other than TraitGym (Linux or macOS; WSL on Windows).

## Data

Data and checkpoints are git-ignored. The scripts expect the genome in `data/genomes/` (e.g. `GRCh38.primary_assembly.genome.fa`), the bed files in `data/variant_effects/` and local checkpoints in `pretrained_models/`. `python scripts/download_bend.py` downloads the BEND variant files.

**TraitGym:**

```bash
python scripts/prepare_traitgym.py mendelian_traits_matched_9 data/variant_effects/traitgym_mendelian.bed <genome_fasta>
python scripts/prepare_traitgym.py complex_traits_matched_9   data/variant_effects/traitgym_complex.bed   <genome_fasta>
```

**Bed format** (tab-separated, with a header), for any other dataset:

| Column | Meaning |
| --- | --- |
| `chromosome` | must match the FASTA names (`chr1` or `1`) |
| `start`, `end` | 0-based position of the variant in `start` (`end` = `start` or `start + 1`) |
| `alt` | alternative allele (single nucleotide) |
| `label` | 1 = functional / pathogenic, 0 = benign. **Required**: without it the scripts save the embeddings and then stop with an error when computing the AUROC |
| `ref` | optional, but recommended: the scripts stop if more than 5% of the `ref` alleles do not match the genome (wrong build or coordinates) |

Other columns are kept in the output csv. Windows that reach past the start or end of a chromosome are filled with `N` (embedded as `A`), so the variant keeps its position in the window.

## Zero-shot variant effect prediction

```bash
python scripts/predict_variant_effects.py <bed_file> <run_name> <model> <checkpoint> <genome_fasta> [--extra_context 1024]
```

Example:

```bash
python scripts/predict_variant_effects.py data/variant_effects/traitgym_mendelian.bed \
    tgm_dnabert2 dnabert2 zhihan1996/DNABERT-2-117M data/genomes/GRCh38.primary_assembly.genome.fa --extra_context 1024
```

| `model` | Example checkpoint | `--extra_context` (2048 bp window) |
| --- | --- | --- |
| `dnabert2` | `zhihan1996/DNABERT-2-117M` | 1024 |
| `grover` | `pretrained_models/grover` | 1024 |
| `nt` | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` | 1024 |
| `borzoi` | `johahi/borzoi-replicate-0` | 1024 |
| `ag` | `pretrained_models/alphagenome/model_all_folds.safetensors` | 1024 (window must be a multiple of 2048; CUDA only) |
| `hyenadna` | `pretrained_models/hyenadna/hyenadna-small-32k-seqlen` | 2047 (causal, left context only) |
| `dnabert` | `pretrained_models/dnabert/6-new-12w-0` | also set `--kmer` and `--embedding_idx extra_context − 2` |

`--extra_context` is the number of nucleotides on each side of the variant. HyenaDNA only sees the left side, so it gets 2047 to have the same 2048 bp window.

Each run writes to `embeddings/<model>/<run_name>/`:

- `embeddings_<run_name>.pkl`: one `(index, embedding_ref, embedding_alt)` tuple per variant, pickled one after another (read with `pickle.load` in a loop until `EOFError`);
- `cosine_distance_<run_name>.csv`: the bed plus a `distance` column;
- `log.txt`: AUROC and AUPRC of each run.

`run_variant_effects.sh` (BEND) and `run_variant_effects_traitgym.sh` (TraitGym) run every model in one go.

## Pooling strategies

`predict_variant_effects_pooling_strategies.py` takes the same arguments and also pools the embeddings around the variant. **Use it when you want to run the classifiers or ensembles.**

```bash
python scripts/predict_variant_effects_pooling_strategies.py <bed_file> <run_name> <model> <checkpoint> <genome_fasta> \
    [--extra_context 1024] [--neighbours 2 8 32 128] [--dataset <name>]
```

| Strategy | Score |
| --- | --- |
| `cosine_distance` | cosine distance at the variant |
| `avg_n{n}` | cosine distance between the mean embeddings over ±n nucleotides |
| `ccs_n{n}` | sum of the per-position cosine distances over ±n nucleotides |
| `cls` | cosine distance between the `[CLS]` embeddings (`nt`, `dnabert`, `dnabert2`, `grover`) |

Everything goes to `results/pooling_strategies/<model>/<dataset>/`: one csv per score and the embeddings: at the variant position, without pooling (`variant/embeddings_<run_name>_variant.pkl`, always saved), averaged over ±n (`avg/n{n}/embeddings_<run_name>_n{n}.pkl`) and `[CLS]` (`cls/embeddings_<run_name>_cls.pkl`). `--dataset` names that folder.

## Classifiers and ensembles

The scripts in `scripts/scripts_metrics/` read `results/pooling_strategies/` and write to `results/<script>/<model>/<dataset>/`, with a csv per run and a `log.txt` with the AUROC and AUPRC (mean ± std over 5 stratified folds for the trained ones).

```bash
# zero-shot AUROC/AUPRC, overall and per consequence
python scripts/scripts_metrics/calculate_cosine_metrics.py results/pooling_strategies/*/<dataset>/cosine_distance/*.csv

# MLP or random forest on the embeddings of one model (--pooling variant (default, no pooling), n8, ..., cls)
python scripts/scripts_metrics/classifiers/calculate_classifier_AUC.py <model> <dataset> <run_name> [--pooling variant]
python scripts/scripts_metrics/classifiers/calculate_forest_classifier_AUC.py <model> <dataset> <run_name> [--pooling variant]

# ensemble of several models; '<prefix>_{model}' gives the run name of each model
python scripts/scripts_metrics/ensemble/<strategy>.py <dataset> --models dnabert2 grover hyenadna ag --out_files '<prefix>_{model}'
```

| Ensemble | What is combined |
| --- | --- |
| `strat_1_Cosine_average` | mean of the distances (no training) |
| `strat_2_Cosine_LG` | logistic regression on the distances |
| `strat_3_PCA` | one PCA of all the embeddings, then an MLP |
| `strat_4_Model_PCA` | one PCA per model, then an MLP (with one model: the PCA + MLP baseline) |
| `strat_5_Model_Clf_avg` | one MLP per model, mean of their predictions |
| `strat_6_Model_Clf_LG` | one MLP per model, logistic regression on their predictions |

All models in an ensemble must have been run on the same bed file. `bash scripts/run_pooling_strategies_traitgym.sh` runs every pooling, classifier and ensemble on TraitGym, with both cross-validations (`SKIP_EMBED=1` reruns only the metrics, `CVS=chrom` or `CVS=stratified` runs only one).

### Cross-validation by chromosome (TraitGym)

The classifiers and ensembles take `--cv`:

| `--cv` | Folds | Result |
| --- | --- | --- |
| `stratified` (default) | `--folds` stratified folds | mean ± std of the AUROC and AUPRC over the folds |
| `chrom` | leave-one-chromosome-out: each chromosome is predicted by a model trained on all the others | AUROC and AUPRC of each chromosome, averaged with weights = number of variants of the chromosome, ± bootstrap standard error (1000 resamplings of the chromosomes) |

`chrom` is how [TraitGym](https://github.com/songlab-cal/TraitGym) evaluates (its `AUPRC_by_chrom_weighted_average`). Runs with `--cv chrom` are saved as `<run>_chrom.csv`, next to the stratified ones, and the csv has one row per chromosome. For the scores without training (`strat_1`, and the zero-shot distances in `calculate_cosine_metrics.py`, which adds the `AUC_by_chrom` and `AUPRC_by_chrom` columns) the same per-chromosome metric is computed directly. Chromosomes whose variants all have the same label have no AUROC/AUPRC and are left out of the average.

## CADD

[CADD](https://cadd.gs.washington.edu/) v1.7 (GRCh38) is one more model of `predict_variant_effects_pooling_strategies.py`, `cadd` (`CADDEmbedder` in `bend/utils/embedders.py`), used as in TraitGym: its `RawScore` as a zero-shot score (TraitGym's `CADD.plus.RawScore`) and its annotations as features (TraitGym's `CADD` feature set, 114 annotations on TraitGym, `RawScore` included). It goes to `results/pooling_strategies/cadd/<dataset>/`, so every metric script takes `cadd` like a language model:

- `cosine_distance/cosine_distance_<run_name>.csv`: the `RawScore`, in the `distance` column (higher = more deleterious);
- `variant/embeddings_<run_name>_variant.pkl`: the annotations as `ref`, with `alt` = 0, so that the `diff` features (the default) are the annotations (`prod` is refused); their names are in `variant/features_<run_name>.txt`. Missing values are kept, and the metric scripts replace them with the mean of the training variants of each fold, as TraitGym does.

Run it as the other models, with the same bed file, genome, `--extra_context` and `--dataset` (the variants keep the index of the bed file and the csv the same window coordinates, so the ensembles and the gated fusion line CADD up with the language models). The checkpoint is the CADD source:

```bash
# TraitGym: the CADD files TraitGym distributes, those of the paper (checkpoint = the TraitGym dataset)
python scripts/predict_variant_effects_pooling_strategies.py data/variant_effects/traitgym_mendelian.bed tgm2048_cadd cadd mendelian_traits_matched_9 $GENOME --extra_context 1024 --dataset mendelian
python scripts/predict_variant_effects_pooling_strategies.py data/variant_effects/traitgym_complex.bed   tgc2048_cadd cadd complex_traits_matched_9   $GENOME --extra_context 1024 --dataset complex

# any other bed file (e.g. BEND): CADD is read with tabix over the network and processed as TraitGym does (needs pysam)
CADD=https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs_inclAnno.tsv.gz
python scripts/predict_variant_effects_pooling_strategies.py data/variant_effects/variant_effects_disease.bed    disease_cadd    cadd $CADD $GENOME
python scripts/predict_variant_effects_pooling_strategies.py data/variant_effects/variant_effects_expression.bed expression_cadd cadd $CADD $GENOME
```

Without a TraitGym dataset, the CADD rows of each variant position are read with tabix from the checkpoint, a CADD file with its `.tbi` index or a URL (CADD's `whole_genome_SNVs_inclAnno.tsv.gz` above), or the checkpoint is a file of rows already extracted with `tabix -h`. They are then processed as TraitGym's `cadd_process` rule: one row per variant, CADD's default value in place of a missing annotation, and the columns that are all missing or constant are dropped. On the TraitGym files both ways give the same annotations. A variant without CADD (wrong build or coordinates) stops the script.

Then, for example:

```bash
python scripts/scripts_metrics/calculate_cosine_metrics.py results/pooling_strategies/cadd/mendelian/cosine_distance/cosine_distance_tgm2048_cadd.csv
python scripts/scripts_metrics/classifiers/calculate_forest_classifier_AUC.py cadd mendelian tgm2048_cadd --cv chrom
python scripts/scripts_metrics/ensemble/strat_6_Model_Clf_LG.py mendelian --models dnabert2 grover hyenadna ag nt borzoi cadd --out_files 'tgm2048_{model}' --cv chrom
```

CADD only has the `cosine_distance` score and the `variant` embeddings (no `avg`, `ccs` or `cls`). In `strat_1`, the raw mean adds the `RawScore` to cosine distances on another scale; the z-scored mean is the one to compare. `run_pooling_strategies_traitgym.sh` prepares CADD on both TraitGym datasets, runs the classifiers on it and every ensemble with and without it. On BEND, the language models must first be run with `predict_variant_effects_pooling_strategies.py` for the ensembles.

## Gated fusion

`scripts/gated_fusion/` learns, for each variant, how much weight to give each model, instead of averaging them
with fixed weights: a small gate network reads the variant (and its consequence) and produces one weight per
model. `scripts/gated_fusion/gated_fusion.py` has the configuration, the folds and the metric of the ensembles
(`--cv`), and the baselines it is compared against (each model alone, concat, mean, stacking).

`run_gated_fusion_sweep.sh` runs every configuration on both TraitGym datasets, with every model and with the
same models without CADD, so that the two can be compared:

```bash
# the 13 configurations (one axis of the CONFIGURAÇÃO block at a time) x 2 datasets x 2 model sets
CVS=chrom bash scripts/run_gated_fusion_sweep.sh

# or some of them, by name: default, sigmoid (1B), dim (2B), consequence (3A), vectors (3B), scores (4B),
# residual (5B), sparse (top_k, sparse gating), no_dropout, entropy, diff_mean_cos
CONFIGS="default sigmoid consequence vectors sparse" CVS=chrom bash scripts/run_gated_fusion_sweep.sh

CHECK=1 bash scripts/run_gated_fusion_sweep.sh            # only check that the embedding files are all there
LIST=1 CVS=chrom bash scripts/run_gated_fusion_sweep.sh   # print the runs, numbered, without running them
SWEEP=grid bash scripts/run_gated_fusion_sweep.sh         # every combination of the six structural axes
```

On a machine with no job scheduler, `JOBS=n` does n of the runs at the same time, one core each, and
`nohup` keeps it going after logging out:

```bash
nohup env JOBS=8 CVS=chrom CONFIGS="default sigmoid consequence vectors sparse" \
    bash scripts/run_gated_fusion_sweep.sh > logs/sweep.out 2>&1 &
tail -f logs/sweep.out
```

With a scheduler, `SHARD=i/n` gives the same split over the tasks of a job array (`SHARD=$SLURM_ARRAY_TASK_ID/52`
with `--array=0-51` for the 52 runs of every configuration).

It needs the embeddings of every model in `results/pooling_strategies/` (CADD included; see above), and checks
they are all there before starting. A run whose `metrics.json` already exists is skipped, so the sweep can be
stopped and resumed, and `SHARD=i/n` splits it over the tasks of a job array (`--array=0-51` for the 52 runs of
`CVS=chrom`). The baselines do not depend on the gate, so only the default configuration of each dataset, model
set and cross-validation computes them; the other runs use `--no_baselines` and are about 5x faster. Results go
to `scripts/gated_fusion/results/<models>/<dataset>/<configuration>[_chrom]/`, one folder per run, with its
`metrics.json`, `config.json`, `oof_predictions.csv` (one row per variant: the score of every method and the
gate's weights) and `gate_by_consequence.csv` (the gate's mean weight per model and per type of variant).

`gated_fusion_table.py` reads every one of those folders and prints the whole sweep as one table: the gated
fusion with one row per configuration and one column per dataset and model set, the baselines it has to beat,
and the gate's mean weight per model.

```bash
python scripts/gated_fusion_table.py                          # AUPRC of every run that is there
python scripts/gated_fusion_table.py --metric AUC
# --out also writes the long form: one row per model set, dataset, configuration and method
python scripts/gated_fusion_table.py --cv chrom --out gated.csv
```

## Acknowledgements and citation

The `bend` package, the baseline models and the BEND variant datasets come from BEND:

    @inproceedings{marin2024bend,
      title={{BEND}: Benchmarking {DNA} Language Models on Biologically Meaningful Tasks},
      author={Frederikke Isa Marin and Felix Teufel and Marc Horlacher and Dennis Madsen and Dennis Pultz and Ole Winther and Wouter Boomsma},
      booktitle={The Twelfth International Conference on Learning Representations},
      year={2024},
      url={https://openreview.net/forum?id=uKB4cFNQFg}
    }

Please also cite the data and models you use: DeepSEA ([Zhou & Troyanskaya, 2015](https://www.nature.com/articles/nmeth.3547)), ClinVar ([Landrum et al., 2019](https://doi.org/10.1093/nar/gkz972)), [TraitGym](https://huggingface.co/datasets/songlab/TraitGym), [GENCODE](https://www.gencodegenes.org/), [DNABERT](https://academic.oup.com/bioinformatics/article/37/15/2112/6128680), [DNABERT-2](https://arxiv.org/abs/2306.15006), [Nucleotide Transformer](https://www.biorxiv.org/content/10.1101/2023.01.11.523679v2), [HyenaDNA](https://arxiv.org/abs/2306.15794), [GROVER](https://www.nature.com/articles/s42256-024-00872-0), [Borzoi](https://doi.org/10.1038/s41588-024-02053-6), [CADD](https://doi.org/10.1093/nar/gkad989) and [AlphaGenome](https://www.biorxiv.org/content/10.1101/2025.06.25.661532v1).

## License

See [LICENSE](LICENSE) (Creative Commons Attribution 4.0). The code in `bend/` is derived from [BEND](https://github.com/frederikkemarin/BEND); keep its original license notice when redistributing.
