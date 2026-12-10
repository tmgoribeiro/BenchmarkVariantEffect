'''
CADD v1.7 (GRCh38) as one more model, cadd, used as in TraitGym (Benegas et al. 2025). Writes the outputs of
predict_variant_effects_pooling_strategies.py that the metric scripts read, so that CADD goes through all of them
(zero-shot metrics, classifiers, ensembles) like a language model:

    results/pooling_strategies/cadd/<dataset>/cosine_distance/cosine_distance_<out_file>.csv
        the bed columns and the CADD RawScore in the distance column (higher = more deleterious): TraitGym's
        zero-shot model CADD.plus.RawScore
    results/pooling_strategies/cadd/<dataset>/variant/embeddings_<out_file>_variant.pkl
        one (index, annotations, zeros) tuple per variant: TraitGym's "CADD" feature set (the CADD annotations,
        RawScore included) as ref and alt = 0, so that the diff features of the classifiers are the annotations.
        Missing values stay NaN: the metric scripts fill them with the training mean of each fold, as the
        SimpleImputer of TraitGym (see impute_fold in bend/utils/metrics_utils.py)
    results/pooling_strategies/cadd/<dataset>/variant/features_<out_file>.txt
        the names of the annotations, in the order of the vectors
    results/pooling_strategies/cadd/<dataset>/log.txt

The index is the row of the bed file, as in the pooling script, so CADD lines up with the language models run on
the same bed file (the ensembles need the same variants). Variants are matched on chromosome, position, ref and alt
(chromosome, position and alt if the bed has no ref column); a variant without CADD stops the script.

Two sources of CADD:

    --traitgym <dataset>   the features/CADD.parquet that TraitGym distributes for that dataset: the files of the paper
    otherwise              the CADD rows of the variants, read with tabix from --cadd_file (default: the CADD v1.7 GRCh38
                           file with annotations, over the network; needs pysam) or from --cadd_rows (rows already
                           extracted with tabix -h), then processed as TraitGym's cadd_process rule: one row per variant,
                           the annotations of CADD_FEATURES, CADD's default value in place of the missing ones, and the
                           columns that are all missing or constant are dropped. Works on any bed file, e.g. the BEND ones
'''
import argparse
import gzip
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from bend.utils.metrics_utils import (dataset_name, pooling_dir, embeddings_path, scores_path, auc_auprc,
                                      append_log)

CADD_URL = 'https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs_inclAnno.tsv.gz'
TRAITGYM_DATASETS = ['mendelian_traits_matched_9', 'complex_traits_matched_9', 'mendelian_traits_all', 'complex_traits_all']
COORDINATES = ['chrom', 'pos', 'ref', 'alt']

# TraitGym's "CADD" feature set (config/config.yaml, cadd: features) and the value CADD uses for a missing annotation
# (trackData na_value, from CADD-scripts src/scripts/lib/tracks.py, as copied in TraitGym's workflow/rules/features/cadd.smk).
# None: no default, the value stays missing.
CADD_FEATURES = {
    'GC': 0.42, 'CpG': 0.02, 'motifECount': 0, 'motifEHIPos': 0, 'motifEScoreChng': 0, 'cDNApos': 0, 'relcDNApos': 0,
    'CDSpos': 0, 'relCDSpos': 0, 'protPos': 0, 'relProtPos': 0, 'Dst2Splice': 0, 'minDistTSS': 5.5, 'minDistTSE': 5.5,
    'SIFTval': 0, 'PolyPhenVal': 0, 'priPhCons': 0.115, 'mamPhCons': 0.079, 'verPhCons': 0.094, 'priPhyloP': -0.033,
    'mamPhyloP': -0.038, 'verPhyloP': 0.017, 'bStatistic': 800, 'targetScan': 0,
    'mirSVR-Score': None, 'mirSVR-E': None, 'mirSVR-Aln': None,
    **{f'cHmm_E{i}': 1.92 for i in range(1, 26)},
    'GerpRS': 0, 'GerpRSpval': 0, 'GerpN': 1.91, 'GerpS': -0.2, 'tOverlapMotifs': 0, 'motifDist': 0,
    'EncodeH3K4me1-sum': 0.76, 'EncodeH3K4me1-max': 0.37, 'EncodeH3K4me2-sum': 0.73, 'EncodeH3K4me2-max': 0.37,
    'EncodeH3K4me3-sum': 0.81, 'EncodeH3K4me3-max': 0.38, 'EncodeH3K9ac-sum': 0.82, 'EncodeH3K9ac-max': 0.41,
    'EncodeH3K9me3-sum': 0.81, 'EncodeH3K9me3-max': 0.38, 'EncodeH3K27ac-sum': 0.74, 'EncodeH3K27ac-max': 0.36,
    'EncodeH3K27me3-sum': 0.93, 'EncodeH3K27me3-max': 0.47, 'EncodeH3K36me3-sum': 0.71, 'EncodeH3K36me3-max': 0.39,
    'EncodeH3K79me2-sum': 0.64, 'EncodeH3K79me2-max': 0.34, 'EncodeH4K20me1-sum': 0.88, 'EncodeH4K20me1-max': 0.47,
    'EncodeH2AFZ-sum': 0.9, 'EncodeH2AFZ-max': 0.42, 'EncodeDNase-sum': 0.0, 'EncodeDNase-max': 0.0,
    'EncodetotalRNA-sum': 0.0, 'EncodetotalRNA-max': 0.0, 'Grantham': 0,
    'SpliceAI-acc-gain': 0, 'SpliceAI-acc-loss': 0, 'SpliceAI-don-gain': 0, 'SpliceAI-don-loss': 0,
    'MMSp_acceptorIntron': None, 'MMSp_acceptor': None, 'MMSp_exon': None, 'MMSp_donor': None, 'MMSp_donorIntron': None,
    'Dist2Mutation': 0, 'Freq100bp': 0, 'Rare100bp': 0, 'Sngl100bp': 0, 'Freq1000bp': 0, 'Rare1000bp': 0,
    'Sngl1000bp': 0, 'Freq10000bp': 0, 'Rare10000bp': 0, 'Sngl10000bp': 0, 'dbscSNV-ada_score': 0, 'dbscSNV-rf_score': 0,
    'RemapOverlapTF': -0.5, 'RemapOverlapCL': -0.5, 'EsmScoreMissense': 0, 'EsmScoreInFrame': 0, 'EsmScoreFrameshift': 0,
    **{f'RegSeq{i}': None for i in range(8)},
    'Aparent2': -0.0013, 'ZooPriPhyloP': 0.005, 'ZooVerPhyloP': -0.146, 'ZooRoCC': 0, 'ZooUCE': 0,
    'Roulette-MR': 0.094, 'Roulette-AR': 0.105, 'RawScore': None,
}


def variant_keys(bed):
    '''chrom (without chr), 1-based pos, ref and alt of each bed row, the coordinates of CADD and TraitGym.'''
    keys = pd.DataFrame({'chrom': bed['chromosome'].astype(str).str.replace(r'^chr', '', regex=True),
                         'pos': bed['start'].astype(int) + 1, 'alt': bed['alt']}, index=bed.index)
    if 'ref' in bed.columns:
        keys.insert(2, 'ref', bed['ref'])
    return keys


def traitgym_features(dataset):
    '''TraitGym's features/CADD.parquet of a dataset, with the coordinates of its test.parquet (same row order).'''
    from huggingface_hub import hf_hub_download
    get = lambda name: pd.read_parquet(hf_hub_download('songlab/TraitGym', f'{dataset}/{name}', repo_type='dataset'))
    test, features = get('test.parquet'), get('features/CADD.parquet')
    if len(test) != len(features):
        raise ValueError(f'{dataset}: test.parquet has {len(test)} rows and features/CADD.parquet {len(features)}')
    return pd.concat([test[COORDINATES].reset_index(drop=True), features.reset_index(drop=True)], axis=1)


def read_cadd_table(lines):
    '''CADD rows (tab-separated, as written by tabix -h) -> DataFrame. The header is the line starting with #Chrom.'''
    lines = list(lines)
    header = next((i for i, line in enumerate(lines) if line.startswith('#Chrom')), None)
    if header is None:
        raise ValueError('No #Chrom header line in the CADD rows (extract them with tabix -h)')
    text = ''.join(line if line.endswith('\n') else line + '\n' for line in lines[header:])
    # as TraitGym's cadd_process: '.' is a missing value
    df = pd.read_csv(io.StringIO(text), sep='\t', dtype={'#Chrom': str}, na_values=['.'], low_memory=False)
    return df.rename(columns={'#Chrom': 'chrom', 'Pos': 'pos', 'Ref': 'ref', 'Alt': 'alt'})


def query_cadd(keys, cadd_file):
    '''CADD rows at the positions of the variants, read with tabix (every alt and annotation row of each position).'''
    try:
        import pysam
    except ImportError:
        raise SystemExit('Querying CADD needs pysam (pip install pysam; Linux or macOS, WSL on Windows). Or extract '
                         'the rows with tabix and give them with --cadd_rows:\n'
                         f'    tabix -h {cadd_file} -R <positions: chrom and pos, tab-separated> | gzip > rows.tsv.gz')
    positions = keys[['chrom', 'pos']].drop_duplicates().sort_values(['chrom', 'pos'])
    # for a URL, htslib downloads the index (.tbi) to the current directory
    with pysam.TabixFile(cadd_file) as tbx:
        lines = list(tbx.header)
        for chrom, pos in tqdm(positions.itertuples(index=False), total=len(positions), desc='CADD positions'):
            lines += tbx.fetch(str(chrom), int(pos) - 1, int(pos))
    return read_cadd_table(lines)


def read_cadd_rows(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return read_cadd_table(f)


def process_cadd(rows, keys):
    '''
    TraitGym's cadd_process rule on the CADD rows of the variants: the first row of each variant (CADD writes
    one per annotation type, e.g. Transcript and Intergenic), the annotations of CADD_FEATURES, their CADD default
    in place of a missing value, then the columns that are missing for every variant, or constant over the CADD
    rows, are dropped.
    '''
    missing = [f for f in CADD_FEATURES if f not in rows.columns]
    if missing:
        raise ValueError(f'Annotations not in the CADD file: {missing} (TraitGym uses the v1.7 file with annotations)')
    rows = rows.drop_duplicates(COORDINATES)[COORDINATES + list(CADD_FEATURES)]
    V = match(keys, rows)
    for feature, default in CADD_FEATURES.items():
        if default is not None:
            V[feature] = V[feature].fillna(default)
    V = V.dropna(axis=1, how='all')
    constant = rows[V.columns].nunique() <= 1
    return V.loc[:, ~constant]


def match(keys, cadd):
    '''Annotations of each bed row from a table with the CADD coordinates and annotations; every variant must be found.'''
    on = list(keys.columns)
    features = [c for c in cadd.columns if c not in COORDINATES]
    cadd = cadd.astype({'chrom': str}).drop_duplicates(on).set_index(on)[features]
    variants = pd.MultiIndex.from_frame(keys)
    found = variants.isin(cadd.index)
    if not found.all():
        raise ValueError(f'{(~found).sum()} variants have no CADD (wrong genome build or coordinates, or not SNVs), '
                         f'e.g.\n{keys[~found].head().to_string()}')
    return cadd.reindex(variants).set_axis(keys.index)


def main():

    parser = argparse.ArgumentParser('CADD scores and annotations of the variants of a bed file, as a model for the metric scripts')
    parser.add_argument('bed_file', type=str, help='Path to the bed file (the one the language models were run on)')
    parser.add_argument('out_file', type=str, help='Run name, used in the names of the output files. Everything goes to results/pooling_strategies/cadd/<dataset>/')
    parser.add_argument('--traitgym', choices=TRAITGYM_DATASETS, default=None, help='Use the CADD features that TraitGym distributes for this dataset (the bed file must come from it, see prepare_traitgym.py) instead of querying CADD')
    parser.add_argument('--cadd_file', type=str, default=CADD_URL, help='CADD file with annotations, bgzipped and tabix-indexed, path or URL. Default: CADD v1.7 GRCh38 (whole_genome_SNVs_inclAnno.tsv.gz)')
    parser.add_argument('--cadd_rows', type=str, default=None, help='CADD rows of the variants already extracted with tabix -h (tsv or tsv.gz), instead of querying --cadd_file')
    parser.add_argument('--dataset', type=str, default=None, help='Name of the dataset folder. Defaults to the bed file name without the variant_effects_ prefix (variant_effects_disease.bed -> disease)')
    args = parser.parse_args()

    dataset = args.dataset if args.dataset is not None else dataset_name(args.bed_file)
    for arg_name, value in (('out_file', args.out_file), ('dataset', dataset)):
        if Path(value).name != value or value in ('', '.', '..'):
            parser.error(f'{arg_name} must be a plain name, not a path: {value!r}')
    if args.traitgym is not None and args.cadd_rows is not None:
        parser.error('Give --traitgym or --cadd_rows, not both')

    bed = pd.read_csv(args.bed_file, sep='\t')
    bed['chromosome'] = bed['chromosome'].astype(str)
    keys = variant_keys(bed)
    print(f'{len(bed)} variants in {args.bed_file} | matched on {", ".join(keys.columns)}')

    if args.traitgym is not None:
        source = f'traitgym:{args.traitgym}'
        annotations = match(keys, traitgym_features(args.traitgym))
    else:
        source = args.cadd_rows if args.cadd_rows is not None else args.cadd_file
        rows = read_cadd_rows(args.cadd_rows) if args.cadd_rows is not None else query_cadd(keys, args.cadd_file)
        print(f'{len(rows)} CADD rows read from {source}')
        annotations = process_cadd(rows, keys)
    if annotations['RawScore'].isna().any():
        raise ValueError(f'{annotations["RawScore"].isna().sum()} variants have no CADD RawScore')
    n_missing = int(annotations.isna().sum().sum())
    print(f'{annotations.shape[1]} annotations | {n_missing} missing values (filled per fold by the metric scripts)')

    csv_path = scores_path('cadd', dataset, args.out_file)
    emb_path = embeddings_path('cadd', dataset, args.out_file, 'variant')
    names_path = emb_path.parent / f'features_{args.out_file}.txt'
    for path in (csv_path, emb_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    # distance: the column every metric script reads; here CADD's RawScore (TraitGym's CADD.plus.RawScore)
    bed.assign(distance=annotations['RawScore']).to_csv(csv_path)
    X = annotations.to_numpy(np.float32)
    zeros = np.zeros(X.shape[1], np.float32)
    with open(emb_path, 'wb') as f:
        for index, x in zip(annotations.index, X):
            pickle.dump((index, x, zeros), f, protocol=pickle.HIGHEST_PROTOCOL)
    names_path.write_text('\n'.join(annotations.columns) + '\n')

    auc, auprc = auc_auprc(bed['label'].to_numpy(), annotations['RawScore'].to_numpy())
    print(f'AUC RawScore: {auc:.4f} | AUPRC RawScore: {auprc:.4f} (AUPRC of a random classifier: {bed["label"].mean():.4f})')
    append_log(pooling_dir('cadd', dataset) / 'log.txt',
               {'out_file': args.out_file, 'source': source, 'n_variants': len(bed), 'n_features': X.shape[1],
                'missing_values': n_missing, 'AUC': f'{auc:.4f}', 'AUPRC': f'{auprc:.4f}'})
    print(f'Results written to {pooling_dir("cadd", dataset)}')


if __name__ == '__main__':
    main()
