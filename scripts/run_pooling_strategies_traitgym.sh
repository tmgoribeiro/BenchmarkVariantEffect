#!/bin/bash
# Every pooling strategy and every metric for every model on the TraitGym datasets:
#   1. predict_variant_effects_pooling_strategies.py: cosine at the variant, avg_n{n}, ccs_n{n} and cls (zero-shot),
#      CADD included, as one more model, cadd (TraitGym's CADD files; RawScore and annotations)
#   2. MLP and random forest on the embeddings of each model: at the variant (no pooling), n{n} and cls; CADD: its
#      annotations (variant only)
#   3. the six ensembles, with all the language models (only the models with a [CLS] token for cls) and with
#      AlphaGenome + Borzoi, and the same two with CADD added (cosine_distance and variant only, the files CADD has)
#   4. the gated fusion (scripts/gated_fusion) of the same four combinations, on the variant embeddings, with the
#      same folds and metric as the ensembles
# Steps 2 to 4 run once per cross-validation in CVS: stratified (5 stratified folds) and chrom
# (leave-one-chromosome-out with the per-chromosome weighted AUPRC, as in TraitGym; files end in _chrom).
#
# Run from the repository root, after scripts/run_variant_effects_traitgym.sh has created the bed files:
#
#     bash scripts/run_pooling_strategies_traitgym.sh
#
# SKIP_EMBED=1 skips the language models of step 1 (embeddings already in results/pooling_strategies/); CADD
# takes seconds and is always prepared. CVS=chrom (or CVS=stratified)
# runs a single cross-validation. PYTHON and GENOME can be overridden from the environment, as in
# run_variant_effects_traitgym.sh.

PYTHON=${PYTHON:-python3}
GENOME=${GENOME:-data/genomes/GRCh38.primary_assembly.genome.fa}
BED_DIR=data/variant_effects
CONTEXT=1024
CAUSAL_CONTEXT=2047
NEIGHBOURS="2 8 32 128"
CVS=${CVS:-"stratified chrom"}   # cross-validations of steps 2 and 3

MODELS="dnabert2 grover hyenadna ag nt borzoi"
COMBOS=("$MODELS" "ag borzoi")   # the model combinations of the ensembles and of the gated fusion (each also + cadd)
CLS_MODELS="dnabert2 grover nt"   # the models with a [CLS] token
POOLINGS="variant n2 n8 n32 n128"   # variant: the variant position alone, no pooling
SCORES="cosine_distance avg_n2 avg_n8 avg_n32 avg_n128 ccs_n2 ccs_n8 ccs_n32 ccs_n128"
METRICS=scripts/scripts_metrics
PCA4="--n_components 256"   # strat_4: PCA 256 per model, the setting of the tables (its default is 128)
FAILED=()

checkpoint () {
    case $1 in
        dnabert2) echo zhihan1996/DNABERT-2-117M ;;
        grover)   echo pretrained_models/grover ;;
        nt)       echo InstaDeepAI/nucleotide-transformer-v2-500m-multi-species ;;
        hyenadna) echo pretrained_models/hyenadna/hyenadna-small-32k-seqlen ;;
        borzoi)   echo johahi/borzoi-replicate-0 ;;
        ag)       echo pretrained_models/alphagenome/model_all_folds.safetensors ;;  # needs a CUDA GPU
    esac
}

# runs a command, and remembers its name if it fails
try () {
    NAME=$1
    echo "=== $NAME"
    "${@:2}" || FAILED+=("$NAME")
}

run_dataset () {
    DATASET=$1    # results folder: mendelian or complex
    PREFIX=$2     # run name prefix: tgm2048 or tgc2048
    TRAITGYM=$3   # TraitGym dataset the bed file comes from, for its CADD files
    BED=$BED_DIR/traitgym_$DATASET.bed

    if [ -z "$SKIP_EMBED" ]; then
        [ -f "$BED" ] || { echo "Bed file not found: $BED (run scripts/run_variant_effects_traitgym.sh first)" >&2; exit 1; }
        [ -f "$GENOME" ] || { echo "Reference genome not found: $GENOME (set GENOME=<path to the GRCh38 fasta>)" >&2; exit 1; }
        for MODEL in $MODELS; do
            CONTEXT_MODEL=$CONTEXT
            [ "$MODEL" = hyenadna ] && CONTEXT_MODEL=$CAUSAL_CONTEXT
            try "pooling ${PREFIX}_$MODEL" $PYTHON scripts/predict_variant_effects_pooling_strategies.py \
                $BED ${PREFIX}_$MODEL $MODEL $(checkpoint $MODEL) $GENOME \
                --extra_context $CONTEXT_MODEL --neighbours $NEIGHBOURS --dataset $DATASET
        done
    fi
    [ -f "$BED" ] || { echo "Bed file not found: $BED (run scripts/run_variant_effects_traitgym.sh first)" >&2; exit 1; }
    [ -f "$GENOME" ] || { echo "Reference genome not found: $GENOME (set GENOME=<path to the GRCh38 fasta>)" >&2; exit 1; }
    # CADD: the checkpoint is the TraitGym dataset whose CADD files are used
    try "pooling ${PREFIX}_cadd" $PYTHON scripts/predict_variant_effects_pooling_strategies.py \
        $BED ${PREFIX}_cadd cadd $TRAITGYM $GENOME --extra_context $CONTEXT --dataset $DATASET

    for CV in $CVS; do
        # single models: MLP, random forest and PCA + MLP on every pooling (CADD: its annotations, in variant/)
        for MODEL in $MODELS cadd; do
            P_MODEL=$POOLINGS
            [[ " $CLS_MODELS " == *" $MODEL "* ]] && P_MODEL="$POOLINGS cls"
            [ "$MODEL" = cadd ] && P_MODEL=variant
            for POOLING in $P_MODEL; do
                try "mlp $DATASET $MODEL $POOLING $CV" $PYTHON $METRICS/classifiers/calculate_classifier_AUC.py $MODEL $DATASET ${PREFIX}_$MODEL --pooling $POOLING --cv $CV
                try "rf $DATASET $MODEL $POOLING $CV" $PYTHON $METRICS/classifiers/calculate_forest_classifier_AUC.py $MODEL $DATASET ${PREFIX}_$MODEL --pooling $POOLING --cv $CV
                try "pca $DATASET $MODEL $POOLING $CV" $PYTHON $METRICS/ensemble/strat_4_Model_PCA.py $DATASET --models $MODEL --out_files "${PREFIX}_{model}" --pooling $POOLING --cv $CV $PCA4
            done
        done

        for COMBO in "${COMBOS[@]}"; do
            # ensembles of the distances (cls: the [CLS] models, only with all the models)
            for SCORE in $SCORES cls; do
                ENS=$COMBO
                if [ "$SCORE" = cls ]; then [ "$COMBO" = "$MODELS" ] && ENS=$CLS_MODELS || continue; fi
                for STRAT in strat_1_Cosine_average strat_2_Cosine_LG; do
                    try "$STRAT $DATASET ${ENS// /+} $SCORE $CV" $PYTHON $METRICS/ensemble/$STRAT.py $DATASET --models $ENS --out_files "${PREFIX}_{model}" --score $SCORE --cv $CV
                done
            done

            # ensembles of the embeddings
            for POOLING in $POOLINGS cls; do
                ENS=$COMBO
                if [ "$POOLING" = cls ]; then [ "$COMBO" = "$MODELS" ] && ENS=$CLS_MODELS || continue; fi
                for STRAT in strat_3_PCA strat_4_Model_PCA strat_5_Model_Clf_avg strat_6_Model_Clf_LG; do
                    try "$STRAT $DATASET ${ENS// /+} $POOLING $CV" $PYTHON $METRICS/ensemble/$STRAT.py $DATASET --models $ENS --out_files "${PREFIX}_{model}" --pooling $POOLING --cv $CV $([ $STRAT = strat_4_Model_PCA ] && echo $PCA4)
                done
            done

            # the same ensembles with CADD added: its RawScore with the cosine distances, its annotations with the embeddings
            for STRAT in strat_1_Cosine_average strat_2_Cosine_LG; do
                try "$STRAT $DATASET ${COMBO// /+}+cadd cosine_distance $CV" $PYTHON $METRICS/ensemble/$STRAT.py $DATASET --models $COMBO cadd --out_files "${PREFIX}_{model}" --score cosine_distance --cv $CV
            done
            for STRAT in strat_3_PCA strat_4_Model_PCA strat_5_Model_Clf_avg strat_6_Model_Clf_LG; do
                try "$STRAT $DATASET ${COMBO// /+}+cadd variant $CV" $PYTHON $METRICS/ensemble/$STRAT.py $DATASET --models $COMBO cadd --out_files "${PREFIX}_{model}" --pooling variant --cv $CV $([ $STRAT = strat_4_Model_PCA ] && echo $PCA4)
            done

            # gated fusion of the same combination, without and with CADD (variant embeddings)
            for GATED in "$COMBO" "$COMBO cadd"; do
                try "gated $DATASET ${GATED// /+} $CV" $PYTHON scripts/gated_fusion/gated_fusion.py --dataset $DATASET --models $GATED --run_template "${PREFIX}_{model}" --cv $CV
            done
        done
    done
}

run_dataset mendelian tgm2048 mendelian_traits_matched_9
run_dataset complex tgc2048 complex_traits_matched_9

if [ ${#FAILED[@]} -eq 0 ]; then
    echo "=== All runs finished. Results in results/<script>/<model>/<dataset>/"
else
    echo "=== Finished, but these runs failed: ${FAILED[*]}" >&2
    exit 1
fi
