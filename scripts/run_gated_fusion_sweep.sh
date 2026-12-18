#!/bin/bash
# Every configuration of the gated fusion (scripts/gated_fusion) on the two TraitGym datasets, with every model
# and without CADD, so that the two can be compared:
#
#   models    ag borzoi dnabert2 grover hyenadna nt cadd    (every model)
#   models    ag borzoi dnabert2 grover hyenadna nt         (the same without CADD)
#
# The configurations are the versions of the CONFIGURAÇÃO block of scripts/gated_fusion/gated_fusion.py, one axis
# at a time (SWEEP=axes, the default), or every combination of the six structural axes (SWEEP=grid, 84 runs per
# dataset, model set and cross-validation: only for a machine with time to spare).
#
# The baselines (each model alone, concat, mean, stacking) do not depend on the gate: they are computed once per
# dataset, model set and cross-validation, in the run of the default configuration, and the other runs use
# --no_baselines (about 5x faster). The configurations that change the mean or the concat baseline
# (--fusion_level, --modality_dropout, --variant_features) compute them again.
#
# Needs the embeddings of every model in results/pooling_strategies/, CADD included (see
# run_pooling_strategies_traitgym.sh); it checks they are all there before starting:
#
#     bash scripts/run_gated_fusion_sweep.sh
#
# CVS=chrom runs a single cross-validation (chrom has one fold per chromosome, about 4x more folds than
# stratified). DATASETS, MODEL_SETS, SWEEP, BASELINES, PYTHON, THREADS, DEVICE and OUT_ROOT can be overridden
# from the environment. A run whose metrics.json already exists is skipped, so the sweep can be stopped and
# resumed. BASELINES changes what a run computes but not where it writes, so a run first done with
# BASELINES=none is skipped afterwards, baselines and all: delete its folder to compute them.
#
# CHECK=1 only checks that every embedding file is there, and says nothing else if they are: run it once on the
# cluster before submitting an array. LIST=1 prints the runs, numbered, without running them; it is also how to
# count them:
#
#     LIST=1 CVS=chrom bash scripts/run_gated_fusion_sweep.sh | grep -c '^\['     # 52
#
# JOBS=n does n of the runs at the same time, each on one core, and is the way to use a machine with no job
# scheduler. Pick n from the cores and the memory of the machine (a run needs about 1 GiB on mendelian and 2 GiB
# on complex), but not 5 or 10 for the 20 runs of five configurations: the runs that compute the baselines are
# 5x longer than the others and those two values put them all in one or two shards, which is slower than 8.
#
#     nohup env JOBS=8 CVS=chrom bash scripts/run_gated_fusion_sweep.sh > logs/sweep.out 2>&1 &
#     grep -h '^=== gated' logs/sweep-*.out | tail      # which run each of the n is on
#     ls scripts/gated_fusion/results/*/*/*/metrics.json | wc -l    # how many have finished
#
# nohup keeps it running after logging out; inside tmux or screen it is not needed. Each of the n writes to its
# own logs/sweep-<i>.out: the file this prints to only gets the summary, at the end. Do not change this script
# while it is running, git pull included: bash reads a script as it runs it.
#
# SHARD=i/n runs only the runs whose number is i modulo n, to split the sweep over the n tasks of a job array.
# With n equal to the number of runs, each task is one run, which is the most even split (the run of the default
# configuration is about 5x longer than the others: it is the one that computes the baselines). Each task needs
# a single core, and no GPU: the networks are small and one thread is the fastest.
#
#     #SBATCH --array=0-51
#     #SBATCH --cpus-per-task=1
#     #SBATCH --time=12:00:00
#     SHARD=$SLURM_ARRAY_TASK_ID/52 CVS=chrom bash scripts/run_gated_fusion_sweep.sh
#
# The runs of different tasks write to different folders, so the tasks never collide. On a single node, the
# same split over n cores (each run needs about 1 GiB for mendelian and 3 GiB for complex):
#
#     for i in $(seq 0 7); do SHARD=$i/8 CVS=chrom bash scripts/run_gated_fusion_sweep.sh > sweep.$i.log 2>&1 & done; wait

# the repository root, from this script's own path: the sweep can be launched from anywhere (a job array does)
REPO_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$REPO_ROOT" || exit 1

PYTHON=${PYTHON:-python3}
THREADS=${THREADS:-1}       # with networks this small, 1 thread is about 10x faster than several
DEVICE=${DEVICE:-cpu}
CVS=${CVS:-"stratified chrom"}
SWEEP=${SWEEP:-axes}        # axes: one axis at a time; grid: every combination of the six structural axes
JOBS=${JOBS:-1}             # how many runs to do at the same time, each on one core (see the JOBS block below)
BASELINES=${BASELINES:-default}   # which runs compute the baselines: default (only the default configuration,
                                  # which the others are compared against), none (no run: about 5x faster, but
                                  # there is then nothing to compare the gate against) or all
DATASETS=${DATASETS:-"mendelian complex"}
LMS="ag borzoi dnabert2 grover hyenadna nt"
MODEL_SETS=${MODEL_SETS:-"with_cadd without_cadd"}
GATED=scripts/gated_fusion/gated_fusion.py
OUT_ROOT=${OUT_ROOT:-scripts/gated_fusion/results}
DATA_ROOT=results/pooling_strategies
SELF=$REPO_ROOT/scripts/$(basename "$0")

# one thread per run: these networks are small, and several threads are slower, not faster. Without this, MKL
# and OpenMP start one thread per core and the parallel runs fight each other for the cores.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

FAILED=()
SKIPPED=0
RAN=0

prefix () {   # the run name prefix of each dataset, as in run_pooling_strategies_traitgym.sh
    case $1 in
        mendelian) echo tgm2048 ;;
        complex)   echo tgc2048 ;;
        *)         echo "$1" ;;
    esac
}

models_of () {
    case $1 in
        with_cadd)    echo "$LMS cadd" ;;
        without_cadd) echo "$LMS" ;;
        *)            echo "$1" ;;
    esac
}

# --- the configurations: the versions of the CONFIGURAÇÃO block, one axis at a time, as name=options ---
# CONFIGS picks some of them by name, e.g. CONFIGS="default sigmoid consequence vectors sparse"
AXES=(
    "default="                                    # softmax, model, vectors+consequence, vectors, md 0.2, diff
    "sigmoid=--weight_fn sigmoid"                 # 1B: one independent weight (0-1) per model
    "dim=--gate_granularity dim"                  # 2B: one weight per model and per position of the vector
    "consequence=--gate_input consequence"        # 3A: only the consequence (a table of weights per type)
    "vectors=--gate_input vectors"                # 3B: only the vectors of the models
    "scores=--fusion_level scores"                # 4B: late fusion (one score per model, the scores are mixed)
    "residual=--base_model ag"                    # 5B: gated residual with AlphaGenome as the base
    "sparse1=--top_k 1"                           # sparse gating (mixture of experts): only the largest weight
    "sparse2=--top_k 2"                           #   the same with the 2 largest
    "sparse=--top_k 3"                            #   the same with the 3 largest
    "no_dropout=--modality_dropout 0"             # no modality dropout
    "entropy=--entropy_reg 0.01"                  # penalises weights concentrated on a single model
    "diff_mean_cos=--variant_features diff+mean+cos"   # [ALT-REF, (ALT+REF)/2, cosine distance]
)

# --- every combination of the six structural axes (SWEEP=grid) ---
grid_configs () {
    for WEIGHT_FN in softmax sigmoid; do
    for GRAN in model dim; do
    for GATE_IN in vectors+consequence consequence vectors; do
    for LEVEL in vectors scores; do
        # FUSION_LEVEL=scores has a single number per model: GATE_GRANULARITY=dim is not possible
        [ "$LEVEL" = scores ] && [ "$GRAN" = dim ] && continue
        for BASE in none ag; do
        for TOP_K in none 2; do
            echo "${WEIGHT_FN}_${GRAN}_${GATE_IN}_${LEVEL}_base-${BASE}_top-${TOP_K}=--weight_fn $WEIGHT_FN --gate_granularity $GRAN --gate_input $GATE_IN --fusion_level $LEVEL --base_model $BASE --top_k $TOP_K"
        done
        done
    done
    done
    done
    done
}

# the baselines depend on the configuration only through these options (see methods.py: make_mean, make_concat),
# so by default only the default configuration computes them and the others are compared against those.
needs_baselines () {
    case "$BASELINES" in
        none) return 1 ;;
        all)  return 0 ;;
    esac
    case "$1" in
        ""|*--fusion_level*|*--modality_dropout*|*--variant_features*) return 0 ;;
        *) return 1 ;;
    esac
}

# every model of every dataset must have its embeddings: checked once, before a whole array of jobs starts
# and fails one run at a time
check_inputs () {
    MISSING=()
    for DATASET in $DATASETS; do
        for SET in $MODEL_SETS; do
            for MODEL in $(models_of $SET); do
                RUN="$(prefix $DATASET)_$MODEL"
                for F in "$DATA_ROOT/$MODEL/$DATASET/variant/embeddings_${RUN}_variant.pkl" \
                         "$DATA_ROOT/$MODEL/$DATASET/cosine_distance/cosine_distance_${RUN}.csv"; do
                    [ -f "$F" ] || MISSING+=("$F")
                done
            done
        done
    done
    if [ ${#MISSING[@]} -gt 0 ]; then
        printf 'Embedding files not found (run scripts/run_pooling_strategies_traitgym.sh first):\n' >&2
        printf '%s\n' "${MISSING[@]}" | sort -u | sed 's/^/    /' >&2
        exit 1
    fi
}


# the folder gated_fusion.py would write to for these options, asked to the script itself so that the name of
# the configuration never drifts from config_name(). --models comes last: it takes one or more values.
out_dir () {
    $PYTHON - "$OUT_ROOT" "$@" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'scripts/gated_fusion')
out_root, sys.argv = sys.argv[1], [sys.argv[0]] + sys.argv[2:]
import gated_fusion as g
import data as d
args = g.parse_args()
mu = d._metrics_utils()
print((Path(out_root) / '+'.join(args.models) / args.dataset / mu.cv_run_name(g.config_name(args), args)).as_posix())
PY
}


run_one () {
    DATASET=$1; MODELS=$2; CV=$3; CONFIG=$4
    NAME="gated $DATASET ${MODELS// /+} $CV ${5:-${CONFIG:-default}}"
    BASELINES=--no_baselines
    needs_baselines "$CONFIG" && BASELINES=
    # the folder the run would write to, to skip it if it is already done
    DIR=$(out_dir --dataset "$DATASET" --cv "$CV" $CONFIG --models $MODELS)
    if [ -z "$DIR" ]; then
        echo "=== $NAME: could not work out the output folder" >&2
        FAILED+=("$NAME"); return
    fi
    if [ -f "$DIR/metrics.json" ]; then
        echo "--- skipped (already done): $NAME -> $DIR"
        SKIPPED=$((SKIPPED + 1)); return
    fi
    echo "=== $NAME"
    RAN=$((RAN + 1))
    $PYTHON $GATED --dataset "$DATASET" --models $MODELS --run_template "$(prefix $DATASET)_{model}" \
        --cv "$CV" --threads "$THREADS" --device "$DEVICE" --out_root "$OUT_ROOT" $BASELINES $CONFIG \
        || FAILED+=("$NAME")
}

if [ "$SWEEP" = grid ]; then
    mapfile -t AVAILABLE < <(grid_configs)
else
    AVAILABLE=("${AXES[@]}")
fi

# CONFIGS="name name ..." picks some of them, in that order; unset means all of them
CHOSEN=()
if [ -n "${CONFIGS:-}" ]; then
    for WANTED in $CONFIGS; do
        FOUND=
        for ENTRY in "${AVAILABLE[@]}"; do
            [ "${ENTRY%%=*}" = "$WANTED" ] && { CHOSEN+=("$ENTRY"); FOUND=1; break; }
        done
        [ -n "$FOUND" ] || { echo "No configuration is called $WANTED. There is:" >&2
                             printf '    %s\n' "${AVAILABLE[@]%%=*}" >&2; exit 2; }
    done
else
    CHOSEN=("${AVAILABLE[@]}")
fi

# the runs, in order: the default configuration of each dataset, model set and cross-validation comes first,
# because it is the one that computes the baselines
RUNS=()
for DATASET in $DATASETS; do
    for SET in $MODEL_SETS; do
        for CV in $CVS; do
            for ENTRY in "${CHOSEN[@]}"; do
                RUNS+=("$DATASET|$(models_of $SET)|$CV|${ENTRY%%=*}|${ENTRY#*=}")
            done
        done
    done
done

# SHARD=i/n: only the runs whose number is i modulo n, to split the sweep over n jobs of an array
SHARD_I=0; SHARD_N=1
if [ -n "$SHARD" ]; then
    SHARD_I=${SHARD%%/*}; SHARD_N=${SHARD##*/}
    [ "$SHARD_N" -gt 0 ] 2>/dev/null && [ "$SHARD_I" -lt "$SHARD_N" ] 2>/dev/null \
        || { echo "SHARD must be i/n with 0 <= i < n, not $SHARD" >&2; exit 2; }
fi

[ -z "$LIST" ] && check_inputs
[ -n "$CHECK" ] && { echo "=== every embedding file of [$DATASETS] x [$MODEL_SETS] is there"; exit 0; }

# JOBS=n runs n shards of this same script at the same time, one process on one core each, and waits for them.
# The shards have SHARD set, so they go straight to the loop below instead of starting shards of their own.
if [ "$JOBS" -gt 1 ] && [ -z "$SHARD" ] && [ -z "$LIST" ]; then
    mkdir -p logs
    echo "=== $JOBS at a time, started $(date). This process only prints the summary at the end:"
    echo "    the runs are in logs/sweep-0.out to logs/sweep-$((JOBS - 1)).out. Follow them with"
    echo "    grep -h '^=== gated' logs/sweep-*.out | tail      and      tail -qn1 logs/sweep-*.out"
    JOB_PIDS=()
    for j in $(seq 0 $((JOBS - 1))); do
        SHARD=$j/$JOBS JOBS=1 bash "$SELF" > "logs/sweep-$j.out" 2>&1 &
        JOB_PIDS+=($!)
    done
    STATUS=0
    for j in "${!JOB_PIDS[@]}"; do
        wait "${JOB_PIDS[$j]}" || { echo "the runs of logs/sweep-$j.out did not all finish" >&2; STATUS=1; }
    done
    echo "=== finished $(date)"
    grep -h '^=== [0-9]* runs,' logs/sweep-*.out
    exit $STATUS
fi
echo "=== ${#RUNS[@]} runs: ${#CHOSEN[@]} configurations [${CHOSEN[*]%%=*}] x datasets [$DATASETS]" \
     "x model sets [$MODEL_SETS] x cv [$CVS]" $([ "$SHARD_N" -gt 1 ] && echo "| shard $SHARD_I of $SHARD_N")

for i in "${!RUNS[@]}"; do
    [ $((i % SHARD_N)) -eq "$SHARD_I" ] || continue
    IFS='|' read -r DATASET MODELS CV NAME CONFIG <<< "${RUNS[$i]}"
    if [ -n "$LIST" ]; then
        printf '[%d] gated %s %s %s %s %s\n' "$i" "$DATASET" "${MODELS// /+}" "$CV" "$NAME" "$CONFIG"
        continue
    fi
    run_one "$DATASET" "$MODELS" "$CV" "$CONFIG" "$NAME"
done

[ -n "$LIST" ] && exit 0
echo "=== $RAN runs, $SKIPPED skipped"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "=== All runs finished. Results in $OUT_ROOT/<models>/<dataset>/<config>[_chrom]/"
else
    printf '=== Finished, but these runs failed:\n' >&2
    printf '    %s\n' "${FAILED[@]}" >&2
    exit 1
fi
