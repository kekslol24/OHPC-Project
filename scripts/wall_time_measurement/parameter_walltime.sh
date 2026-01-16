#!/usr/bin/env bash
#SBATCH --job-name=comp_tuning
#SBATCH --output=comparison_%j.out
#SBATCH --error=comparison_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1   #### Change according to usecase 1 for serial and/or 10/16 for parallel
#SBATCH --mem=64G


source /cfs/earth/scratch/vollmflo/exercises-2025/init_micromamba.sh
micromamba activate ultralytics


NUM_RUNS=10
ITERATIONS_PER_RUN=100000
TOTAL_ITERATIONS=$((NUM_RUNS * ITERATIONS_PER_RUN))

echo "=================================================================="
echo "SOLAR MODEL OPTIMIZATION BENCHMARK"
echo "Total Iterations: $TOTAL_ITERATIONS ($NUM_RUNS runs * $ITERATIONS_PER_RUN iters)"
echo "=================================================================="
echo ""


echo "1. Running Base Script (parameter_optimization.py)..."

START_TIME_1=$(date +%s.%N)
python parameter_optimization.py > run_base.log 2>&1
EXIT_CODE_1=$?
END_TIME_1=$(date +%s.%N)

if [ $EXIT_CODE_1 -ne 0 ]; then
    echo "   [ERROR] Base script failed. Check run_base.log."
    exit 1
fi

DURATION_1=$(python -c "print(f'{${END_TIME_1} - ${START_TIME_1}:.4f}')")
echo "   Done. Duration: ${DURATION_1}s"
echo ""


echo "2. Running Optimized Script (parameter_optimization_optimized.py)..."

START_TIME_2=$(date +%s.%N)
python parameter_optimization_optimized.py > run_opt.log 2>&1
EXIT_CODE_2=$?
END_TIME_2=$(date +%s.%N)

if [ $EXIT_CODE_2 -ne 0 ]; then
    echo "   [ERROR] Optimized script failed. Check run_opt.log."
    exit 1
fi

DURATION_2=$(python -c "print(f'{${END_TIME_2} - ${START_TIME_2}:.4f}')")
echo "   Done. Duration: ${DURATION_2}s"
echo ""


echo "=================================================================="
echo "PERFORMANCE SUMMARY"
echo "=================================================================="


python - <<EOF
t1 = float('${DURATION_1}')
t2 = float('${DURATION_2}')
total_iters = int('${TOTAL_ITERATIONS}')

if t2 == 0: t2 = 0.0001 # Prevent zero division

speedup = t1 / t2
t1_per_iter = (t1 / total_iters) * 1e6  # Microseconds
t2_per_iter = (t2 / total_iters) * 1e6  # Microseconds

# Now we can use quotes freely inside the python block
print(f"{'METRIC':<20} | {'BASE':<15} | {'OPTIMIZED':<15}")
print("-" * 56)
print(f"{'Total Time (s)':<20} | {t1:<15.4f} | {t2:<15.4f}")
print(f"{'Time/Iter (us)':<20} | {t1_per_iter:<15.4f} | {t2_per_iter:<15.4f}")
print("-" * 56)
print(f"SPEEDUP FACTOR: {speedup:.2f}x")
EOF

echo "=================================================================="