set -euo pipefail
export PYTHONPATH=out/e2v_study/lib:scripts:src
export HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3
case "${1:-run}" in
    run)
        .venv/bin/python -u scripts/e2v_features.py
        .venv/bin/python -u scripts/e2v_causal.py
        .venv/bin/python -u scripts/e2v_distill.py
        ;;
    verify) ;;
    *) echo "Usage: bash scripts/run_e2v_study.sh [run|verify]" >&2; exit 2 ;;
esac
.venv/bin/python -u scripts/e2v_study.py all
.venv/bin/python -u scripts/e2v_verify.py
