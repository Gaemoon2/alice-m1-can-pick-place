#!/bin/bash
# Orin 에서 ONNX → TensorRT fp32 엔진 + 정확도 확인. !! GPU 약 1–2분 사용 (AGX 공유자에게 알리고).
#   ~/hgdagger/build_engine.sh <이름>      예) ~/hgdagger/build_engine.sh r1_pp1204_s130k
# 입력 ~/hgdagger/ckpt/<이름>.onnx, <이름>_ref.npz  → 출력 ckpt/<이름>_fp32.engine, trtexec_<이름>_fp32.log
# 통과 기준: bench_trt 의 max_abs_deg_vs_torch ≤ 0.05, p95 < 15 ms
set -euo pipefail
N="$1"; cd ~/hgdagger/ckpt
/usr/src/tensorrt/bin/trtexec --onnx=$N.onnx --saveEngine=${N}_fp32.engine > trtexec_${N}_fp32.log 2>&1 || { tail -20 trtexec_${N}_fp32.log; exit 1; }
grep -E "PASSED|GPU Compute Time: min" trtexec_${N}_fp32.log | tail -2
"${PY:-$HOME/hgdagger/venv/bin/python}" ~/hgdagger/bench/bench_trt.py ${N}_fp32.engine ${N}_ref.npz
