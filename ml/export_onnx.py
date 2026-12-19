"""Export a LightGBM stay model to ONNX and check it matches LightGBM.

Used by build_final.py. Run directly to re-export artifacts/stay_lgbm_final.txt:
  uv run python ml/export_onnx.py
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from cv import ARTIFACTS


def export_lgbm_onnx(booster: lgb.Booster, X: pd.DataFrame, path: Path) -> dict:
    """Convert, save, and compare ONNX vs LightGBM on X. Returns names + parity numbers."""
    assert list(X.columns) == booster.feature_name()
    onx = convert_lightgbm(booster, initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
                           zipmap=False, target_opset=15)
    path.write_bytes(onx.SerializeToString())
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    p_onnx = sess.run([names[1]], {"input": X.to_numpy(np.float32)})[0]
    p_lgb = booster.predict(X.to_numpy(np.float32))
    diff = np.abs(p_onnx - p_lgb)
    return {"input_name": "input", "prob_output": names[1],
            "size_kb": round(path.stat().st_size / 1024),
            "parity_vs_lightgbm": {"max_abs_diff": float(diff.max()),
                                   "argmax_agreement": float((p_onnx.argmax(1) == p_lgb.argmax(1)).mean())}}


def main() -> None:
    booster = lgb.Booster(model_file=str(ARTIFACTS / "stay_lgbm_final.txt"))
    X = pd.read_csv(ARTIFACTS / "train_features_final.csv")
    print(export_lgbm_onnx(booster, X, ARTIFACTS / "stay_model.onnx"))


if __name__ == "__main__":
    main()
