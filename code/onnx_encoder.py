"""Minimal ONNX Runtime sentence encoder (CPU), optionally with dynamic uint8 weight quantisation.

Runs on the CPU; pooling follows each model's model card
(CLS for BGE, mean pooling for E5 / GTE / MiniLM). Embeddings are L2-normalised.
"""
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

POOLING = {"BAAI/bge-small-en-v1.5": "cls", "intfloat/e5-small-v2": "mean", "thenlper/gte-small": "mean",
           "sentence-transformers/all-MiniLM-L6-v2": "mean"}
ONNX_FILE = {"BAAI/bge-small-en-v1.5": "onnx/model.onnx", "intfloat/e5-small-v2": "model.onnx",
             "thenlper/gte-small": "onnx/model.onnx", "sentence-transformers/all-MiniLM-L6-v2": "onnx/model.onnx"}


class OnnxEncoder:
    def __init__(self, name, max_len=256, quantize=True, threads=None):
        self.name, self.max_len, self.pool = name, max_len, POOLING[name]
        self.tok = AutoTokenizer.from_pretrained(name)
        path = hf_hub_download(name, ONNX_FILE[name])
        if quantize:
            qpath = Path(path).with_name(Path(path).stem + "_quint8.onnx")
            if not qpath.exists():
                from onnxruntime.quantization import QuantType, quantize_dynamic
                quantize_dynamic(path, str(qpath), weight_type=QuantType.QUInt8)
            path = str(qpath)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or int(os.environ.get("ENC_THREADS", os.cpu_count()))
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # don't starve other jobs
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch_size=64):
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for s in range(0, len(texts), batch_size):
            ids = order[s:s + batch_size]
            enc = self.tok([texts[i] for i in ids], padding=True, truncation=True, max_length=self.max_len,
                           return_tensors="np")
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self.inputs}
            if "token_type_ids" in self.inputs and "token_type_ids" not in feed:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            h = self.sess.run(None, feed)[0]
            if self.pool == "cls":
                e = h[:, 0]
            else:
                m = enc["attention_mask"][..., None].astype(np.float32)
                e = (h * m).sum(1) / np.maximum(m.sum(1), 1e-9)
            out[ids] = e / np.linalg.norm(e, axis=1, keepdims=True)
        return out
