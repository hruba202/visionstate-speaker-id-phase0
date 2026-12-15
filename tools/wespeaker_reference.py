"""Reference WeSpeaker feature extraction and checksum-verified ONNX inference."""
import hashlib
from pathlib import Path

import numpy as np

MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
MODEL_REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
MODEL_SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
RATE = 16000


class WeSpeaker:
    def __init__(self, path):
        with Path(path).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("ONNX SHA-256 does not match the official WeSpeaker export.")
        import onnxruntime as ort
        import torch
        from torchaudio.compliance import kaldi

        torch.set_num_threads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.torch = torch
        self.kaldi = kaldi
        self.runtime_version = ort.__version__

    def features(self, samples):
        # The reference loads a normalized waveform and multiplies it by 2**15.
        waveform = self.torch.from_numpy(samples.astype(np.float32)).unsqueeze(0)
        features = self.kaldi.fbank(
            waveform, num_mel_bins=80, frame_length=25, frame_shift=10,
            dither=0.0, sample_frequency=RATE, window_type="hamming", use_energy=False,
        )
        return (features - features.mean(dim=0)).numpy()

    def embed(self, features):
        if features.ndim != 2 or features.shape[1] != 80 or not len(features):
            raise ValueError("Expected a nonempty frame-by-80 feature matrix.")
        embedding = self.session.run(
            ["embs"], {"feats": np.asarray(features, dtype=np.float32)[None, ...]}
        )[0].reshape(-1)
        if embedding.shape != (256,) or not np.isfinite(embedding).all():
            raise ValueError("Expected a finite 256-dimensional WeSpeaker embedding.")
        return embedding

    def metadata(self):
        return {
            "repository": MODEL_REPO, "filename": MODEL_FILE, "revision": MODEL_REVISION,
            "sha256": MODEL_SHA256, "license": "CC BY 4.0", "embedding_dimensions": 256,
            "features": "Kaldi 80-bin log-mel, 25/10 ms, Hamming, dither 0, CMN",
            "onnxruntime": self.runtime_version,
        }


def compare_numpy(model, samples, feature_function):
    """Call with an independent function accepting signed PCM samples and the sample rate."""
    reference = model.features(samples)
    candidate = np.asarray(feature_function(samples, RATE), dtype=np.float32)
    if reference.shape != candidate.shape or not np.isfinite(candidate).all():
        raise ValueError("NumPy implementation returned different or nonfinite feature dimensions.")
    first, second = model.embed(reference), model.embed(candidate)
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return {
        "feature_max_abs_error": float(np.max(np.abs(reference - candidate))),
        "embedding_max_abs_error": float(np.max(np.abs(first - second))),
        "embedding_cosine": float(first @ second / denominator) if denominator else None,
    }
