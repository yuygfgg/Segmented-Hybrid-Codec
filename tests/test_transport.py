"""Exercise SHC transport using synthetic inputs and the shipped entropy assets."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from segmented_hybrid.config import ASSETS, ModelPaths
from segmented_hybrid.container import read_container, write_container
from segmented_hybrid.lossless.spectrostream_rank import RankCodec
from segmented_hybrid.xhe_raw import build_m4a, extract_m4a, pack_blob, unpack_blob


class TransportTests(unittest.TestCase):
    def test_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.shc"
            chunks = [b"abc", b"", bytes(range(256))]
            write_container(path, {"version": 1}, chunks)
            self.assertEqual(read_container(path), ({"version": 1, "chunk_lengths": [3, 0, 256]}, chunks))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                read_container(path)

    def test_relative_config_and_packaged_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "codec.json"
            path.write_text(json.dumps({"same_l_config": "cfg.json", "same_l_weights": "ae",
                                        "st_model_dir": "st", "ffmpeg": "bin/ffmpeg"}))
            models = ModelPaths.from_json(path)
            self.assertEqual(models.st_model_dir, path.parent / "st")
            self.assertEqual(models.ffmpeg, path.parent / "bin/ffmpeg")
            for asset in (models.st_rank_asset, models.same_qres_asset,
                          models.same_neural_ckpt, models.same_neural_norm):
                self.assertTrue(asset.is_file(), str(asset))

    def test_spectrostream_ties_and_raw_tail(self):
        rank = RankCodec.load(ASSETS / "st_rank16.npz")
        rng = np.random.default_rng(100)
        # Duplicate embeddings require stable ordering by code index.
        embedding = rng.integers(-1, 2, (64, 1024, 2)).astype(np.float32)
        codes = rng.integers(0, 1024, (5, 64))
        codes[0, -2:] = [0, 1023]
        blob = rank.encode(codes, embedding)
        np.testing.assert_array_equal(rank.decode(blob, embedding, expected_t=5), codes)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_neural_same(self):
        from segmented_hybrid.lossless.same_qres_neural import NeuralQresCodec
        codec = NeuralQresCodec(ASSETS / "same_qres.npz", ASSETS / "same_entropy.pt",
                                ASSETS / "same_entropy_norm.json")
        rng = np.random.default_rng(32)
        q = rng.integers(0, 256, (3, 256), dtype=np.uint8)
        aligned = rng.normal(size=q.shape).astype(np.float32)
        lo = rng.uniform(-2, 0, 256).astype(np.float32)
        step = rng.uniform(0.001, 0.1, 256).astype(np.float32)
        blob = codec.encode_with_side(q, aligned, lo, step)
        self.assertEqual(blob[:4], b"SQN2")
        restored, lo_on_wire, step_on_wire = codec.decode_with_side(blob, aligned)
        np.testing.assert_array_equal(restored, q)
        np.testing.assert_array_equal(lo_on_wire, lo.astype(np.float16))
        np.testing.assert_array_equal(step_on_wire, step.astype(np.float16))
        with self.assertRaisesRegex(ValueError, "unsupported SAME-L chunk"):
            codec.decode_with_side(b"SQ01" + blob[4:], aligned)

    def test_xhe_access_units(self):
        info = {"asc": b"\xf9\x48", "sizes": [2, 4, 3], "stts": [(2, 1024), (1, 512)],
                "aus": b"abcdefghi"}
        blob = pack_blob(info)
        self.assertEqual(unpack_blob(blob), info)
        rebuilt = build_m4a(unpack_blob(blob), 2560)
        self.assertEqual(extract_m4a(rebuilt), info)
