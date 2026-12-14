"""Checkpoint admission must protect the exact decoder input and partial state."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from unittest import TestCase
from unittest.mock import patch

import prediction
import torch
from scientific_cases import work_limits


class CheckpointBoundaryTests(TestCase):
    def predictor(self, *, directory: str, digest: str) -> prediction.Predictor:
        return prediction.Predictor(
            models=[
                {
                    'nucleus': "13C",
                    'route': "carbon",
                    'member': "models/carbon.pt",
                    'sha256': digest,
                    'precision': "fp32",
                }
            ],
            directory=directory,
            device="cpu",
            limits=work_limits(),
        )

    def checkpoint(self, path: Path) -> str:
        dims = {'hid': 4, 'heads': 1, 'depth': 0, 'pred_hid': 4}
        model = prediction.GraphGPS(**dims)

        torch.save({'dims': dims, 'model': model.state_dict(), 'y_mean': 2.0, 'y_std': 3.0}, path)

        return sha256(path.read_bytes()).hexdigest()

    def test_digest_mismatch_refuses_before_native_checkpoint_decoding(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "carbon.pt"

            path.write_bytes(b"changed checkpoint")
            predictor = self.predictor(directory=directory, digest=sha256(b"selected checkpoint").hexdigest())

            self.addCleanup(predictor.close)

            with patch.object(prediction.torch, "load") as decode:
                with self.assertRaises(ValueError):
                    predictor.load()

                decode.assert_not_called()

    def test_path_replacement_does_not_swap_the_verified_decoder_input(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "carbon.pt"
            digest = self.checkpoint(path)
            predictor = self.predictor(directory=directory, digest=digest)

            self.addCleanup(predictor.close)
            native_load = torch.load
            observed = []

            def replace_path(source: BinaryIO, **options: object) -> dict:
                replacement = path.with_suffix(".replacement")

                replacement.write_bytes(b"unverified replacement")
                replacement.replace(path)
                observed.append(source)

                return native_load(source, **options)

            with patch.object(prediction.torch, "load", side_effect=replace_path):
                predictor.load()

            self.assertEqual(1, len(observed))
            self.assertEqual(predictor.identities[0].sha256, digest)
            self.assertEqual(2.0, predictor.loaded["13C"]["checkpoint"]["y_mean"])
            self.assertEqual(b"unverified replacement", path.read_bytes())

    def test_partial_initialization_remains_available_to_its_cleanup_owner(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "carbon.pt"
            digest = self.checkpoint(path)
            predictor = self.predictor(directory=directory, digest=digest)

            self.addCleanup(predictor.close)
            failure = RuntimeError("device transfer failed")

            with patch.object(prediction.GraphGPS, "to", side_effect=failure):
                with self.assertRaises(RuntimeError) as caught:
                    predictor.load()

            self.assertIs(caught.exception, failure)
            self.assertIn("13C", predictor.loaded)
            predictor.close()
            self.assertEqual({}, predictor.loaded)
            self.assertEqual([], predictor.identities)
