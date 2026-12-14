"""Checkpoint admission protects the exact decoder input and partial state."""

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
    """Use tiny real checkpoints to challenge the binding's file and resource ownership."""

    def new_predictor(self, *, checkpoint_directory: str, checkpoint_sha256: str) -> prediction.Predictor:
        """Select one carbon file without requiring a published model download."""

        return prediction.Predictor(
            models=[
                {
                    "nucleus": "13C",
                    "route": "carbon",
                    "member": "models/carbon.pt",
                    "sha256": checkpoint_sha256,
                    "precision": "fp32",
                }
            ],
            directory=checkpoint_directory,
            device="cpu",
            limits=work_limits(),
        )

    def save_checkpoint(self, checkpoint_path: Path) -> str:
        """Write a decodable native model and return its exact serialized digest."""
        model_dimensions = {"hid": 4, "heads": 1, "depth": 0, "pred_hid": 4}
        native_model = prediction.GraphGPS(**model_dimensions)

        torch.save(
            {"dims": model_dimensions, "model": native_model.state_dict(), "y_mean": 2.0, "y_std": 3.0},
            checkpoint_path,
        )

        return sha256(checkpoint_path.read_bytes()).hexdigest()

    def test_digest_mismatch_refuses_before_native_checkpoint_decoding(self) -> None:
        """Unverified bytes must never reach the native decoder."""

        with TemporaryDirectory() as checkpoint_directory:
            checkpoint_path = Path(checkpoint_directory) / "carbon.pt"

            checkpoint_path.write_bytes(b"changed checkpoint")

            carbon_predictor = self.new_predictor(
                checkpoint_directory=checkpoint_directory,
                checkpoint_sha256=sha256(b"selected checkpoint").hexdigest(),
            )

            self.addCleanup(carbon_predictor.close)

            with patch.object(prediction.torch, "load") as checkpoint_decoder:
                with self.assertRaises(ValueError):
                    carbon_predictor.load()

                checkpoint_decoder.assert_not_called()

    def test_path_replacement_does_not_swap_the_verified_decoder_input(self) -> None:
        """Replacing the pathname cannot replace the handle already admitted for decoding."""

        with TemporaryDirectory() as checkpoint_directory:
            checkpoint_path = Path(checkpoint_directory) / "carbon.pt"
            checkpoint_sha256 = self.save_checkpoint(checkpoint_path)

            carbon_predictor = self.new_predictor(
                checkpoint_directory=checkpoint_directory,
                checkpoint_sha256=checkpoint_sha256,
            )

            self.addCleanup(carbon_predictor.close)
            native_torch_load = torch.load
            decoded_source_handles: list[BinaryIO] = []

            def replace_checkpoint_path(verified_source: BinaryIO, **load_options: object) -> dict:
                """Swap directory entries after verification, then decode the admitted handle."""
                replacement_path = checkpoint_path.with_suffix(".replacement")

                replacement_path.write_bytes(b"unverified replacement")
                replacement_path.replace(checkpoint_path)
                decoded_source_handles.append(verified_source)

                return native_torch_load(verified_source, **load_options)

            with patch.object(prediction.torch, "load", side_effect=replace_checkpoint_path):
                carbon_predictor.load()

            self.assertEqual(1, len(decoded_source_handles))
            self.assertEqual(checkpoint_sha256, carbon_predictor.identities[0].sha256)
            self.assertEqual(2.0, carbon_predictor.loaded["13C"]["checkpoint"]["y_mean"])
            self.assertEqual(b"unverified replacement", checkpoint_path.read_bytes())
            self.assertTrue(decoded_source_handles[0].closed)

    def test_partial_initialization_remains_available_to_its_cleanup_owner(self) -> None:
        """Failed device transfer leaves partial allocations reachable until close."""

        with TemporaryDirectory() as checkpoint_directory:
            checkpoint_path = Path(checkpoint_directory) / "carbon.pt"
            checkpoint_sha256 = self.save_checkpoint(checkpoint_path)

            carbon_predictor = self.new_predictor(
                checkpoint_directory=checkpoint_directory,
                checkpoint_sha256=checkpoint_sha256,
            )

            self.addCleanup(carbon_predictor.close)
            device_transfer_error = RuntimeError("device transfer failed")

            with (
                patch.object(prediction.GraphGPS, "to", side_effect=device_transfer_error),
                self.assertRaises(RuntimeError) as initialization_error,
            ):
                carbon_predictor.load()

            self.assertIs(device_transfer_error, initialization_error.exception)
            self.assertIn("13C", carbon_predictor.loaded)
            carbon_predictor.close()
            self.assertEqual({}, carbon_predictor.loaded)
            self.assertEqual([], carbon_predictor.identities)
