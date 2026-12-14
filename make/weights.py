"""Select publisher members; the released acquisition owner transfers their bytes."""

import argparse
import hashlib
import tomllib
from pathlib import Path


def main() -> None:
    """Acquire or verify the declared public checkpoints in their durable pool."""
    parser = argparse.ArgumentParser()

    parser.add_argument("action", choices=("download", "check"))
    parser.add_argument("--directory", type=Path, required=True)
    options = parser.parse_args()

    with Path("model/release.toml").open("rb") as release_source:
        selected_checkpoints = tomllib.load(release_source)["models"]

    for checkpoint_declaration in selected_checkpoints:
        checkpoint_name = Path(checkpoint_declaration["member"]).name
        checkpoint_path = options.directory / checkpoint_name
        expected_checkpoint_bytes = checkpoint_declaration["bytes"]
        expected_checkpoint_sha256 = checkpoint_declaration["sha256"]

        if options.action == "download":
            from acquisition_tool.adapters.public_release import fetch_sized_artifact

            fetch_sized_artifact(
                options.directory,
                url=checkpoint_declaration["url"],
                name=checkpoint_name,
                size=checkpoint_declaration["bytes"],
                digest=checkpoint_declaration["sha256"],
                algorithm="sha256",
            )

            # Public artifacts must be readable by the unprivileged inference UID.
            # Only the acquisition owner can write the directory or resume partials.
            checkpoint_path.chmod(0o444)

            options.directory.chmod(0o755)

        with checkpoint_path.open("rb") as checkpoint_file:
            checkpoint_bytes = checkpoint_file.seek(0, 2)

            if checkpoint_bytes != expected_checkpoint_bytes:
                raise ValueError(f"Cannot verify {checkpoint_path=!s}: {checkpoint_bytes=} differs from {expected_checkpoint_bytes=}.")

            checkpoint_file.seek(0)

            checkpoint_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()

            if checkpoint_sha256 != expected_checkpoint_sha256:
                raise ValueError(f"Cannot verify {checkpoint_path=!s}: {checkpoint_sha256=} differs from {expected_checkpoint_sha256=}.")

        print(f"Verified {checkpoint_declaration['nucleus']}: {checkpoint_name}", flush=True)


if __name__ == "__main__":
    main()
