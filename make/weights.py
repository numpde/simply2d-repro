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
            (options.directory / checkpoint_name).chmod(0o444)

            options.directory.chmod(0o755)

        with (options.directory / checkpoint_name).open("rb") as checkpoint_file:
            if checkpoint_file.seek(0, 2) != checkpoint_declaration["bytes"]:
                raise ValueError(f"Cannot verify {checkpoint_name}: checkpoint size differs from the release.")

            checkpoint_file.seek(0)

            if hashlib.file_digest(checkpoint_file, "sha256").hexdigest() != checkpoint_declaration["sha256"]:
                raise ValueError(f"Cannot verify {checkpoint_name}: checkpoint SHA-256 differs from the release.")

        print(f"Verified {checkpoint_declaration['nucleus']}: {checkpoint_name}", flush=True)


if __name__ == "__main__":
    main()
