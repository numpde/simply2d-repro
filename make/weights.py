"""Select publisher members; the released acquisition owner transfers their bytes."""

import argparse
import hashlib
from pathlib import Path
import tomllib


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("action", choices=("download", "check"))
    parser.add_argument("--directory", type=Path, required=True)
    options = parser.parse_args()

    with Path("model/release.toml").open("rb") as source:
        models = tomllib.load(source)["models"]

    for model in models:
        name = Path(model["member"]).name

        if options.action == "download":
            from acquisition_tool.adapters.public_release import fetch_sized_artifact

            fetch_sized_artifact(
                options.directory,
                url=model["url"],
                name=name,
                size=model["bytes"],
                digest=model["sha256"],
                algorithm="sha256",
            )

            # Public artifacts must be readable by the unprivileged inference UID.
            # Only the acquisition owner can write the directory or resume partials.
            (options.directory / name).chmod(0o444)

            options.directory.chmod(0o755)

        with (options.directory / name).open("rb") as source:
            if source.seek(0, 2) != model["bytes"]:
                raise ValueError(f"Cannot verify {name}: checkpoint size differs from the release.")

            source.seek(0)

            if hashlib.file_digest(source, "sha256").hexdigest() != model["sha256"]:
                raise ValueError(f"Cannot verify {name}: checkpoint SHA-256 differs from the release.")

        print(f"Verified {model['nucleus']}: {name}", flush=True)


if __name__ == "__main__":
    main()
