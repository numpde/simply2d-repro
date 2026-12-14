"""Supply scientific Compose selection and preflight grants to the shared owner."""

import argparse
import json
import re
from pathlib import Path

from hub.deployment import observed_service_images, service_probe, write_argv


def main() -> None:
    """Project declared topology and preflight grants without managing effects."""
    parser = argparse.ArgumentParser()

    parser.add_argument("action", choices=("compose-argv", "images", "config-probe"))
    parser.add_argument("arguments", nargs="+")
    options = parser.parse_args()

    if options.action == "compose-argv":
        (root, deployment, output) = options.arguments
        root = Path(root).resolve(strict=True)

        if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", deployment) is None:
            raise ValueError("Select an existing deployment by its directory name.")

        directory = root / "deployments" / deployment

        if not directory.is_dir():
            raise ValueError(f"Cannot select deployment {deployment}: directory is absent.")

        arguments = ["compose", "--project-directory", str(root), "--env-file", "/dev/null"]

        for path in (
            root / "compose/inference.yaml",
            directory / "compose.yaml",
            root / "compose/provider.yaml",
            directory / "provider.yaml",
        ):
            arguments.extend(("-f", str(path)))

        write_argv(output, arguments)
    elif options.action == "images":
        (rendered, output) = options.arguments
        services = json.loads(Path(rendered).read_text())["services"]

        write_argv(output, [service["image"] for service in services.values()])
    else:
        (rendered, facts, prefix) = options.arguments
        document = json.loads(Path(rendered).read_text())
        image = observed_service_images(document, ("provider",), image_facts_path=Path(facts))["provider"]
        service = document["services"]["provider"]
        mounts = [mount for mount in service.get("volumes", []) if mount["type"] == "bind"]

        service_probe(document, "provider", image, prefix, [*service["command"], "--check-config"], mounts)


if __name__ == "__main__":
    main()
