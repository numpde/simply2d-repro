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
        (repository_path, deployment_name, argv_output_path) = options.arguments
        repository_root = Path(repository_path).resolve(strict=True)

        if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", deployment_name) is None:
            raise ValueError(f"Cannot select {deployment_name=}: use lowercase letters, digits, underscores or hyphens, starting with a letter or digit.")

        deployment_directory = repository_root / "deployments" / deployment_name

        if not deployment_directory.is_dir():
            raise ValueError(f"Cannot select {deployment_name=}: {deployment_directory=!s} is not a directory.")

        compose_arguments = ["compose", "--project-directory", str(repository_root), "--env-file", "/dev/null"]

        for compose_path in (
            repository_root / "compose/inference.yaml",
            deployment_directory / "compose.yaml",
            repository_root / "compose/provider.yaml",
            deployment_directory / "provider.yaml",
        ):
            compose_arguments.extend(("-f", str(compose_path)))

        write_argv(argv_output_path, compose_arguments)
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
