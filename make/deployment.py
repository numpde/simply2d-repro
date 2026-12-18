"""Supply scientific Compose selection and preflight grants to the shared owner."""

import argparse
import json
from pathlib import Path

from hub.deployment import compose_argv, observed_service_images, service_probe, write_argv


def main() -> None:
    """Project declared topology and preflight grants without managing effects."""
    parser = argparse.ArgumentParser()

    parser.add_argument("action", choices=("compose-argv", "images", "config-probe"))
    parser.add_argument("arguments", nargs="+")
    options = parser.parse_args()

    if options.action == "compose-argv":
        (repository_path, deployment_name, argv_output_path) = options.arguments

        write_argv(argv_output_path, compose_argv(repository_path, deployment_name, inference=True, provider=True))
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
