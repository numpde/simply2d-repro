"""Supply scientific Compose selection and preflight grants to the shared owner."""

import argparse
import json
from pathlib import Path

from hub.deployment import compose_argv, observed_service_images, configuration_probe, write_argv


def main() -> None:
    """Project declared topology and preflight grants without managing effects."""
    parser = argparse.ArgumentParser()

    parser.add_argument("action", choices=("compose-argv", "config-probe"))
    parser.add_argument("arguments", nargs="+")
    options = parser.parse_args()

    if options.action == "compose-argv":
        (repository_path, deployment_name, argv_output_path) = options.arguments

        write_argv(argv_output_path, compose_argv(repository_path, deployment_name, inference=True, provider=True))
    else:
        (rendered, facts, prefix) = options.arguments
        document = json.loads(Path(rendered).read_text())
        image = observed_service_images(document, ("provider",), image_facts_path=Path(facts))["provider"]
        configuration_probe(document, "provider", image, prefix)


if __name__ == "__main__":
    main()
