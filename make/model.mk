.PHONY: weights/download weights/check weights/extract test/model
weights/download: ## Acquire declared release archives through the explicit network interface.
weights/check: ## Verify acquired archives and selected members offline.
weights/extract: ## Publish verified selected checkpoints into durable data/prepared.
weights/download weights/check weights/extract:
	@$(provider_inputs); route=none; \
	if [[ '$(@F)' == download ]]; then route=$$(choose_network_interface "$$NETWORK_INTERFACE_INPUT" "$$NETWORK_INTERFACE_INPUT_ORIGIN"); fi; \
	exec bash "$(REPOSITORY_ROOT)/make/weights.sh" "$$NMR_SELECTED_DOCKER_ENDPOINT" '$(@F)' "$$route"

test/model: ## Exercise the actual six-checkpoint SDK worker with its explicitly granted GPU.
	@$(provider_inputs); exec bash "$(provider_tools)/test.sh" "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" worker-cuda model "$$REPRO_TEST_PATTERN" 1
