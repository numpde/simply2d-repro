# Tests capture source; durable model assets stay in the original checkout.
override export SIMPLY2D_CHECKPOINTS := $(REPOSITORY_ROOT)/data/checkpoints

.PHONY: weights/download weights/check test/model
weights/download: ## Acquire the six declared checkpoint members through the shared transfer owner.
weights/check: ## Verify the six durable checkpoints offline.
weights/download weights/check:
	@$(provider_inputs); route=none; \
	if [[ '$(@F)' == download ]]; then route=$$(choose_network_interface "$$NETWORK_INTERFACE_INPUT" "$$NETWORK_INTERFACE_INPUT_ORIGIN"); fi; \
	exec bash "$(REPOSITORY_ROOT)/make/weights.sh" "$$NMR_SELECTED_DOCKER_ENDPOINT" '$(@F)' "$$route"

test/model: ## Qualify all six actual checkpoints on CPU before any CUDA qualification.
	@$(provider_inputs); exec bash "$(provider_tools)/test.sh" "$(REPOSITORY_ROOT)" "$$NMR_SELECTED_DOCKER_ENDPOINT" worker-cuda model "$$REPRO_TEST_PATTERN" 1
