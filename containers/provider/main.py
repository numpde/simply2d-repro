"""Run the NMR API provider using the selected deployment."""

import argparse
import asyncio
import pathlib
from functools import partial
from hashlib import sha256

from application import CONSUMER_ID, DISPLAY_NAME, open_application
from job_input import INTERPRETER_PROMPT, input_pre_start_delay_seconds
from provider_core.adapters.nmr.v1.hello import hello_body
from provider_core.configuration import ConfigurationSnapshot
from provider_core.delivery_worker import require_delivery_retry_settings
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.diagnostic_text import DEFAULT_LOG_LEVEL, configure_logging
from provider_core.execution import ConditionRecovery, ObservationRecovery, require_execution_settings
from provider_core.hello_publisher import fixed_hello_retry_policy
from provider_core.interpreter_settings import InterpreterSettings, read_interpreter_endpoints
from provider_core.job_service import HostFailurePolicy, JobOffering, JobService, JobServicePolicy, serve_provider
from provider_core.lifetime import ProviderLifetime
from provider_core.provider_clients import ProviderClients
from provider_core.service_admission import ServiceAdmissionSettings
from provider_core.shared_grants import SharedGrants
from provider_core.validation.upstream.nmr.v1.hello import AnalysisOffering


def load_interpreter_settings(interpreter_configuration: dict) -> InterpreterSettings:
    """Use the deployment's endpoint grants and transport for every interpretation."""

    return InterpreterSettings.from_config(
        {
            "endpoints": read_interpreter_endpoints(interpreter_configuration["directory"]),
            "policy": interpreter_configuration["policy"],
            "transport": interpreter_configuration["transport"],
        }
    )


async def serve(*, config: pathlib.Path, check_config: bool = False) -> None:
    """Keep the model loaded while the SDK job service consumes API work."""
    config = config.absolute()
    startup_snapshot = ConfigurationSnapshot.load(config)
    deployment = startup_snapshot.document
    release_snapshot = ConfigurationSnapshot.load(deployment["model"]["release_file"])
    startup_reporting = ReportingSettings.from_config(deployment)

    configure_logging(
        startup_reporting.logging_level_name,
        namespaces=startup_reporting.logging_namespaces,
    )

    load_reporting = partial(ReportingSettings.load, config)
    about = pathlib.Path(__file__).with_name("about")
    provider_description = (about / "provider.md").read_text(encoding="utf-8").strip()
    offering_description = (about / "hello.md").read_text(encoding="utf-8").strip()

    provider_generation = sha256(
        startup_snapshot.revision_bytes
        + b"\0"
        + release_snapshot.revision_bytes
        + b"\0"
        + provider_description.encode()
        + b"\0"
        + offering_description.encode()
        + b"\0"
        + INTERPRETER_PROMPT.encode()
    ).hexdigest()

    api_clients = ProviderClients.from_config(deployment["api"], grants=SharedGrants(**deployment["shared"]))
    interpreter_settings = load_interpreter_settings(deployment["interpreter"])

    service_policy = JobServicePolicy(**deployment["service"]["policy"])

    observation_recovery = ObservationRecovery(
        **deployment["service"]["observation_recovery"],
        on_retry=JobService.retry_notice,
        on_recovered=JobService.recovery_notice,
    )

    condition_recovery = ConditionRecovery(
        **deployment["service"]["condition_recovery"],
        on_retry=JobService.retry_notice,
        on_recovered=JobService.recovery_notice,
    )

    service_admission = ServiceAdmissionSettings.from_config(deployment["service"])
    allowed_job_states = frozenset(deployment["service"]["allowed_job_states"])
    delivery_retry = deployment["service"]["delivery_retry"]

    require_execution_settings(
        allowed_job_states=allowed_job_states,
        poll_seconds=service_policy.observation_seconds,
        task_settle_seconds=service_policy.settle_seconds,
    )

    require_delivery_retry_settings(delivery_retry["initial_seconds"], delivery_retry["max_seconds"])

    analysis_offering = AnalysisOffering(deployment["offering"]["analysis_kind"], offering_description)

    hello_body(display_name=DISPLAY_NAME, description=provider_description, analysis_offerings=(analysis_offering,))

    provider_lifetime = ProviderLifetime(pathlib.Path(deployment["service"]["lifetime_directory"]))

    application_resources = open_application(
        deployment=deployment,
        release_document=release_snapshot.document,
        interpreter_settings=interpreter_settings,
        load_reporting=load_reporting,
    )

    def new_service(application_state: tuple, *, stopping: asyncio.Event) -> JobService:
        (scientific_provider, new_session) = application_state

        return JobService(
            provider_ref=api_clients.provider_ref,
            offerings=(
                JobOffering(
                    announcement=analysis_offering,
                    host=scientific_provider.inference.host,
                    consumer_id=CONSUMER_ID,
                    generation=provider_generation,
                    new_session=new_session,
                    input_pre_start_delay_seconds=partial(input_pre_start_delay_seconds, interpreter_settings),
                    maximum_terminal_bytes=service_admission.maximum_terminal_bytes,
                ),
            ),
            host_failure_policy=HostFailurePolicy.STOP,
            limits=service_admission.limits,
            maximum_preparations=service_admission.maximum_preparations,
            display_name=DISPLAY_NAME,
            description=provider_description,
            policy=service_policy,
            new_api=api_clients.new_api,
            new_delivery=api_clients.new_delivery,
            stopping=stopping,
            execution_stopping=stopping,
            allowed_job_states=allowed_job_states,
            delivery_retry_initial_seconds=delivery_retry["initial_seconds"],
            delivery_retry_max_seconds=delivery_retry["max_seconds"],
            observation_recovery=observation_recovery,
            condition_recovery=condition_recovery,
            new_hello_retry_policy=partial(
                fixed_hello_retry_policy,
                retry_seconds=observation_recovery.backoff_max_seconds,
            ),
            on_hello_accepted=None,
            pre_start_delay_seconds=None,
            diagnostic_secrets=interpreter_settings.diagnostic_secrets,
            reporting=startup_reporting,
        )

    if check_config:
        return

    await serve_provider(
        lifetime=provider_lifetime,
        resources=application_resources,
        new_service=new_service,
        diagnostic_secrets=interpreter_settings.diagnostic_secrets,
        reporting=startup_reporting,
    )


if __name__ == "__main__":
    configure_logging(DEFAULT_LOG_LEVEL)
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", required=True, type=pathlib.Path)
    parser.add_argument("--check-config", action="store_true")
    args = vars(parser.parse_args())

    asyncio.run(serve(**args))
