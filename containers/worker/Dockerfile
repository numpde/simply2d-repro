# Shared packaging supplies the complete locked environment; this layer owns
# native script imports and delivery of the upstream MIT notice.
FROM environment AS runner
ENV PYTHONPATH=/opt/inference:/opt/inference/simply2d
WORKDIR /opt/inference
RUN install -d -m 700 -o 65532 -g 65532 /run/runner \
    && install -m 600 -o 65532 -g 65532 /dev/null /run/runner/.owner-session.lock
COPY --from=upstream simply2d/ ./simply2d/
COPY --from=upstream LICENSE README.md /usr/share/doc/simply2d/
COPY --from=model *.py ./
USER 65532:65532
ENTRYPOINT ["python", "-m", "provider_core.runner"]
