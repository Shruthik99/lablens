# Pin to the actual latest stable Airflow 3.x release with a -python3.11 tag at build
# time (check https://hub.docker.com/r/apache/airflow/tags) -- 3.3.0 below is a placeholder and should be bumped before first use.
FROM apache/airflow:3.3.0-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Docker initializes a brand-new named volume's content, ownership and permissions from
# whatever already exists at its mount point inside the image at container-create time. If
# this directory doesn't exist yet when docker-compose.yml's hf-cache volume is first
# mounted over it, Docker creates the mount point itself as root:root -- and every
# container here runs as 50000:0 (docker-compose.yml's `user:`), so HF_HOME writes under it
# (prepare_t5/ade_data's datasets.load_dataset) fail with PermissionError. Create it here,
# owned by that same uid:gid, so a fresh hf-cache volume comes up writable from the start.
RUN mkdir -p /opt/airflow/hf_cache && chown 50000:0 /opt/airflow/hf_cache

# Build-time copy lives at the same path the runtime bind mount uses (see
# docker-compose.yml), so the editable install's recorded path stays valid once the
# live repo is mounted over it.
WORKDIR /opt/airflow/lablens
COPY --chown=airflow:root . .

USER airflow
# apache-airflow-providers-fab: the "airflow users create" command (used by
# airflow-init) belongs to the FAB auth manager, not Airflow 3's new default simple
# auth manager -- install explicitly rather than relying on it being bundled.
RUN pip install --no-cache-dir -e ".[pipeline]" apache-airflow-providers-fab

COPY --chown=airflow:root airflow/entrypoint-wrapper.sh /entrypoint-wrapper.sh
USER root
RUN chmod +x /entrypoint-wrapper.sh
USER airflow

ENTRYPOINT ["/entrypoint-wrapper.sh"]
CMD ["bash"]
