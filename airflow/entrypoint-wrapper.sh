#!/usr/bin/env bash
set -e

# Define a container-only DVC remote pointing at the DVC-storage folder mounted into
# this container, in the container user's global DVC config -- not the repo's
# .dvc/config.local. The repo directory is bind-mounted from the Windows host, so
# writing to .dvc/config.local there would leak this container-only path onto the host
# and break `dvc push` / `make data-push` run natively on Windows. `-f` makes this
# idempotent across container restarts.
dvc remote add --global -f containerremote /mnt/dvc-storage

exec /entrypoint "$@"
