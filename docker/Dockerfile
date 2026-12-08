# Submission image: the challenge's aic_model image with this policy on its Python path.
#
# Build with docker/build.sh, which builds from a clean export of the toolkit (aic/) and this
# repository (plugged_in/) side by side.
#
# It follows aic/docker/aic_model/Dockerfile, adding one COPY, PYTHONPATH and the policy.
FROM docker.io/library/ros:kilted-ros-core AS build

RUN apt update && apt install -y git && curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=0.67.2 bash
ENV PATH="/root/.pixi/bin:$PATH"

COPY aic/aic_example_policies /ws_aic/src/aic/aic_example_policies
COPY aic/aic_model /ws_aic/src/aic/aic_model
COPY aic/aic_interfaces /ws_aic/src/aic/aic_interfaces
COPY aic/aic_utils /ws_aic/src/aic/aic_utils
COPY aic/pixi.toml aic/pixi.lock aic/robostack_mapping.json /ws_aic/src/aic/
COPY aic/pixi_env_setup.sh /ws_aic/src/aic/

# The policy: aic_model imports plugged_in.PluggedIn by name.
COPY plugged_in/plugged_in /ws_aic/policies/plugged_in
ENV PYTHONPATH="/ws_aic/policies"

# --frozen installs exactly what pixi.lock records, without re-resolving against the channels.
SHELL ["/bin/bash", "-c"]
RUN --mount=type=cache,target=/root/.cache/rattler/cache --mount=type=cache,target=/ws_aic/src/aic/.pixi/build \
    cd /ws_aic/src/aic && pixi install --frozen

WORKDIR /ws_aic/src/aic
COPY --chmod=755 <<"EOF" /entrypoint.sh
#!/bin/bash
set -e

export RMW_IMPLEMENTATION=rmw_zenoh_cpp

if [[ -z "$AIC_ROUTER_ADDR" ]]; then
  echo "AIC_ROUTER_ADDR must be provided"
  exit 1
fi

should_enable_acl() {
  [[ "$AIC_ENABLE_ACL" == "true" || "$AIC_ENABLE_ACL" == "1" ]]
}

if should_enable_acl; then
  if [[ ! (-n "$AIC_MODEL_PASSWD" ) ]]; then
    echo "AIC_MODEL_PASSWD must be provided"
    exit 1
  fi
  echo "model:$AIC_MODEL_PASSWD" >> /credentials.txt
fi

ZENOH_CONFIG_OVERRIDE='connect/endpoints=["tcp/'"$AIC_ROUTER_ADDR"'"]'
ZENOH_CONFIG_OVERRIDE+=';transport/shared_memory/enabled=false'
if should_enable_acl; then
  ZENOH_CONFIG_OVERRIDE+=';transport/auth/usrpwd/user="model"'
  ZENOH_CONFIG_OVERRIDE+=';transport/auth/usrpwd/password="'"$AIC_MODEL_PASSWD"'"'
  ZENOH_CONFIG_OVERRIDE+=';transport/auth/usrpwd/dictionary_file="/credentials.txt"'
fi
export ZENOH_CONFIG_OVERRIDE
exec pixi run --as-is ros2 run aic_model aic_model "$@"
EOF

ENTRYPOINT ["/entrypoint.sh"]
CMD ["--ros-args", "-p", "policy:=plugged_in.PluggedIn", "-p", "use_sim_time:=true"]
