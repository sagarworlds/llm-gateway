# syntax=docker/dockerfile:1

# ---- Build stage -------------------------------------------------------------
# Debian bookworm in both stages: the glibc the binary links against must match
# the distroless runtime image (debian12).
FROM rust:1-bookworm AS builder
WORKDIR /src
COPY . .

# Cache mounts keep the crate registry and build artifacts between builds, so a
# source change does not recompile every dependency. `--locked` builds exactly
# what Cargo.lock says.
RUN --mount=type=cache,id=gateway-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=gateway-cargo-target,target=/src/target \
    cargo build --release --locked -p gateway-server \
 && install -D target/release/gateway-server /out/gateway-server \
 && mkdir -p /out/data

# ---- Runtime stage -----------------------------------------------------------
# Distroless: no shell, no package manager; just libc and the binary.
FROM gcr.io/distroless/cc-debian12:nonroot

COPY --from=builder /out/gateway-server /usr/local/bin/gateway-server
# Writable directory for the SQLite usage database (set `sqlite_path` to
# /data/gateway.db). Numeric ids because distroless has no `chown` to run.
COPY --from=builder --chown=65532:65532 /out/data /data
COPY config.example.toml /etc/gateway/config.example.toml

WORKDIR /data
VOLUME ["/data"]

# Mount your config here: -v ./config.toml:/etc/gateway/config.toml:ro
ENV GATEWAY_CONFIG=/etc/gateway/config.toml
# Listen on 0.0.0.0 in the config (the example does) so the port is reachable.
EXPOSE 8080

USER 65532:65532
# The binary handles SIGTERM itself (graceful shutdown); keep it as PID 1.
ENTRYPOINT ["/usr/local/bin/gateway-server"]
