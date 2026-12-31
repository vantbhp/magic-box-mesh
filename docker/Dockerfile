# syntax=docker/dockerfile:1.7
# SPDX-License-Identifier: Apache-2.0
# Zero-K8s multi-stage static container image for magic-box-mesh.

FROM --platform=$BUILDPLATFORM golang:1.27.5-bookworm@sha256:d545147393d9f53226bb60624f0f53a6173493c9d3eb456ec800e15b9152036e AS builder

ARG TARGETOS=linux
ARG TARGETARCH=amd64
ARG VERSION=v0.1.1-gate1
ARG GIT_SHA=dev
ARG BUILD_DATE=unknown

WORKDIR /src

# Glob go.su[m] supports both zero-dependency stdlib-only modules and go.sum-backed modules.
COPY go.mod go.su[m] ./
RUN go mod download

COPY cmd/ ./cmd/
COPY internal/ ./internal/

RUN CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} \
    go build -trimpath -buildvcs=false \
    -ldflags="-s -w -X github.com/vantbhp/magic-box-mesh/internal/version.Version=${VERSION} -X github.com/vantbhp/magic-box-mesh/internal/version.Commit=${GIT_SHA} -X github.com/vantbhp/magic-box-mesh/internal/version.BuildDate=${BUILD_DATE}" \
    -o /out/magic-box-mesh ./cmd/magic-box-mesh

FROM gcr.io/distroless/static-debian12:nonroot@sha256:afa5c872c891853ca7fcf1f12c3edb23f7eeef36189728842dd51042ff57f7ab

ARG VERSION=v0.1.1-gate1
ARG GIT_SHA=dev

LABEL org.opencontainers.image.title="magic-box-mesh" \
      org.opencontainers.image.description="Zero-K8s heterogeneous multi-vendor AI inference mesh control plane and OpenAI/Anthropic SSE router" \
      org.opencontainers.image.source="https://github.com/vantbhp/magic-box-mesh" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}"

COPY --from=builder /out/magic-box-mesh /usr/local/bin/magic-box-mesh

USER 65532:65532

EXPOSE 8080 9090

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD ["/usr/local/bin/magic-box-mesh", "healthcheck", "--url", "http://127.0.0.1:9090/healthz"]

ENTRYPOINT ["/usr/local/bin/magic-box-mesh"]
CMD ["version"]
