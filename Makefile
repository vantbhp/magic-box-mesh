# SPDX-License-Identifier: Apache-2.0

VERSION ?= v0.1.1-gate1
GIT_SHA ?= $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo dev)
BUILD_DATE ?= $(shell date -u +"%Y-%m-%dT%H:%M:%SZ")
BUILD_DIR ?= build

LDFLAGS := -s -w \
	-X github.com/vantbhp/magic-box-mesh/internal/version.Version=$(VERSION) \
	-X github.com/vantbhp/magic-box-mesh/internal/version.Commit=$(GIT_SHA) \
	-X github.com/vantbhp/magic-box-mesh/internal/version.BuildDate=$(BUILD_DATE)

.PHONY: all build build-linux-amd64 build-linux-arm64 build-all test vet fmt fmt-check lint gate1 clean

all: fmt-check vet test build

build:
	@mkdir -p $(BUILD_DIR)
	CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags="$(LDFLAGS)" -o $(BUILD_DIR)/magic-box-mesh ./cmd/magic-box-mesh

build-linux-amd64:
	@mkdir -p $(BUILD_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -buildvcs=false -ldflags="$(LDFLAGS)" -o $(BUILD_DIR)/magic-box-mesh-linux-amd64 ./cmd/magic-box-mesh

build-linux-arm64:
	@mkdir -p $(BUILD_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -buildvcs=false -ldflags="$(LDFLAGS)" -o $(BUILD_DIR)/magic-box-mesh-linux-arm64 ./cmd/magic-box-mesh

build-all: build-linux-amd64 build-linux-arm64

test:
	CGO_ENABLED=1 go test -race -count=1 -v ./...

vet:
	go vet ./...

fmt:
	gofmt -w cmd internal tests

fmt-check:
	@unformatted=$$(gofmt -l cmd internal tests 2>/dev/null || true); \
	if [ -n "$$unformatted" ]; then \
		echo "Unformatted Go files:"; \
		echo "$$unformatted"; \
		exit 1; \
	fi

lint:
	golangci-lint run ./...

gate1:
	bash ./scripts/run_gate1.sh

clean:
	rm -rf $(BUILD_DIR) reports scripts/__pycache__
