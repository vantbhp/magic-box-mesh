// SPDX-License-Identifier: Apache-2.0

// Package version holds build-time release metadata injected via -ldflags.
package version

import "fmt"

// Injected at build time via -ldflags="-X ...".
var (
	Version   = "v0.1.2-gate2"
	Commit    = "dev"
	BuildDate = "unknown"
)

// String returns a single-line human-readable version identifier.
func String() string {
	return fmt.Sprintf("magic-box-mesh %s (commit=%s built=%s)", Version, Commit, BuildDate)
}
