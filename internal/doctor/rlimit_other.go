// SPDX-License-Identifier: Apache-2.0

//go:build windows

package doctor

type noFileLimit struct {
	Supported bool
	Soft      uint64
	Hard      uint64
}

func getNoFileLimit() (noFileLimit, error) {
	return noFileLimit{Supported: false}, nil
}
