// SPDX-License-Identifier: Apache-2.0

//go:build !windows

package doctor

import "syscall"

type noFileLimit struct {
	Supported bool
	Soft      uint64
	Hard      uint64
}

func getNoFileLimit() (noFileLimit, error) {
	var lim syscall.Rlimit
	if err := syscall.Getrlimit(syscall.RLIMIT_NOFILE, &lim); err != nil {
		return noFileLimit{Supported: true}, err
	}
	return noFileLimit{
		Supported: true,
		Soft:      lim.Cur,
		Hard:      lim.Max,
	}, nil
}
