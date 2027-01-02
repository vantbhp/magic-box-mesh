// SPDX-License-Identifier: Apache-2.0

//go:build !linux && !darwin

package main

func enableRawMode(_ uintptr) (func(), bool) {
	return func() {}, false
}
