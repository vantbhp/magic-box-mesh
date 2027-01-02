// SPDX-License-Identifier: Apache-2.0

//go:build darwin

package main

import (
	"syscall"
	"unsafe"
)

func enableRawMode(fd uintptr) (func(), bool) {
	var orig syscall.Termios
	// #nosec G103 -- standard POSIX ioctl TIOCGETA syscall to detect TTY and enable non-canonical input.
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, fd, uintptr(syscall.TIOCGETA), uintptr(unsafe.Pointer(&orig)))
	if errno != 0 {
		return func() {}, false
	}
	raw := orig
	raw.Lflag &^= syscall.ICANON | syscall.ECHO
	raw.Cc[syscall.VMIN] = 1
	raw.Cc[syscall.VTIME] = 0
	// #nosec G103 -- standard POSIX ioctl TIOCSETA syscall to apply non-canonical TTY input.
	_, _, errno = syscall.Syscall(syscall.SYS_IOCTL, fd, uintptr(syscall.TIOCSETA), uintptr(unsafe.Pointer(&raw)))
	if errno != 0 {
		return func() {}, false
	}
	return func() {
		// #nosec G103 -- restore original TTY termios settings on exit.
		_, _, _ = syscall.Syscall(syscall.SYS_IOCTL, fd, uintptr(syscall.TIOCSETA), uintptr(unsafe.Pointer(&orig)))
	}, true
}
