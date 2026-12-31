// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"

	"github.com/vantbhp/magic-box-mesh/internal/breaker"
)

const sseRetainCapLimit = 64 * 1024

var (
	lfBytes          = []byte{'\n'}
	crBytes          = []byte{'\r'}
	crlfBytes        = []byte{'\r', '\n'}
	sseDataFieldPref = []byte("data:")
)

// SSEParser is a zero-regex, non-bufio.Scanner incremental SSE line parser.
// It copies incomplete segments into an owned buffer (never aliasing caller slices),
// supports LF, CRLF, bare CR, cross-chunk CR|LF splits, and multi-byte UTF-8 splits,
// and enforces a strict per-line byte ceiling (TRAP-03).
type SSEParser struct {
	maxLineBytes int
	lineBuf      []byte
	pendingCR    bool
}

// NewSSEParser constructs an incremental SSEParser capped at maxLineBytes.
// When maxLineBytes <= 0, MaxSSELineBytes (2 MiB) is used.
func NewSSEParser(maxLineBytes int) *SSEParser {
	if maxLineBytes <= 0 {
		maxLineBytes = MaxSSELineBytes
	}
	return &SSEParser{
		maxLineBytes: maxLineBytes,
	}
}

// Feed consumes one raw byte chunk and invokes onLine for every complete line found.
// The line slice passed to onLine excludes its line terminator; rawEOL contains the
// exact bytes ("\n", "\r\n", or "\r") consumed from this chunk. When a "\r\n" pair
// splits across two chunks, onSplitLF (if non-nil) is invoked when the leading "\n"
// of the subsequent chunk is consumed.
func (p *SSEParser) Feed(
	chunk []byte,
	onLine func(line, rawEOL []byte) error,
	onSplitLF func() error,
) error {
	rest := chunk
	if p.pendingCR && len(rest) > 0 {
		p.pendingCR = false
		if rest[0] == '\n' {
			if onSplitLF != nil {
				if err := onSplitLF(); err != nil {
					return err
				}
			}
			rest = rest[1:]
		}
	}

	for len(rest) > 0 {
		idx := bytes.IndexAny(rest, "\r\n")
		if idx < 0 {
			if len(p.lineBuf)+len(rest) > p.maxLineBytes {
				return ErrSSELineTooLong
			}
			p.lineBuf = append(p.lineBuf, rest...)
			return nil
		}

		if len(p.lineBuf)+idx > p.maxLineBytes {
			return ErrSSELineTooLong
		}
		if idx > 0 {
			p.lineBuf = append(p.lineBuf, rest[:idx]...)
		}

		var rawEOL []byte
		var advance int
		if rest[idx] == '\n' {
			rawEOL = lfBytes
			advance = idx + 1
		} else {
			// rest[idx] == '\r'
			if idx+1 < len(rest) {
				if rest[idx+1] == '\n' {
					rawEOL = crlfBytes
					advance = idx + 2
				} else {
					rawEOL = crBytes
					advance = idx + 1
				}
			} else {
				rawEOL = crBytes
				advance = idx + 1
				p.pendingCR = true
			}
		}

		if onLine != nil {
			if err := onLine(p.lineBuf, rawEOL); err != nil {
				p.resetLineBuf()
				return err
			}
		}
		p.resetLineBuf()
		rest = rest[advance:]
	}

	return nil
}

// FlushEOF emits any remaining buffered bytes at stream EOF when the upstream
// closed without a trailing newline.
func (p *SSEParser) FlushEOF(onLine func(line, rawEOL []byte) error) error {
	p.pendingCR = false
	if len(p.lineBuf) == 0 {
		return nil
	}
	if onLine != nil {
		if err := onLine(p.lineBuf, nil); err != nil {
			p.resetLineBuf()
			return err
		}
	}
	p.resetLineBuf()
	return nil
}

// PendingBytes returns an immutable copy of any currently buffered partial line bytes.
func (p *SSEParser) PendingBytes() []byte {
	if len(p.lineBuf) == 0 {
		return nil
	}
	return bytes.Clone(p.lineBuf)
}

// Reset clears internal parser state.
func (p *SSEParser) Reset() {
	p.pendingCR = false
	p.lineBuf = nil
}

func (p *SSEParser) resetLineBuf() {
	if cap(p.lineBuf) > sseRetainCapLimit {
		p.lineBuf = nil
		return
	}
	p.lineBuf = p.lineBuf[:0]
}

// ParseSSEDataField parses a WHATWG EventSource "data:" field, stripping at most
// one optional leading U+0020 space after the colon.
func ParseSSEDataField(line []byte) ([]byte, bool) {
	if !bytes.HasPrefix(line, sseDataFieldPref) {
		return nil, false
	}
	payload := line[len(sseDataFieldPref):]
	if len(payload) > 0 && payload[0] == ' ' {
		payload = payload[1:]
	}
	return payload, true
}

// isSSECommentLine reports whether an SSE line is a comment line (starts with ':').
func isSSECommentLine(line []byte) bool {
	return len(line) > 0 && line[0] == ':'
}

// SSEEventClassifier wraps breaker.ClassifySSELine and adds bounded multi-line
// WHATWG SSE "data:" event assembly so split multi-line JSON events classify cleanly
// while single-line OpenAI/Anthropic events classify with zero extra delay.
type SSEEventClassifier struct {
	maxEventBytes int
	dataBuf       []byte
	dataLines     int
	eventDecided  bool
	multiChoice   bool
}

// NewSSEEventClassifier constructs an SSEEventClassifier bounded at maxEventBytes.
func NewSSEEventClassifier(maxEventBytes int) *SSEEventClassifier {
	if maxEventBytes <= 0 {
		maxEventBytes = MaxSSELineBytes
	}
	return &SSEEventClassifier{
		maxEventBytes: maxEventBytes,
	}
}

// ClassifyLine classifies one complete SSE line (without trailing \r or \n) via
// breaker.ClassifySSELine and tracks multi-line data: blocks until the blank event separator.
func (c *SSEEventClassifier) ClassifyLine(line []byte) breaker.SSEFrameKind {
	if len(line) == 0 {
		var assembledKind breaker.SSEFrameKind
		if !c.eventDecided && c.dataLines >= 2 && len(c.dataBuf) > 0 {
			assembledKind = breaker.ClassifySSELineForStream(c.dataBuf, &c.multiChoice)
		}
		c.resetEvent()
		return assembledKind
	}

	kind := breaker.ClassifySSELineForStream(line, &c.multiChoice)
	if kind != breaker.SSEFrameIgnore {
		c.eventDecided = true
		c.clearDataBuf()
		return kind
	}

	if !c.eventDecided {
		if payload, ok := ParseSSEDataField(line); ok {
			if c.dataLines == 0 {
				if len(sseDataFieldPref)+1+len(payload) <= c.maxEventBytes {
					c.dataBuf = append(c.dataBuf[:0], "data: "...)
					c.dataBuf = append(c.dataBuf, payload...)
					c.dataLines = 1
				}
			} else if len(c.dataBuf)+1+len(payload) <= c.maxEventBytes {
				c.dataBuf = append(c.dataBuf, '\n')
				c.dataBuf = append(c.dataBuf, payload...)
				c.dataLines++
			}
		}
	}

	return breaker.SSEFrameIgnore
}

// FlushEvent evaluates any pending multi-line data event on EOF.
func (c *SSEEventClassifier) FlushEvent() breaker.SSEFrameKind {
	return c.ClassifyLine(nil)
}

func (c *SSEEventClassifier) resetEvent() {
	c.eventDecided = false
	c.dataLines = 0
	c.clearDataBuf()
}

func (c *SSEEventClassifier) clearDataBuf() {
	if cap(c.dataBuf) > sseRetainCapLimit {
		c.dataBuf = nil
		return
	}
	c.dataBuf = c.dataBuf[:0]
}
