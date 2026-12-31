// SPDX-License-Identifier: Apache-2.0

package breaker

import (
	"bytes"
	"encoding/json"
	"time"
)

const (
	defaultWatchdogTTFT   = 30 * time.Second
	defaultWatchdogTBT    = 5 * time.Second
	maxGracefulDrainDelay = 2 * time.Second
)

var (
	sseEventPrefix        = []byte("event:")
	sseDataPrefix         = []byte("data:")
	sseDoneToken          = []byte("[DONE]")
	anthropicMessageStop  = []byte("message_stop")
	anthropicDeltaEvent   = "content_block_delta"
	anthropicStopEventStr = "message_stop"
)

type ssePayload struct {
	Type    string             `json:"type"`
	Delta   *sseAnthropicDelta `json:"delta"`
	Choices []sseChoice        `json:"choices"`
}

type sseAnthropicDelta struct {
	Type        string `json:"type"`
	Text        string `json:"text"`
	Thinking    string `json:"thinking"`
	PartialJSON string `json:"partial_json"`
}

type sseChoice struct {
	Index        int             `json:"index"`
	Text         string          `json:"text"`
	FinishReason *string         `json:"finish_reason"`
	Delta        *sseOpenAIDelta `json:"delta"`
}

type sseOpenAIDelta struct {
	Role             string            `json:"role"`
	Content          string            `json:"content"`
	ReasoningContent string            `json:"reasoning_content"`
	Reasoning        string            `json:"reasoning"`
	Thinking         string            `json:"thinking"`
	ToolCalls        []json.RawMessage `json:"tool_calls"`
}

// ClassifySSELine parses one SSE line without blocking, guaranteeing keepalive comments,
// blank lines, empty deltas, and role-only frames NEVER advance TTFT->TBT or reset the
// TBT stall timer. Supports both OpenAI chat/completions and Anthropic /v1/messages SSE.
// On multi-choice (n > 1) OpenAI streams, partial choice completion does NOT disarm early.
func ClassifySSELine(line []byte) SSEFrameKind {
	return ClassifySSELineForStream(line, nil)
}

// ClassifySSELineForStream classifies one SSE line while optionally tracking whether the
// current OpenAI stream is multi-choice (n > 1). Once multiChoice becomes true, individual
// choice finish_reason chunks never disarm early; only explicit [DONE] or message_stop does.
func ClassifySSELineForStream(line []byte, multiChoice *bool) SSEFrameKind {
	trimmed := bytes.TrimRight(line, "\r\n")
	if len(trimmed) == 0 {
		return SSEFrameIgnore
	}
	if len(bytes.TrimSpace(trimmed)) == 0 {
		return SSEFrameIgnore
	}
	if trimmed[0] == ':' {
		return SSEFrameIgnore
	}

	if bytes.HasPrefix(trimmed, sseEventPrefix) {
		ev := bytes.TrimSpace(trimmed[len(sseEventPrefix):])
		if bytes.Equal(ev, anthropicMessageStop) {
			return SSEFrameTerminal
		}
		return SSEFrameIgnore
	}

	if !bytes.HasPrefix(trimmed, sseDataPrefix) {
		return SSEFrameIgnore
	}

	// WHATWG SSE allows an optional single space after "data:"; trim surrounding
	// whitespace around the JSON payload or [DONE] sentinel.
	payloadBytes := bytes.TrimSpace(trimmed[len(sseDataPrefix):])
	if len(payloadBytes) == 0 {
		return SSEFrameIgnore
	}
	if bytes.Equal(payloadBytes, sseDoneToken) {
		return SSEFrameTerminal
	}
	if payloadBytes[0] != '{' {
		return SSEFrameIgnore
	}

	var payload ssePayload
	if err := json.Unmarshal(payloadBytes, &payload); err != nil {
		return SSEFrameIgnore
	}

	// Anthropic /v1/messages SSE classification.
	if payload.Type != "" {
		if payload.Type == anthropicStopEventStr {
			return SSEFrameTerminal
		}
		if payload.Type == anthropicDeltaEvent && payload.Delta != nil {
			if payload.Delta.Text != "" ||
				payload.Delta.Thinking != "" ||
				payload.Delta.PartialJSON != "" {
				return SSEFrameSemanticToken
			}
			return SSEFrameIgnore
		}
		// Non-token Anthropic events (ping, message_start, content_block_start, etc.)
		// fall through only if OpenAI choices are also present.
		if len(payload.Choices) == 0 {
			return SSEFrameIgnore
		}
	}

	// OpenAI chat/completions SSE classification.
	if len(payload.Choices) == 0 {
		return SSEFrameIgnore
	}

	hasSemantic := false
	allTerminal := true
	sawHigherIndex := false

	for i := range payload.Choices {
		ch := &payload.Choices[i]
		if ch.Index > 0 {
			sawHigherIndex = true
		}
		choiceTerminal := ch.FinishReason != nil && *ch.FinishReason != ""
		if !choiceTerminal {
			allTerminal = false
		}

		if ch.Text != "" {
			hasSemantic = true
		}
		if ch.Delta != nil {
			d := ch.Delta
			if d.Content != "" ||
				d.ReasoningContent != "" ||
				d.Reasoning != "" ||
				d.Thinking != "" ||
				len(d.ToolCalls) > 0 {
				hasSemantic = true
			}
		}
	}

	isMultiChoice := len(payload.Choices) > 1 || sawHigherIndex
	if multiChoice != nil {
		if isMultiChoice {
			*multiChoice = true
		}
		if *multiChoice {
			// In multi-choice streams (n > 1), individual choice finish_reason chunks
			// must NOT prematurely disarm the watchdog before explicit [DONE].
			if len(payload.Choices) > 1 && allTerminal {
				return SSEFrameTerminal
			}
			if hasSemantic {
				return SSEFrameSemanticToken
			}
			return SSEFrameIgnore
		}
	}

	// Stateless single-line multi-choice guard:
	// - Multiple choices in one chunk: terminal ONLY when ALL choices are terminal.
	// - Single choice with index > 0: indicates n > 1 stream; do NOT disarm before [DONE].
	if len(payload.Choices) > 1 {
		if allTerminal {
			return SSEFrameTerminal
		}
		if hasSemantic {
			return SSEFrameSemanticToken
		}
		return SSEFrameIgnore
	}
	if sawHigherIndex {
		if hasSemantic {
			return SSEFrameSemanticToken
		}
		return SSEFrameIgnore
	}

	if allTerminal {
		return SSEFrameTerminal
	}
	if hasSemantic {
		return SSEFrameSemanticToken
	}
	return SSEFrameIgnore
}

// StreamBudgetWatchdog enforces two-phase TTFT/TBT upstream read budgets using a
// remaining-budget accumulator. Only upstream Read() durations subtracted via AfterRead
// consume budget; downstream client writes never affect it, and only SSEFrameSemanticToken
// resets the TBT budget (making keepalive comments unable to mask a zombie GPU).
type StreamBudgetWatchdog struct {
	ttftBudget  time.Duration
	tbtBudget   time.Duration
	phase       StreamPhase
	remaining   time.Duration
	disarmed    bool
	seenToken   bool
	timedOut    bool
	multiChoice bool
}

// NewStreamBudgetWatchdog creates a watchdog starting in PhaseTTFT with the given budgets.
func NewStreamBudgetWatchdog(ttftTimeout, tbtTimeout time.Duration) *StreamBudgetWatchdog {
	if ttftTimeout <= 0 {
		ttftTimeout = defaultWatchdogTTFT
	}
	if tbtTimeout <= 0 {
		tbtTimeout = defaultWatchdogTBT
	}
	return &StreamBudgetWatchdog{
		ttftBudget: ttftTimeout,
		tbtBudget:  tbtTimeout,
		phase:      PhaseTTFT,
		remaining:  ttftTimeout,
	}
}

// BeforeRead returns the remaining upstream read budget for the current phase.
// When armed, a returned duration <= 0 indicates the current phase has timed out.
// When disarmed after a terminal frame, it returns a bounded positive graceful drain window.
func (w *StreamBudgetWatchdog) BeforeRead() time.Duration {
	if w.disarmed {
		return w.DrainTimeout()
	}
	return w.remaining
}

// AfterRead subtracts elapsed upstream Read() time from the remaining phase budget.
// Callers must pass ONLY the duration spent blocked in upstream resp.Body.Read so that
// slow downstream w.Write/Flush calls never consume upstream GPU watchdog budget.
func (w *StreamBudgetWatchdog) AfterRead(elapsed time.Duration) {
	if w.disarmed {
		return
	}
	if elapsed < 0 {
		elapsed = 0
	}
	w.remaining -= elapsed
	if w.remaining <= 0 {
		w.timedOut = true
	}
}

// OnFrame updates the watchdog state for one classified SSE frame:
//   - SSEFrameIgnore: leaves remaining budget untouched (keepalives cannot reset budget).
//   - SSEFrameSemanticToken: transitions PhaseTTFT->PhaseTBT and resets remaining = TBTTimeout.
//   - SSEFrameTerminal: disarms the watchdog completely (PhaseTerminal).
func (w *StreamBudgetWatchdog) OnFrame(kind SSEFrameKind) {
	if w.disarmed || w.timedOut {
		return
	}
	switch kind {
	case SSEFrameSemanticToken:
		w.phase = PhaseTBT
		w.seenToken = true
		w.remaining = w.tbtBudget
	case SSEFrameTerminal:
		w.phase = PhaseTerminal
		w.disarmed = true
	case SSEFrameIgnore:
		// Intentionally do not alter remaining budget or phase.
	}
}

// OnLine classifies one raw SSE line via ClassifySSELineForStream, feeds the result to OnFrame,
// and returns the classified SSEFrameKind.
func (w *StreamBudgetWatchdog) OnLine(line []byte) SSEFrameKind {
	kind := ClassifySSELineForStream(line, &w.multiChoice)
	w.OnFrame(kind)
	return kind
}

// Phase returns the current streaming phase (PhaseTTFT, PhaseTBT, or PhaseTerminal).
func (w *StreamBudgetWatchdog) Phase() StreamPhase {
	return w.phase
}

// Disarmed reports whether a terminal SSE frame has disarmed zombie stall detection.
func (w *StreamBudgetWatchdog) Disarmed() bool {
	return w.disarmed
}

// TimedOut reports whether the watchdog has exhausted its armed upstream read budget.
func (w *StreamBudgetWatchdog) TimedOut() bool {
	return !w.disarmed && (w.timedOut || w.remaining <= 0)
}

// SeenSemanticToken reports whether at least one semantic SSE token has been observed.
func (w *StreamBudgetWatchdog) SeenSemanticToken() bool {
	return w.seenToken
}

// DrainTimeout returns the bounded graceful drain window allowed after a terminal frame.
func (w *StreamBudgetWatchdog) DrainTimeout() time.Duration {
	if w.tbtBudget < maxGracefulDrainDelay {
		return w.tbtBudget
	}
	return maxGracefulDrainDelay
}

// TimeoutOutcome returns the OutcomeKind corresponding to the active watchdog phase.
func (w *StreamBudgetWatchdog) TimeoutOutcome() OutcomeKind {
	if w.disarmed {
		return OutcomeSuccess
	}
	if w.phase == PhaseTTFT {
		return OutcomeTTFTZombie
	}
	return OutcomeTBTZombie
}

// TimeoutErr returns the sentinel error for a timed-out watchdog, or nil if healthy/disarmed.
func (w *StreamBudgetWatchdog) TimeoutErr() error {
	if !w.TimedOut() {
		return nil
	}
	if w.phase == PhaseTTFT {
		return ErrTTFTTimeout
	}
	return ErrTBTStall
}
