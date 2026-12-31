// SPDX-License-Identifier: Apache-2.0

package breaker

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{now: start}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
	return c.now
}

func TestClassifySSELine_KeepaliveReasoningToolCallsAndAnthropic(t *testing.T) {
	tests := []struct {
		name string
		line string
		want SSEFrameKind
	}{
		// Blank, comments, non-data metadata -> Ignore
		{name: "empty line", line: "", want: SSEFrameIgnore},
		{name: "crlf blank line", line: "\r\n", want: SSEFrameIgnore},
		{name: "whitespace blank line", line: "   \t\r\n", want: SSEFrameIgnore},
		{name: "keepalive comment", line: ": keep-alive\n", want: SSEFrameIgnore},
		{name: "ping comment crlf", line: ": ping\r\n", want: SSEFrameIgnore},
		{name: "bare colon comment", line: ":", want: SSEFrameIgnore},
		{name: "id field", line: "id: 12345\n", want: SSEFrameIgnore},
		{name: "retry field", line: "retry: 3000\n", want: SSEFrameIgnore},
		{name: "non-terminal event field", line: "event: content_block_delta\n", want: SSEFrameIgnore},
		{name: "empty data field", line: "data:\n", want: SSEFrameIgnore},
		{name: "malformed json data", line: "data: {not-valid-json\n", want: SSEFrameIgnore},
		{name: "plain text non-json data", line: "data: keepalive\n", want: SSEFrameIgnore},

		// OpenAI empty/role-only/usage frames -> Ignore
		{
			name: "openai empty delta object",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":null}]}` + "\n",
			want: SSEFrameIgnore,
		},
		{
			name: "openai role-only delta",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}` + "\r\n",
			want: SSEFrameIgnore,
		},
		{
			name: "openai role with empty content",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
			want: SSEFrameIgnore,
		},
		{
			name: "openai empty choices usage frame",
			line: `data: {"id":"1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}`,
			want: SSEFrameIgnore,
		},
		{
			name: "openai empty tool_calls array",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[]},"finish_reason":null}]}`,
			want: SSEFrameIgnore,
		},

		// OpenAI semantic tokens -> SemanticToken
		{
			name: "openai delta content with space after data colon",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}` + "\r\n",
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai delta content without space after data colon",
			line: `data:{"id":"1","choices":[{"index":0,"delta":{"content":"world"},"finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai single whitespace token is semantic",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"content":" "},"finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai reasoning_content token",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"reasoning_content":"step 1"},"finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai reasoning token",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"reasoning":"analyzing"},"finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai thinking token",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"thinking":"hmm"},"finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai tool_calls delta",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":""}}]},"finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "openai legacy completions text token",
			line: `data: {"id":"cmpl-1","choices":[{"index":0,"text":"token","finish_reason":null}]}`,
			want: SSEFrameSemanticToken,
		},

		// OpenAI terminal frames -> Terminal
		{
			name: "openai DONE with space",
			line: "data: [DONE]\n",
			want: SSEFrameTerminal,
		},
		{
			name: "openai DONE without space",
			line: "data:[DONE]\r\n",
			want: SSEFrameTerminal,
		},
		{
			name: "openai finish_reason stop",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			want: SSEFrameTerminal,
		},
		{
			name: "openai single-token immediate finish_reason length",
			line: `data: {"id":"1","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"length"}]}`,
			want: SSEFrameTerminal,
		},

		// Anthropic /v1/messages SSE -> Ignore / SemanticToken / Terminal
		{
			name: "anthropic event message_stop",
			line: "event: message_stop\r\n",
			want: SSEFrameTerminal,
		},
		{
			name: "anthropic data message_stop",
			line: `data: {"type":"message_stop"}`,
			want: SSEFrameTerminal,
		},
		{
			name: "anthropic ping ignored",
			line: `data: {"type":"ping"}`,
			want: SSEFrameIgnore,
		},
		{
			name: "anthropic message_start ignored",
			line: `data: {"type":"message_start","message":{"id":"msg_1"}}`,
			want: SSEFrameIgnore,
		},
		{
			name: "anthropic content_block_delta text",
			line: `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "anthropic content_block_delta thinking",
			line: `data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"reasoning..."}}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "anthropic content_block_delta partial_json",
			line: `data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`,
			want: SSEFrameSemanticToken,
		},
		{
			name: "anthropic content_block_delta empty text ignored",
			line: `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":""}}`,
			want: SSEFrameIgnore,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ClassifySSELine([]byte(tc.line))
			if got != tc.want {
				t.Fatalf("ClassifySSELine(%q) = %s, want %s", tc.line, got, tc.want)
			}
		})
	}
}

func TestStreamBudgetWatchdog_KeepaliveSpoofAndSlowClientImmunity(t *testing.T) {
	t.Run("keepalive comments exhaust TTFT budget", func(t *testing.T) {
		wd := NewStreamBudgetWatchdog(500*time.Millisecond, 200*time.Millisecond)
		if wd.Phase() != PhaseTTFT {
			t.Fatalf("initial phase = %s, want ttft", wd.Phase())
		}

		for i := 0; i < 50; i++ {
			if rem := wd.BeforeRead(); rem <= 0 {
				t.Fatalf("timed out too early at iteration %d: rem=%v", i, rem)
			}
			wd.AfterRead(10 * time.Millisecond)
			kind := wd.OnLine([]byte(": ping\n"))
			if kind != SSEFrameIgnore {
				t.Fatalf("expected ignore for ping, got %s", kind)
			}
		}

		if rem := wd.BeforeRead(); rem > 0 {
			t.Fatalf("expected remaining budget <= 0 after 50x10ms pings, got %v", rem)
		}
		if !wd.TimedOut() {
			t.Fatalf("expected TimedOut() == true after 50 pings")
		}
		if wd.TimeoutOutcome() != OutcomeTTFTZombie {
			t.Fatalf("TimeoutOutcome() = %s, want %s", wd.TimeoutOutcome(), OutcomeTTFTZombie)
		}
		if !errors.Is(wd.TimeoutErr(), ErrTTFTTimeout) {
			t.Fatalf("TimeoutErr() = %v, want %v", wd.TimeoutErr(), ErrTTFTTimeout)
		}
	})

	t.Run("keepalive comments exhaust TBT budget after token 1", func(t *testing.T) {
		wd := NewStreamBudgetWatchdog(2*time.Second, 500*time.Millisecond)

		// Long prefill (1.2s > TBT 500ms, < TTFT 2s) followed by semantic token 1.
		wd.AfterRead(1200 * time.Millisecond)
		if wd.TimedOut() {
			t.Fatalf("long prefill under TTFT must not time out")
		}
		wd.OnLine([]byte(`data: {"choices":[{"delta":{"reasoning_content":"think"}}]}` + "\n"))

		if wd.Phase() != PhaseTBT {
			t.Fatalf("phase after token 1 = %s, want tbt", wd.Phase())
		}
		if !wd.SeenSemanticToken() {
			t.Fatalf("expected SeenSemanticToken() == true")
		}
		if rem := wd.BeforeRead(); rem != 500*time.Millisecond {
			t.Fatalf("remaining after token 1 = %v, want 500ms", rem)
		}

		// 50 keep-alive pings of 10ms each must exhaust the 500ms TBT budget.
		for i := 0; i < 50; i++ {
			wd.AfterRead(10 * time.Millisecond)
			wd.OnLine([]byte(": keep-alive\r\n"))
		}

		if rem := wd.BeforeRead(); rem > 0 {
			t.Fatalf("expected TBT remaining <= 0 after 50x10ms keepalives, got %v", rem)
		}
		if !wd.TimedOut() {
			t.Fatalf("expected TBT TimedOut() == true")
		}
		if wd.TimeoutOutcome() != OutcomeTBTZombie {
			t.Fatalf("TimeoutOutcome() = %s, want %s", wd.TimeoutOutcome(), OutcomeTBTZombie)
		}
		if !errors.Is(wd.TimeoutErr(), ErrTBTStall) {
			t.Fatalf("TimeoutErr() = %v, want %v", wd.TimeoutErr(), ErrTBTStall)
		}
	})

	t.Run("slow downstream client write never consumes upstream budget", func(t *testing.T) {
		clock := newFakeClock(time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC))
		wd := NewStreamBudgetWatchdog(2*time.Second, 500*time.Millisecond)

		// Receive token 1 after 20ms upstream read.
		wd.AfterRead(20 * time.Millisecond)
		wd.OnLine([]byte(`data: {"choices":[{"delta":{"content":"tok-1"}}]}` + "\n"))
		if wd.BeforeRead() != 500*time.Millisecond {
			t.Fatalf("remaining = %v, want 500ms", wd.BeforeRead())
		}

		// Simulate 10 seconds of downstream slow-client w.Write + Flush blocking outside AfterRead.
		clock.Advance(10 * time.Second)

		// Next upstream Read() returns quickly (5ms) with token 2.
		if rem := wd.BeforeRead(); rem != 500*time.Millisecond {
			t.Fatalf("slow client stall mutated upstream budget: got %v, want 500ms", rem)
		}
		wd.AfterRead(5 * time.Millisecond)
		if wd.TimedOut() {
			t.Fatalf("healthy upstream read after slow downstream write must not time out")
		}
		if rem := wd.BeforeRead(); rem != 495*time.Millisecond {
			t.Fatalf("remaining after 5ms upstream read = %v, want 495ms", rem)
		}

		// Token 2 resets remaining back to full 500ms TBT budget.
		wd.OnLine([]byte(`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"tok-2"}}` + "\n"))
		if rem := wd.BeforeRead(); rem != 500*time.Millisecond {
			t.Fatalf("remaining after token 2 = %v, want 500ms", rem)
		}

		// Terminal frame disarms watchdog permanently.
		wd.OnLine([]byte(`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}` + "\n"))
		if !wd.Disarmed() || wd.Phase() != PhaseTerminal {
			t.Fatalf("expected disarmed terminal phase, got disarmed=%v phase=%s", wd.Disarmed(), wd.Phase())
		}
		wd.AfterRead(10 * time.Second)
		if wd.TimedOut() {
			t.Fatalf("disarmed watchdog must never time out during trailing drain")
		}
		if wd.BeforeRead() <= 0 {
			t.Fatalf("disarmed BeforeRead() should return positive drain window, got %v", wd.BeforeRead())
		}
	})

	t.Run("single token with immediate finish_reason disarms from TTFT", func(t *testing.T) {
		wd := NewStreamBudgetWatchdog(1*time.Second, 200*time.Millisecond)
		wd.AfterRead(300 * time.Millisecond)
		kind := wd.OnLine([]byte(`data: {"choices":[{"delta":{"content":"yes"},"finish_reason":"length"}]}` + "\n"))
		if kind != SSEFrameTerminal {
			t.Fatalf("kind = %s, want terminal", kind)
		}
		if !wd.Disarmed() || wd.TimedOut() {
			t.Fatalf("expected disarmed and not timed out")
		}
	})
}

func TestBreaker_HalfOpenSingleFlightAndIdempotentRelease(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC))
	cfg := planner.CircuitBreakerConfig{
		Enabled:                 planner.BoolPtr(true),
		TTFTTimeoutMs:           1000,
		MaxTBTStallMs:           500,
		ConsecutiveStallsToTrip: 3,
		Consecutive5xxToTrip:    3,
		WindowSec:               30,
		MinWindowSamples:        5,
		ZombieRateThreshold:     0.50,
		OpenCooldownMs:          15000,
		MaxCooldownMs:           120000,
		HalfOpenMaxProbes:       1,
		HalfOpenProbe: planner.HalfOpenProbeConfig{
			Enabled:          planner.BoolPtr(false),
			SuccessThreshold: 2,
		},
	}

	mgr := NewManager(cfg, []string{"slice-a", "slice-b"},
		WithClock(clock.Now),
		WithProbeLeaseTTL(5*time.Second),
	)
	defer func() {
		if err := mgr.Close(); err != nil {
			t.Fatalf("Close() failed: %v", err)
		}
	}()

	// Verify SetOnTrip runs OUTSIDE mutex by querying Status & SnapshotAll inside callback.
	var tripCalls atomic.Int32
	mgr.SetOnTrip(func(sliceID, reason string) {
		tripCalls.Add(1)
		st, ok := mgr.Status(sliceID)
		if !ok || st.State != StateOpen {
			t.Errorf("onTrip expected OPEN status for %s, got ok=%v state=%s", sliceID, ok, st.State)
		}
		_ = mgr.SnapshotAll()
	})

	// 1. OutcomeClientCanceled incurs ZERO penalty.
	for i := 0; i < 10; i++ {
		mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeClientCanceled, ObservedAt: clock.Now()})
	}
	st, ok := mgr.Status("slice-a")
	if !ok || st.State != StateClosed || st.ConsecutiveZombies != 0 || st.Consecutive5xx != 0 || st.WindowOutcomes != 0 {
		t.Fatalf("client cancel must incur zero penalty, got %+v", st)
	}

	// 2. Trip slice-a via consecutive zombie stalls (3 stalls).
	for i := 0; i < 3; i++ {
		mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	}
	st, _ = mgr.Status("slice-a")
	if st.State != StateOpen || st.TripCount != 1 {
		t.Fatalf("expected OPEN with TripCount=1, got %+v", st)
	}
	if tripCalls.Load() != 1 {
		t.Fatalf("expected 1 onTrip callback, got %d", tripCalls.Load())
	}
	if allowed, _ := mgr.Allow("slice-a"); allowed {
		t.Fatalf("expected Allow == false while OPEN before OpenUntil")
	}

	// 3. Advance clock past first cooldown (15s) and fire 20 concurrent Allow() calls.
	clock.Advance(15 * time.Second)

	const concurrency = 20
	startCh := make(chan struct{})
	var (
		wg          sync.WaitGroup
		admitted    atomic.Int32
		releaseMu   sync.Mutex
		winnerRelFn func()
	)
	wg.Add(concurrency)
	for i := 0; i < concurrency; i++ {
		go func() {
			defer wg.Done()
			<-startCh
			allowed, rel := mgr.Allow("slice-a")
			if allowed {
				admitted.Add(1)
				releaseMu.Lock()
				winnerRelFn = rel
				releaseMu.Unlock()
			}
		}()
	}
	close(startCh)
	wg.Wait()

	if admitted.Load() != 1 {
		t.Fatalf("expected exactly 1 HALF_OPEN single-flight admission out of %d, got %d", concurrency, admitted.Load())
	}
	st, _ = mgr.Status("slice-a")
	if st.State != StateHalfOpen || st.HalfOpenInFlight != 1 {
		t.Fatalf("expected HALF_OPEN with HalfOpenInFlight=1, got %+v", st)
	}

	// 4. Double release() must be idempotent and NEVER underflow HalfOpenInFlight.
	winnerRelFn()
	winnerRelFn()
	st, _ = mgr.Status("slice-a")
	if st.HalfOpenInFlight != 0 {
		t.Fatalf("expected HalfOpenInFlight == 0 after double release, got %d", st.HalfOpenInFlight)
	}

	// 5. Verify forgotten release() auto-expires via monotonic probeLeaseTTL.
	allowed, _ := mgr.Allow("slice-a")
	if !allowed {
		t.Fatalf("expected Allow == true in HALF_OPEN after release")
	}
	if again, _ := mgr.Allow("slice-a"); again {
		t.Fatalf("expected second concurrent HALF_OPEN Allow == false while lease active")
	}
	clock.Advance(5 * time.Second)
	allowed, rel2 := mgr.Allow("slice-a")
	if !allowed {
		t.Fatalf("expected stale HALF_OPEN lease to auto-expire after probeLeaseTTL")
	}

	// Client cancel during HALF_OPEN must NOT re-open the slice.
	mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeClientCanceled, ObservedAt: clock.Now()})
	st, _ = mgr.Status("slice-a")
	if st.State != StateHalfOpen {
		t.Fatalf("client cancel during HALF_OPEN must not re-open, got %s", st.State)
	}

	// 6. Failed HALF_OPEN probe doubles exponential backoff: 15s -> 30s -> 60s -> 120s (capped).
	mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeTTFTZombie, ObservedAt: clock.Now()})
	rel2() // Release after trip must not underflow.

	expectedBackoffs := []time.Duration{
		30 * time.Second,  // TripCount=2 (just tripped)
		60 * time.Second,  // TripCount=3
		120 * time.Second, // TripCount=4
		120 * time.Second, // TripCount=5 (capped at MaxCooldownMs)
	}
	for idx, wantCooldown := range expectedBackoffs {
		st, _ = mgr.Status("slice-a")
		if st.State != StateOpen {
			t.Fatalf("backoff step %d: expected OPEN, got %s", idx, st.State)
		}
		gotCooldown := st.OpenUntil.Sub(clock.Now())
		if gotCooldown != wantCooldown {
			t.Fatalf("backoff step %d (TripCount=%d): cooldown = %v, want %v", idx, st.TripCount, gotCooldown, wantCooldown)
		}
		// One millisecond before expiry must stay rejected.
		clock.Advance(wantCooldown - time.Millisecond)
		if okAllow, _ := mgr.Allow("slice-a"); okAllow {
			t.Fatalf("backoff step %d: admitted before cooldown elapsed", idx)
		}
		clock.Advance(time.Millisecond)
		if idx < len(expectedBackoffs)-1 {
			okAllow, rel := mgr.Allow("slice-a")
			if !okAllow {
				t.Fatalf("backoff step %d: expected HALF_OPEN admission at cooldown expiry", idx)
			}
			mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeHTTP5xx, StatusCode: 503, ObservedAt: clock.Now()})
			rel()
		}
	}

	// 7. Full recovery requires SuccessThreshold (2) successes and resets backoff back to base 15s.
	for i := 0; i < 2; i++ {
		okAllow, rel := mgr.Allow("slice-a")
		if !okAllow {
			t.Fatalf("recovery probe %d: expected admission", i+1)
		}
		mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeSuccess, StatusCode: 200, ObservedAt: clock.Now()})
		rel()
	}
	st, _ = mgr.Status("slice-a")
	if st.State != StateClosed || st.ConsecutiveTrips != 0 || st.TripCount != 5 || st.ConsecutiveZombies != 0 {
		t.Fatalf("expected full CLOSED recovery with reset ConsecutiveTrips=0 and monotonic TripCount=5, got %+v", st)
	}

	// Trip again to prove backoff reset back to base 15s.
	for i := 0; i < 3; i++ {
		mgr.RecordOutcome("slice-a", RequestOutcome{Kind: OutcomeHTTP5xx, StatusCode: 502, ObservedAt: clock.Now()})
	}
	st, _ = mgr.Status("slice-a")
	if st.State != StateOpen || st.OpenUntil.Sub(clock.Now()) != 15*time.Second {
		t.Fatalf("expected reset base cooldown 15s after recovery, got state=%s cooldown=%v", st.State, st.OpenUntil.Sub(clock.Now()))
	}

	// 8. Dual sliding-window trip on slice-b (interleaved so ConsecutiveZombies never reaches 3).
	// Pattern: Z, S, Z, S, Z -> 3 zombies / 5 outcomes = 0.60 >= 0.50 with MinWindowSamples=5!
	pattern := []OutcomeKind{
		OutcomeTBTZombie,
		OutcomeSuccess,
		OutcomeTBTZombie,
		OutcomeSuccess,
		OutcomeTTFTZombie,
	}
	for i, kind := range pattern {
		clock.Advance(1 * time.Second)
		mgr.RecordOutcome("slice-b", RequestOutcome{Kind: kind, ObservedAt: clock.Now()})
		cur, _ := mgr.Status("slice-b")
		if i < len(pattern)-1 && cur.State != StateClosed {
			t.Fatalf("step %d: expected CLOSED before MinWindowSamples, got %+v", i, cur)
		}
	}
	stB, _ := mgr.Status("slice-b")
	if stB.State != StateOpen || stB.WindowZombies != 3 || stB.WindowOutcomes != 5 {
		t.Fatalf("expected sliding-window OPEN trip (3/5), got %+v", stB)
	}

	// 9. Verify SnapshotAll returns a freshly allocated copy map.
	snap := mgr.SnapshotAll()
	snap["slice-b"] = SliceBreakerStatus{SliceID: "slice-b", State: StateClosed}
	delete(snap, "slice-a")
	snap2 := mgr.SnapshotAll()
	if len(snap2) != 2 || snap2["slice-b"].State != StateOpen {
		t.Fatalf("mutating SnapshotAll output corrupted internal manager state: %+v", snap2)
	}

	// 10. Admin controls & unknown slice handling.
	if err := mgr.ForceDrain("slice-b", "maintenance"); err != nil {
		t.Fatalf("ForceDrain failed: %v", err)
	}
	if okAllow, _ := mgr.Allow("slice-b"); okAllow {
		t.Fatalf("expected DRAINING slice to deny admission")
	}
	if err := mgr.Reset("slice-b"); err != nil {
		t.Fatalf("Reset failed: %v", err)
	}
	if okAllow, _ := mgr.Allow("slice-b"); !okAllow {
		t.Fatalf("expected Reset slice to allow admission")
	}
	if !errors.Is(mgr.ForceOpen("missing-slice", "test"), ErrUnknownSlice) {
		t.Fatalf("expected ErrUnknownSlice for missing slice")
	}
	if !errors.Is(mgr.ForceDrain("missing-slice", "test"), ErrUnknownSlice) {
		t.Fatalf("expected ErrUnknownSlice for missing slice")
	}
	if !errors.Is(mgr.Reset("missing-slice"), ErrUnknownSlice) {
		t.Fatalf("expected ErrUnknownSlice for missing slice")
	}

	// Telemetry observation must be recorded without spuriously tripping a healthy slice.
	mgr.ObserveTelemetry("slice-b", TelemetrySample{ScrapeOK: false, KVUsage: -1, ObservedAt: clock.Now()})
	if stAfterTel, _ := mgr.Status("slice-b"); stAfterTel.State != StateClosed {
		t.Fatalf("failed telemetry scrape must not trip breaker, got %+v", stAfterTel)
	}
	if telSample, hasTel := mgr.LastTelemetry("slice-b"); !hasTel || telSample.ScrapeOK {
		t.Fatalf("expected recorded telemetry sample, got hasTel=%v sample=%+v", hasTel, telSample)
	}

	// Sliding window expiration: record 2 zombies + 2 successes, advance past WindowSec (30s),
	// then record 1 zombie -> expired buckets must not cause a spurious window trip.
	mgr.RecordOutcome("slice-b", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	mgr.RecordOutcome("slice-b", RequestOutcome{Kind: OutcomeSuccess, ObservedAt: clock.Now()})
	mgr.RecordOutcome("slice-b", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	mgr.RecordOutcome("slice-b", RequestOutcome{Kind: OutcomeSuccess, ObservedAt: clock.Now()})
	clock.Advance(31 * time.Second)
	mgr.RecordOutcome("slice-b", RequestOutcome{Kind: OutcomeTBTZombie, ObservedAt: clock.Now()})
	stExp, _ := mgr.Status("slice-b")
	if stExp.State != StateClosed || stExp.WindowZombies != 1 || stExp.WindowOutcomes != 1 {
		t.Fatalf("expired sliding window buckets leaked into counts: %+v", stExp)
	}
}

func TestBreaker_ActiveHalfOpenProbeAndRedirectSSRFBlock(t *testing.T) {
	const testKeyEnv = "MAGIC_BOX_TEST_BREAKER_PROBE_KEY"
	t.Setenv(testKeyEnv, "ephemeral-probe-token-value")

	var (
		probeHits    atomic.Int32
		trapHits     atomic.Int32
		redirectMode atomic.Bool
		lastAuth     atomic.Value
		lastMaxTok   atomic.Int64
	)

	trapSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		trapHits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer trapSrv.Close()

	backendSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if redirectMode.Load() {
			http.Redirect(w, r, trapSrv.URL+"/imds", http.StatusFound)
			return
		}
		probeHits.Add(1)
		lastAuth.Store(r.Header.Get("Authorization"))

		raw, _ := io.ReadAll(r.Body)
		var reqBody struct {
			Model     string `json:"model"`
			MaxTokens int    `json:"max_tokens"`
		}
		_ = json.Unmarshal(raw, &reqBody)
		lastMaxTok.Store(int64(reqBody.MaxTokens))

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"probe-1","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`))
	}))
	defer backendSrv.Close()

	baseGoroutines := runtime.NumGoroutine()

	cfg := planner.CircuitBreakerConfig{
		Enabled:                 planner.BoolPtr(true),
		TTFTTimeoutMs:           1000,
		MaxTBTStallMs:           500,
		ConsecutiveStallsToTrip: 1,
		Consecutive5xxToTrip:    1,
		OpenCooldownMs:          40,
		MaxCooldownMs:           160,
		HalfOpenMaxProbes:       1,
		HalfOpenProbe: planner.HalfOpenProbeConfig{
			Enabled:          planner.BoolPtr(true),
			EndpointPath:     "/v1/chat/completions",
			Prompt:           "ping",
			MaxTokens:        4,
			ProbeTimeoutMs:   500,
			SuccessThreshold: 2,
		},
	}

	pools := []planner.PoolConfig{
		{
			PoolID:          "pool-active",
			ModelID:         "logical-model",
			UpstreamModelID: "test-model-v1",
			Slices: []planner.SliceConfig{
				{
					SliceID:   "slice-active",
					Endpoint:  backendSrv.URL,
					APIKeyEnv: testKeyEnv,
				},
			},
		},
	}

	mgr := NewManager(cfg, []string{"slice-active"},
		WithProbeTargets(ProbeTargetsFromPools(pools)),
		WithProbeInterval(15*time.Millisecond),
	)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mgr.Start(ctx)

	// Phase 1: Enable redirect trap and open breaker -> redirect MUST be blocked (TRAP-08).
	redirectMode.Store(true)
	if err := mgr.ForceOpen("slice-active", "injected_zombie"); err != nil {
		t.Fatalf("ForceOpen failed: %v", err)
	}

	// Wait briefly for at least one blocked redirect probe attempt.
	deadline := time.Now().Add(400 * time.Millisecond)
	for time.Now().Before(deadline) {
		st, _ := mgr.Status("slice-active")
		if st.TripCount >= 2 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if trapHits.Load() != 0 {
		t.Fatalf("SSRF redirect was followed: trapHits = %d, want 0", trapHits.Load())
	}

	// Phase 2: Disable redirect trap and reset cooldown via ForceOpen so active probe recovers cleanly.
	redirectMode.Store(false)
	if err := mgr.Reset("slice-active"); err != nil {
		t.Fatalf("Reset failed: %v", err)
	}
	if err := mgr.ForceOpen("slice-active", "test_recovery"); err != nil {
		t.Fatalf("ForceOpen failed: %v", err)
	}

	// While active probing is running on OPEN slice, live Allow() must stay closed.
	if allowed, _ := mgr.Allow("slice-active"); allowed {
		t.Fatalf("expected live Allow == false while active probe owns recovery")
	}

	// Wait for active prober to execute 2 successful max_tokens:4 probes and return slice to CLOSED.
	recovered := false
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		st, _ := mgr.Status("slice-active")
		if st.State == StateClosed {
			recovered = true
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if !recovered {
		st, _ := mgr.Status("slice-active")
		t.Fatalf("active half-open probe did not recover slice to CLOSED: %+v", st)
	}
	if probeHits.Load() < 2 {
		t.Fatalf("expected >= 2 active probe requests, got %d", probeHits.Load())
	}
	if lastMaxTok.Load() != 4 {
		t.Fatalf("active probe max_tokens = %d, want 4", lastMaxTok.Load())
	}
	if gotAuth, _ := lastAuth.Load().(string); gotAuth != "Bearer ephemeral-probe-token-value" {
		t.Fatalf("active probe Authorization header mismatch: got %q", gotAuth)
	}

	// Close must be idempotent and leak-free.
	if err := mgr.Close(); err != nil {
		t.Fatalf("first Close() failed: %v", err)
	}
	if err := mgr.Close(); err != nil {
		t.Fatalf("second Close() failed: %v", err)
	}
	// Calling Start after Close must be a safe no-op.
	mgr.Start(ctx)

	// Allow HTTP idle connection goroutines to wind down and verify no leak.
	deadline = time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if runtime.NumGoroutine() <= baseGoroutines+4 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > baseGoroutines+4 {
		t.Fatalf("possible goroutine leak after Close(): base=%d after=%d", baseGoroutines, after)
	}
}
