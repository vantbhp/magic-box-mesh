// SPDX-License-Identifier: Apache-2.0

package canary

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/textproto"
	"net/url"
	"os"
	"strings"
	"time"
)

// allowedShadowHeaders restricts forwarded shadow request headers to a strict
// non-sensitive, non-hop-by-hop allow-list (canonical MIME header keys).
var allowedShadowHeaders = map[string]bool{
	"Accept":                true,
	"Accept-Language":       true,
	"Anthropic-Beta":        true,
	"Anthropic-Version":     true,
	"Content-Type":          true,
	"Openai-Beta":           true,
	"Traceparent":           true,
	"Tracestate":            true,
	"User-Agent":            true,
	"X-Correlation-Id":      true,
	"X-Magicbox-Session-Id": true,
	"X-Magicbox-Sla":        true,
	"X-Magicbox-Vendor":     true,
	"X-Request-Id":          true,
}

func blockShadowRedirects(_ *http.Request, _ []*http.Request) error {
	return http.ErrUseLastResponse
}

// DispatchShadow asynchronously mirrors req to the canary slice under strict
// concurrency, body-size, loop-prevention, header-sanitization, and lifecycle bounds.
// It returns true if accepted for background dispatch, or false if dropped.
func (c *Controller) DispatchShadow(req ShadowRequest) bool {
	// Guard wg.Add(1) strictly under mu while verifying !c.closed (TRAP-10).
	c.mu.Lock()
	exp := c.byID[req.ExperimentID]
	if c.closed {
		c.mu.Unlock()
		if exp != nil {
			exp.shadowDropped.Add(1)
		}
		return false
	}
	if exp != nil && exp.state != StateActive &&
		!(exp.state == StateRolledBack && exp.rollbackAction == "set_split_zero_keep_shadow") {
		c.mu.Unlock()
		exp.shadowDropped.Add(1)
		return false
	}
	if len(req.Body) > c.maxShadowBodyBytes || hasShadowLoopHeader(req.Headers) {
		c.mu.Unlock()
		if exp != nil {
			exp.shadowDropped.Add(1)
		}
		return false
	}

	targetURL, urlErr := buildShadowURL(req.TargetSlice.Endpoint, req.Path, req.RawQuery)
	if urlErr != nil {
		c.mu.Unlock()
		if exp != nil {
			exp.shadowDropped.Add(1)
		}
		return false
	}

	select {
	case c.sem <- struct{}{}:
	default:
		c.mu.Unlock()
		if exp != nil {
			exp.shadowDropped.Add(1)
		}
		return false
	}

	timeout := defaultShadowTimeoutMs * time.Millisecond
	if exp != nil && exp.shadowTimeout > 0 {
		timeout = exp.shadowTimeout
	}

	c.wg.Add(1)
	if exp != nil {
		exp.shadowDispatched.Add(1)
	}
	c.mu.Unlock()

	// Synchronously clone immutable body and sanitized headers outside c.mu before
	// returning to the caller so neither can race with caller mutations.
	bodyClone := bytes.Clone(req.Body)
	headersClone := sanitizeShadowHeaders(req.Headers, req.TargetSlice.APIKeyEnv, req.CorrelationID, req.Path, len(bodyClone) > 0)
	upstreamModel := req.UpstreamModel

	method := strings.TrimSpace(req.Method)
	if method == "" {
		method = http.MethodPost
	}
	experimentID := req.ExperimentID

	go func() {
		defer func() {
			if rec := recover(); rec != nil {
				if exp != nil {
					exp.shadowPanics.Add(1)
				}
				slog.Error("canary shadow worker panicked",
					"experiment_id", experimentID,
					"target_url", targetURL,
					"panic", fmt.Sprint(rec),
				)
			}
			<-c.sem
			c.wg.Done()
		}()
		finalBody := rewriteShadowModel(bodyClone, upstreamModel)
		c.executeShadow(experimentID, method, targetURL, headersClone, finalBody, timeout)
	}()

	return true
}

func (c *Controller) executeShadow(
	experimentID string,
	method string,
	targetURL string,
	headers http.Header,
	body []byte,
	timeout time.Duration,
) {
	ctx, cancel := context.WithTimeout(c.baseCtx, timeout)
	defer cancel()

	var bodyReader io.Reader
	if len(body) > 0 {
		bodyReader = bytes.NewReader(body)
	}

	httpReq, err := http.NewRequestWithContext(ctx, method, targetURL, bodyReader)
	if err != nil {
		if experimentID != "" && c.baseCtx.Err() == nil {
			c.RecordOutcome(experimentID, OutcomeSample{
				Role:       RoleCanary,
				IsShadow:   true,
				IsError:    true,
				ObservedAt: c.now(),
			})
		}
		return
	}
	httpReq.Header = headers

	start := c.now()
	// #nosec G704 -- targetURL validated against http/https without userinfo and redirects are disabled
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		if experimentID != "" && c.baseCtx.Err() == nil {
			isZombie := errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded)
			c.RecordOutcome(experimentID, OutcomeSample{
				Role:         RoleCanary,
				IsShadow:     true,
				IsError:      true,
				IsZombieTrip: isZombie,
				ObservedAt:   c.now(),
			})
		}
		return
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	isSSE := strings.Contains(contentType, "text/event-stream")

	var (
		ttftMs       float64
		avgTBTMs     float64
		isError      bool
		isZombieTrip bool
	)

	if isSSE && resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		ttftMs, avgTBTMs, isError, isZombieTrip = c.consumeShadowSSE(ctx, resp.Body, start)
	} else {
		var firstChunk [4096]byte
		n, readErr := resp.Body.Read(firstChunk[:])
		ttftMs = float64(c.now().Sub(start).Microseconds()) / 1000.0
		if ttftMs < 0 {
			ttftMs = 0
		}

		// Drain up to 64 KiB total without logging response bodies.
		remaining := defaultShadowDrainBytes - int64(n)
		if remaining > 0 && readErr == nil {
			_, drainErr := io.Copy(io.Discard, io.LimitReader(resp.Body, remaining))
			if drainErr != nil && !errors.Is(drainErr, io.EOF) {
				readErr = drainErr
			}
		}

		isError = resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices
		if readErr != nil && !errors.Is(readErr, io.EOF) {
			isError = true
			if errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(readErr, context.DeadlineExceeded) {
				isZombieTrip = true
			}
		}
	}

	if c.baseCtx.Err() != nil {
		return
	}

	if experimentID != "" {
		sample := OutcomeSample{
			Role:         RoleCanary,
			IsShadow:     true,
			IsError:      isError,
			IsZombieTrip: isZombieTrip,
			ObservedAt:   c.now(),
		}
		if !isError {
			if ttftMs > 0 {
				sample.TTFTMs = ttftMs
			}
			if avgTBTMs > 0 {
				sample.TBTMs = avgTBTMs
			}
		}
		c.RecordOutcome(experimentID, sample)
	}
}

type shadowSSEKind uint8

const (
	shadowSSEIgnore shadowSSEKind = iota
	shadowSSESemantic
	shadowSSETerminal
)

type shadowSSEPayload struct {
	Type  string `json:"type"`
	Delta *struct {
		Text        string `json:"text"`
		Thinking    string `json:"thinking"`
		PartialJSON string `json:"partial_json"`
	} `json:"delta"`
	Choices []struct {
		Index        int     `json:"index"`
		Text         string  `json:"text"`
		FinishReason *string `json:"finish_reason"`
		Delta        *struct {
			Content          string            `json:"content"`
			ReasoningContent string            `json:"reasoning_content"`
			Reasoning        string            `json:"reasoning"`
			Thinking         string            `json:"thinking"`
			ToolCalls        []json.RawMessage `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
}

func classifyShadowSSELine(line []byte) shadowSSEKind {
	trimmed := bytes.TrimRight(line, "\r\n")
	if len(bytes.TrimSpace(trimmed)) == 0 || trimmed[0] == ':' {
		return shadowSSEIgnore
	}
	if bytes.HasPrefix(trimmed, []byte("event:")) {
		if bytes.Equal(bytes.TrimSpace(trimmed[len("event:"):]), []byte("message_stop")) {
			return shadowSSETerminal
		}
		return shadowSSEIgnore
	}
	if !bytes.HasPrefix(trimmed, []byte("data:")) {
		return shadowSSEIgnore
	}
	payload := bytes.TrimSpace(trimmed[len("data:"):])
	if len(payload) == 0 {
		return shadowSSEIgnore
	}
	if bytes.Equal(payload, []byte("[DONE]")) {
		return shadowSSETerminal
	}
	if payload[0] != '{' {
		return shadowSSEIgnore
	}
	var parsed shadowSSEPayload
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return shadowSSEIgnore
	}
	if parsed.Type != "" {
		if parsed.Type == "message_stop" {
			return shadowSSETerminal
		}
		if parsed.Type == "content_block_delta" && parsed.Delta != nil {
			if parsed.Delta.Text != "" || parsed.Delta.Thinking != "" || parsed.Delta.PartialJSON != "" {
				return shadowSSESemantic
			}
		}
		if len(parsed.Choices) == 0 {
			return shadowSSEIgnore
		}
	}
	if len(parsed.Choices) == 0 {
		return shadowSSEIgnore
	}
	hasSemantic := false
	allTerminal := true
	sawHigherIndex := false
	for i := range parsed.Choices {
		ch := &parsed.Choices[i]
		if ch.Index > 0 {
			sawHigherIndex = true
		}
		if ch.FinishReason == nil || *ch.FinishReason == "" {
			allTerminal = false
		}
		if ch.Text != "" {
			hasSemantic = true
		}
		if ch.Delta != nil {
			d := ch.Delta
			if d.Content != "" || d.ReasoningContent != "" || d.Reasoning != "" || d.Thinking != "" || len(d.ToolCalls) > 0 {
				hasSemantic = true
			}
		}
	}
	if allTerminal && (len(parsed.Choices) > 1 || !sawHigherIndex) {
		return shadowSSETerminal
	}
	if hasSemantic {
		return shadowSSESemantic
	}
	return shadowSSEIgnore
}

// consumeShadowSSE parses SSE frames without bufio.Scanner, measuring real semantic TTFT,
// average TBT, and detecting keepalive-only or mid-stream zombie timeouts.
func (c *Controller) consumeShadowSSE(ctx context.Context, body io.Reader, start time.Time) (ttftMs, avgTBTMs float64, isError, isZombie bool) {
	lr := io.LimitReader(body, defaultShadowDrainBytes)
	br := bufio.NewReaderSize(lr, 8192)

	var (
		seenToken   bool
		seenDone    bool
		lastTokenAt time.Time
		tbtSumMs    float64
		tbtCount    int
	)

	handleLine := func(line []byte) {
		kind := classifyShadowSSELine(line)
		switch kind {
		case shadowSSESemantic:
			now := c.now()
			if !seenToken {
				seenToken = true
				ttftMs = float64(now.Sub(start).Microseconds()) / 1000.0
				if ttftMs < 0 {
					ttftMs = 0
				}
			} else if !lastTokenAt.IsZero() {
				delta := float64(now.Sub(lastTokenAt).Microseconds()) / 1000.0
				if delta > 0 {
					tbtSumMs += delta
					tbtCount++
				}
			}
			lastTokenAt = now
		case shadowSSETerminal:
			seenDone = true
			if !seenToken {
				now := c.now()
				ttftMs = float64(now.Sub(start).Microseconds()) / 1000.0
				if ttftMs < 0 {
					ttftMs = 0
				}
			}
		}
	}

	var lineBuf []byte
	for {
		frag, err := br.ReadSlice('\n')
		if len(frag) > 0 {
			if len(lineBuf)+len(frag) <= 32*1024 {
				lineBuf = append(lineBuf, frag...)
			}
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		if len(lineBuf) > 0 {
			handleLine(lineBuf)
			lineBuf = lineBuf[:0]
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			isError = true
			if !seenDone && (errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded)) {
				isZombie = true
			}
			break
		}
	}

	if tbtCount > 0 {
		avgTBTMs = tbtSumMs / float64(tbtCount)
	}
	if !seenToken && !seenDone && !isError && errors.Is(ctx.Err(), context.DeadlineExceeded) {
		isError = true
		isZombie = true
	}
	return ttftMs, avgTBTMs, isError, isZombie
}

func hasShadowLoopHeader(h http.Header) bool {
	if len(h) == 0 {
		return false
	}
	return strings.TrimSpace(h.Get(ShadowHeaderName)) != ""
}

func sanitizeShadowHeaders(src http.Header, apiKeyEnv, correlationID, reqPath string, hasBody bool) http.Header {
	dst := make(http.Header, 8)

	// Collect any custom hop-by-hop headers named in Connection headers (RFC 9110).
	connTokens := make(map[string]bool)
	for _, connVal := range src.Values("Connection") {
		for _, tok := range strings.Split(connVal, ",") {
			cleaned := textproto.CanonicalMIMEHeaderKey(strings.TrimSpace(tok))
			if cleaned != "" {
				connTokens[cleaned] = true
			}
		}
	}

	for rawKey, vals := range src {
		canon := textproto.CanonicalMIMEHeaderKey(rawKey)
		if !allowedShadowHeaders[canon] || connTokens[canon] {
			continue
		}
		for _, v := range vals {
			dst.Add(canon, v)
		}
	}

	if hasBody && dst.Get("Content-Type") == "" {
		dst.Set("Content-Type", "application/json")
	}
	if correlationID != "" {
		dst.Set("X-Correlation-ID", correlationID)
	}

	// Always mark shadow requests to prevent recursion amplification.
	dst.Set(ShadowHeaderName, "1")

	isAnthropic := strings.HasPrefix(strings.TrimSpace(reqPath), "/v1/messages") ||
		strings.TrimSpace(src.Get("Anthropic-Version")) != ""
	if isAnthropic && dst.Get("Anthropic-Version") == "" {
		dst.Set("Anthropic-Version", "2023-06-01")
	}

	// Inject ONLY the target slice's own credential when configured and non-empty.
	if envName := strings.TrimSpace(apiKeyEnv); envName != "" {
		if token := strings.TrimSpace(os.Getenv(envName)); token != "" {
			if isAnthropic {
				dst.Set("x-api-key", token)
			} else {
				dst.Set("Authorization", "Bearer "+token)
			}
		}
	}

	return dst
}

func rewriteShadowModel(body []byte, upstreamModel string) []byte {
	if upstreamModel == "" || len(body) == 0 {
		return body
	}
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(body, &payload); err != nil || payload == nil {
		return body
	}
	encodedModel, err := json.Marshal(upstreamModel)
	if err != nil {
		return body
	}
	payload["model"] = encodedModel
	rewritten, err := json.Marshal(payload)
	if err != nil {
		return body
	}
	return rewritten
}

func buildShadowURL(endpoint, reqPath, rawQuery string) (string, error) {
	trimmed := strings.TrimSpace(endpoint)
	if trimmed == "" {
		return "", fmt.Errorf("shadow target endpoint is empty")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return "", fmt.Errorf("invalid shadow target endpoint: %w", err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" {
		return "", fmt.Errorf("shadow target endpoint must use http or https with non-empty host")
	}
	if u.User != nil {
		return "", fmt.Errorf("shadow target endpoint must not include embedded credentials")
	}

	basePath := strings.TrimRight(u.Path, "/")
	cleanPath := strings.TrimSpace(reqPath)
	if cleanPath != "" {
		if !strings.HasPrefix(cleanPath, "/") {
			cleanPath = "/" + cleanPath
		}
		u.Path = basePath + cleanPath
	} else if basePath == "" {
		u.Path = "/"
	}
	u.RawQuery = rawQuery
	u.Fragment = ""
	return u.String(), nil
}
