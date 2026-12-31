// SPDX-License-Identifier: Apache-2.0

package canary

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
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
	if exp != nil && exp.state != StateActive {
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
	headersClone := sanitizeShadowHeaders(req.Headers, req.TargetSlice.APIKeyEnv, req.CorrelationID, len(bodyClone) > 0)
	upstreamModel := req.UpstreamModel

	method := strings.TrimSpace(req.Method)
	if method == "" {
		method = http.MethodPost
	}
	experimentID := req.ExperimentID

	go func() {
		defer func() {
			_ = recover()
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
			c.RecordOutcome(experimentID, OutcomeSample{
				Role:       RoleCanary,
				IsShadow:   true,
				IsError:    true,
				ObservedAt: c.now(),
			})
		}
		return
	}
	defer func() {
		_ = resp.Body.Close()
	}()

	var firstChunk [4096]byte
	n, readErr := resp.Body.Read(firstChunk[:])
	ttftMs := float64(c.now().Sub(start).Microseconds()) / 1000.0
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

	if c.baseCtx.Err() != nil {
		return
	}

	isError := resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices
	if readErr != nil && !errors.Is(readErr, io.EOF) {
		isError = true
	}

	if experimentID != "" {
		sample := OutcomeSample{
			Role:       RoleCanary,
			IsShadow:   true,
			IsError:    isError,
			ObservedAt: c.now(),
		}
		if !isError && ttftMs > 0 {
			sample.TTFTMs = ttftMs
		}
		c.RecordOutcome(experimentID, sample)
	}
}

func hasShadowLoopHeader(h http.Header) bool {
	if len(h) == 0 {
		return false
	}
	return strings.TrimSpace(h.Get(ShadowHeaderName)) != ""
}

func sanitizeShadowHeaders(src http.Header, apiKeyEnv, correlationID string, hasBody bool) http.Header {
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

	// Inject ONLY the target slice's own bearer credential when configured and non-empty.
	if envName := strings.TrimSpace(apiKeyEnv); envName != "" {
		if token := strings.TrimSpace(os.Getenv(envName)); token != "" {
			dst.Set("Authorization", "Bearer "+token)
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
