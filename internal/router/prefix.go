// SPDX-License-Identifier: Apache-2.0

package router

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	numPrefixShards          = 64
	maxNodesPerBlock         = 8
	defaultPrefixBlockBytes  = 128
	defaultPrefixMaxBlocks   = 256
	defaultPrefixMinBlocks   = 1
	defaultPrefixCapacity    = 65536
	defaultPrefixTTL         = 300 * time.Second
	minSweepInterval         = 50 * time.Millisecond
	maxSweepInterval         = 30 * time.Second
	imageDataURISubstMinSize = 256
)

var _ PrefixIndex = (*ShardedPrefixIndex)(nil)

type nodeSlot struct {
	sliceID  string
	gen      uint64
	lastSeen int64 // unix nanos
}

type blockEntry struct {
	key      BlockHash
	lastSeen int64
	slots    [maxNodesPerBlock]nodeSlot
	prev     *blockEntry
	next     *blockEntry
}

type prefixShard struct {
	mu    sync.Mutex
	cap   int
	items map[BlockHash]*blockEntry
	head  *blockEntry // most recently used
	tail  *blockEntry // least recently used
}

// ShardedPrefixIndex is a 64-shard bounded LRU-TTL prefix cache keyed by chained
// 128-bit SHA-256 block hashes with O(1) per-slice generation invalidation (TRAP-07).
type ShardedPrefixIndex struct {
	blockBytes int
	maxBlocks  int
	minBlocks  int
	maxCanon   int
	ttl        time.Duration
	ttlNanos   int64
	seed       [16]byte
	now        func() time.Time

	shards [numPrefixShards]prefixShard

	genMu sync.RWMutex
	gens  map[string]*atomic.Uint64

	lifeMu    sync.Mutex
	started   bool
	closed    bool
	runCancel context.CancelFunc
	wg        sync.WaitGroup
	closeOnce sync.Once
}

// NewShardedPrefixIndex constructs a 64-shard bounded LRU-TTL prefix index with
// a cryptographically random per-process 128-bit hash seed.
func NewShardedPrefixIndex(
	blockBytes, maxBlocks, minBlocks, capacity int,
	ttl time.Duration,
	now func() time.Time,
) *ShardedPrefixIndex {
	return NewShardedPrefixIndexWithSeed(blockBytes, maxBlocks, minBlocks, capacity, ttl, now, nil)
}

// NewShardedPrefixIndexWithSeed constructs a ShardedPrefixIndex using an optional
// deterministic seed (for reproducible tests); when seed is empty, a random 128-bit
// seed is generated via crypto/rand.
func NewShardedPrefixIndexWithSeed(
	blockBytes, maxBlocks, minBlocks, capacity int,
	ttl time.Duration,
	now func() time.Time,
	seed []byte,
) *ShardedPrefixIndex {
	if blockBytes < 16 {
		blockBytes = defaultPrefixBlockBytes
	}
	if maxBlocks <= 0 {
		maxBlocks = defaultPrefixMaxBlocks
	}
	if minBlocks <= 0 {
		minBlocks = defaultPrefixMinBlocks
	}
	if capacity < numPrefixShards {
		if capacity <= 0 {
			capacity = defaultPrefixCapacity
		} else {
			capacity = numPrefixShards
		}
	}
	if ttl <= 0 {
		ttl = defaultPrefixTTL
	}
	if now == nil {
		now = time.Now
	}

	idx := &ShardedPrefixIndex{
		blockBytes: blockBytes,
		maxBlocks:  maxBlocks,
		minBlocks:  minBlocks,
		maxCanon:   blockBytes * maxBlocks,
		ttl:        ttl,
		ttlNanos:   ttl.Nanoseconds(),
		now:        now,
		gens:       make(map[string]*atomic.Uint64),
	}

	if len(seed) > 0 {
		sum := sha256.Sum256(seed)
		copy(idx.seed[:], sum[:16])
	} else {
		if _, err := rand.Read(idx.seed[:]); err != nil {
			// Fallback to timestamp-derived entropy only if OS CSPRNG fails.
			var fallback [8]byte
			binary.LittleEndian.PutUint64(fallback[:], uint64(now().UnixNano())) // #nosec G115 -- entropy fallback
			sum := sha256.Sum256(fallback[:])
			copy(idx.seed[:], sum[:16])
		}
	}

	baseCap := capacity / numPrefixShards
	rem := capacity % numPrefixShards
	for i := range idx.shards {
		sc := baseCap
		if i < rem {
			sc++
		}
		if sc < 1 {
			sc = 1
		}
		idx.shards[i] = prefixShard{
			cap:   sc,
			items: make(map[BlockHash]*blockEntry, min(sc, 128)),
		}
	}

	return idx
}

func shardIndex(k BlockHash) uint8 {
	return k[0] & (numPrefixShards - 1)
}

func (idx *ShardedPrefixIndex) sliceGen(sliceID string) uint64 {
	idx.genMu.RLock()
	ctr, ok := idx.gens[sliceID]
	idx.genMu.RUnlock()
	if !ok {
		return 0
	}
	return ctr.Load()
}

// BumpSliceGeneration invalidates all prefix entries for sliceID in O(1) time.
func (idx *ShardedPrefixIndex) BumpSliceGeneration(sliceID string) {
	if sliceID == "" {
		return
	}
	idx.genMu.RLock()
	ctr, ok := idx.gens[sliceID]
	idx.genMu.RUnlock()
	if ok {
		ctr.Add(1)
		return
	}

	idx.genMu.Lock()
	ctr, ok = idx.gens[sliceID]
	if !ok {
		ctr = &atomic.Uint64{}
		idx.gens[sliceID] = ctr
	}
	ctr.Add(1)
	idx.genMu.Unlock()
}

// ExtractKeys canonicalizes reqBody for endpointKind ("chat", "comp", "messages", "embed")
// and logical modelID, stopping early at blockBytes * maxBlocks, and returns chained
// 128-bit SHA-256 BlockHashes.
func (idx *ShardedPrefixIndex) ExtractKeys(endpointKind, modelID string, reqBody []byte) []BlockHash {
	return idx.ExtractKeysWithNamespace("", endpointKind, modelID, reqBody)
}

// ExtractKeysWithNamespace canonicalizes reqBody and folds non-empty tenantNS cleanly into
// the initial SHA-256 chain state so identical prompts from distinct tenants produce
// completely disjoint BlockHash chains.
func (idx *ShardedPrefixIndex) ExtractKeysWithNamespace(tenantNS, endpointKind, modelID string, reqBody []byte) []BlockHash {
	if len(reqBody) == 0 {
		return nil
	}

	canon := canonicalizePrefixPayload(endpointKind, modelID, reqBody, idx.maxCanon)
	if len(canon) == 0 {
		return nil
	}

	fullBlocks := len(canon) / idx.blockBytes
	if fullBlocks > idx.maxBlocks {
		fullBlocks = idx.maxBlocks
	}

	var chunks [][]byte
	if fullBlocks > 0 {
		chunks = make([][]byte, fullBlocks)
		for i := range fullBlocks {
			start := i * idx.blockBytes
			chunks[i] = canon[start : start+idx.blockBytes]
		}
	} else if idx.minBlocks <= 1 {
		// Short prompt under one block: hash the canonical payload as a single block
		// so identical short prompts match while different tools/models diverge cleanly.
		chunks = [][]byte{canon}
	}

	if len(chunks) < idx.minBlocks {
		return nil
	}

	keys := make([]BlockHash, len(chunks))
	prev := idx.seed
	h := sha256.New()
	var sum [sha256.Size]byte

	if ns := strings.TrimSpace(tenantNS); ns != "" {
		h.Reset()
		_, _ = h.Write(prev[:])
		_, _ = h.Write([]byte("tenant-ns\x00"))
		_, _ = h.Write([]byte(ns))
		_, _ = h.Write([]byte{0})
		h.Sum(sum[:0])
		copy(prev[:], sum[:16])
	}

	for i, ch := range chunks {
		h.Reset()
		_, _ = h.Write(prev[:])
		_, _ = h.Write(ch)
		h.Sum(sum[:0])
		copy(keys[i][:], sum[:16])
		prev = keys[i]
	}

	return keys
}

// Lookup computes contiguous block-0 prefix match ratios in [0.0, 1.0] for each candidateSliceID.
func (idx *ShardedPrefixIndex) Lookup(keys []BlockHash, candidateSliceIDs []string) map[string]float64 {
	scores := make(map[string]float64, len(candidateSliceIDs))
	for _, sid := range candidateSliceIDs {
		scores[sid] = 0.0
	}
	if len(keys) == 0 || len(candidateSliceIDs) == 0 {
		return scores
	}

	nowNano := idx.now().UnixNano()
	active := make([]string, 0, len(candidateSliceIDs))
	gens := make(map[string]uint64, len(candidateSliceIDs))
	matched := make(map[string]int, len(candidateSliceIDs))

	for _, sid := range candidateSliceIDs {
		if sid == "" {
			continue
		}
		if _, dup := gens[sid]; dup {
			continue
		}
		active = append(active, sid)
		gens[sid] = idx.sliceGen(sid)
	}

	totalBlocks := float64(len(keys))
	nextActive := make([]string, 0, len(active))

	for _, key := range keys {
		if len(active) == 0 {
			break
		}

		shard := &idx.shards[shardIndex(key)]
		shard.mu.Lock()
		entry, ok := shard.items[key]
		if !ok {
			shard.mu.Unlock()
			break
		}
		if nowNano-entry.lastSeen > idx.ttlNanos {
			shard.removeLocked(entry)
			shard.mu.Unlock()
			break
		}
		// Maintain monotonic LRU+TTL order so sweepExpired never strands expired entries near head.
		entry.lastSeen = nowNano
		shard.moveToFrontLocked(entry)
		slotsCopy := entry.slots
		shard.mu.Unlock()

		nextActive = nextActive[:0]
		for _, sid := range active {
			wantGen := gens[sid]
			hit := false
			for i := range slotsCopy {
				sl := &slotsCopy[i]
				if sl.sliceID == sid && sl.gen == wantGen && nowNano-sl.lastSeen <= idx.ttlNanos {
					hit = true
					break
				}
			}
			if hit {
				matched[sid]++
				nextActive = append(nextActive, sid)
			}
		}

		active, nextActive = nextActive, active
	}

	for sid, count := range matched {
		if count > 0 {
			scores[sid] = float64(count) / totalBlocks
		}
	}

	return scores
}

// Record inserts or refreshes prefix block affinity for sliceID at its current generation.
func (idx *ShardedPrefixIndex) Record(sliceID string, keys []BlockHash) {
	if sliceID == "" || len(keys) == 0 {
		return
	}

	nowNano := idx.now().UnixNano()
	curGen := idx.sliceGen(sliceID)

	for _, key := range keys {
		shard := &idx.shards[shardIndex(key)]
		shard.mu.Lock()
		entry, ok := shard.items[key]
		if !ok {
			entry = &blockEntry{
				key:      key,
				lastSeen: nowNano,
			}
			entry.slots[0] = nodeSlot{
				sliceID:  sliceID,
				gen:      curGen,
				lastSeen: nowNano,
			}
			shard.insertFrontLocked(entry)
			shard.evictIfOverCapLocked()
			shard.mu.Unlock()
			continue
		}

		entry.lastSeen = nowNano
		shard.moveToFrontLocked(entry)

		// Update existing slot, fill empty/expired/stale slot, or replace oldest slot.
		targetIdx := -1
		oldestIdx := 0
		oldestSeen := entry.slots[0].lastSeen

		for i := range entry.slots {
			sl := &entry.slots[i]
			if sl.sliceID == sliceID {
				targetIdx = i
				break
			}
			if sl.sliceID == "" {
				if targetIdx < 0 {
					targetIdx = i
				}
				continue
			}
			if nowNano-sl.lastSeen > idx.ttlNanos || sl.gen != idx.sliceGen(sl.sliceID) {
				if targetIdx < 0 {
					targetIdx = i
				}
				continue
			}
			if sl.lastSeen < oldestSeen {
				oldestSeen = sl.lastSeen
				oldestIdx = i
			}
		}

		if targetIdx < 0 {
			targetIdx = oldestIdx
		}
		entry.slots[targetIdx] = nodeSlot{
			sliceID:  sliceID,
			gen:      curGen,
			lastSeen: nowNano,
		}
		shard.mu.Unlock()
	}
}

// EvictKeysForSlice removes sliceID's affinity from the specified prefix block keys.
func (idx *ShardedPrefixIndex) EvictKeysForSlice(sliceID string, keys []BlockHash) {
	if sliceID == "" || len(keys) == 0 {
		return
	}

	for _, key := range keys {
		shard := &idx.shards[shardIndex(key)]
		shard.mu.Lock()
		entry, ok := shard.items[key]
		if ok {
			remaining := 0
			for i := range entry.slots {
				if entry.slots[i].sliceID == sliceID {
					entry.slots[i] = nodeSlot{}
				} else if entry.slots[i].sliceID != "" {
					remaining++
				}
			}
			if remaining == 0 {
				shard.removeLocked(entry)
			}
		}
		shard.mu.Unlock()
	}
}

// Size returns the current number of cached block entries across all 64 shards.
func (idx *ShardedPrefixIndex) Size() int {
	total := 0
	for i := range idx.shards {
		shard := &idx.shards[i]
		shard.mu.Lock()
		total += len(shard.items)
		shard.mu.Unlock()
	}
	return total
}

// Start launches the background TTL expiry sweeper guarded against Close() races (TRAP-10).
func (idx *ShardedPrefixIndex) Start(ctx context.Context) {
	idx.lifeMu.Lock()
	if idx.closed || idx.started {
		idx.lifeMu.Unlock()
		return
	}
	idx.started = true
	runCtx, cancel := context.WithCancel(ctx)
	idx.runCancel = cancel
	idx.wg.Add(1)
	idx.lifeMu.Unlock()

	go func() {
		defer idx.wg.Done()
		idx.sweepLoop(runCtx)
	}()
}

// Close stops the background TTL sweeper and waits deterministically for exit (TRAP-10).
func (idx *ShardedPrefixIndex) Close() error {
	idx.closeOnce.Do(func() {
		idx.lifeMu.Lock()
		idx.closed = true
		cancel := idx.runCancel
		idx.lifeMu.Unlock()

		if cancel != nil {
			cancel()
		}
		idx.wg.Wait()
	})
	return nil
}

func (idx *ShardedPrefixIndex) sweepLoop(ctx context.Context) {
	interval := idx.ttl / 2
	if interval < minSweepInterval {
		interval = minSweepInterval
	}
	if interval > maxSweepInterval {
		interval = maxSweepInterval
	}

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			idx.sweepExpired()
		}
	}
}

func (idx *ShardedPrefixIndex) sweepExpired() {
	nowNano := idx.now().UnixNano()
	for i := range idx.shards {
		shard := &idx.shards[i]
		shard.mu.Lock()
		// Tail holds the least recently updated entries.
		for shard.tail != nil && nowNano-shard.tail.lastSeen > idx.ttlNanos {
			shard.removeLocked(shard.tail)
		}
		shard.mu.Unlock()
	}
}

func (s *prefixShard) insertFrontLocked(e *blockEntry) {
	s.items[e.key] = e
	e.prev = nil
	e.next = s.head
	if s.head != nil {
		s.head.prev = e
	}
	s.head = e
	if s.tail == nil {
		s.tail = e
	}
}

func (s *prefixShard) moveToFrontLocked(e *blockEntry) {
	if s.head == e {
		return
	}
	if e.prev != nil {
		e.prev.next = e.next
	}
	if e.next != nil {
		e.next.prev = e.prev
	}
	if s.tail == e {
		s.tail = e.prev
	}
	e.prev = nil
	e.next = s.head
	if s.head != nil {
		s.head.prev = e
	}
	s.head = e
	if s.tail == nil {
		s.tail = e
	}
}

func (s *prefixShard) removeLocked(e *blockEntry) {
	delete(s.items, e.key)
	if e.prev != nil {
		e.prev.next = e.next
	} else {
		s.head = e.next
	}
	if e.next != nil {
		e.next.prev = e.prev
	} else {
		s.tail = e.prev
	}
	e.prev = nil
	e.next = nil
}

func (s *prefixShard) evictIfOverCapLocked() {
	for len(s.items) > s.cap && s.tail != nil {
		s.removeLocked(s.tail)
	}
}

// boundedBuf accumulates canonical prefix bytes with an early-stop hard cap
// that never splits multi-byte UTF-8 runes across its boundary.
type boundedBuf struct {
	buf       []byte
	cap       int
	truncated bool
}

func newBoundedBuf(limit int) *boundedBuf {
	initCap := min(limit, 4096)
	return &boundedBuf{
		buf: make([]byte, 0, initCap),
		cap: limit,
	}
}

func (b *boundedBuf) full() bool {
	return b.truncated || len(b.buf) >= b.cap
}

func (b *boundedBuf) writeString(s string) {
	if b.truncated {
		return
	}
	rem := b.cap - len(b.buf)
	if rem <= 0 {
		b.truncated = true
		return
	}
	if len(s) > rem {
		s = truncateUTF8String(s, rem)
		b.buf = append(b.buf, s...)
		b.truncated = true
		return
	}
	b.buf = append(b.buf, s...)
}

func (b *boundedBuf) writeByte(c byte) {
	if b.truncated || len(b.buf) >= b.cap {
		b.truncated = true
		return
	}
	b.buf = append(b.buf, c)
}

func (b *boundedBuf) writeBytes(p []byte) {
	if b.truncated {
		return
	}
	rem := b.cap - len(b.buf)
	if rem <= 0 {
		b.truncated = true
		return
	}
	if len(p) > rem {
		p = truncateUTF8Bytes(p, rem)
		b.buf = append(b.buf, p...)
		b.truncated = true
		return
	}
	b.buf = append(b.buf, p...)
}

// truncateUTF8Bytes returns the longest prefix of p with length <= maxBytes that
// ends on a valid UTF-8 rune boundary (never splitting multi-byte Vietnamese/CJK runes).
func truncateUTF8Bytes(p []byte, maxBytes int) []byte {
	if len(p) <= maxBytes {
		return p
	}
	if maxBytes <= 0 {
		return p[:0]
	}
	end := maxBytes
	for end > 0 && !utf8.RuneStart(p[end]) {
		end--
	}
	return p[:end]
}

// truncateUTF8String returns the longest prefix of s with byte length <= maxBytes
// that ends on a valid UTF-8 rune boundary.
func truncateUTF8String(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	if maxBytes <= 0 {
		return ""
	}
	end := maxBytes
	for end > 0 && !utf8.RuneStart(s[end]) {
		end--
	}
	return s[:end]
}

type prefixEnvelope struct {
	System         json.RawMessage `json:"system"`
	Tools          json.RawMessage `json:"tools"`
	ToolChoice     json.RawMessage `json:"tool_choice"`
	ResponseFormat json.RawMessage `json:"response_format"`
	Messages       json.RawMessage `json:"messages"`
	Prompt         json.RawMessage `json:"prompt"`
	Input          json.RawMessage `json:"input"`
}

func canonicalizePrefixPayload(endpointKind, modelID string, reqBody []byte, maxBytes int) []byte {
	bw := newBoundedBuf(maxBytes)
	bw.writeString("v1\x00")
	bw.writeString(endpointKind)
	bw.writeByte(0)
	bw.writeString(modelID)
	bw.writeByte(0)

	var env prefixEnvelope
	if err := json.Unmarshal(reqBody, &env); err != nil {
		// Non-JSON payload fallback: bounded raw bytes.
		bw.writeBytes(reqBody)
		return bw.buf
	}

	wroteStructured := false

	switch endpointKind {
	case "messages":
		// Anthropic /v1/messages: system (string or content-block array) + sorted tools + messages[].
		if len(env.System) > 0 && !isJSONNull(env.System) {
			bw.writeString("system:")
			writeCanonicalRaw(bw, env.System, "system")
			bw.writeByte(0)
			wroteStructured = true
		}
		if len(env.Tools) > 0 && !isJSONNull(env.Tools) {
			bw.writeString("tools:")
			writeCanonicalRaw(bw, env.Tools, "tools")
			bw.writeByte(0)
			wroteStructured = true
		}
		if len(env.ToolChoice) > 0 && !isJSONNull(env.ToolChoice) {
			bw.writeString("tool_choice:")
			writeCanonicalRaw(bw, env.ToolChoice, "tool_choice")
			bw.writeByte(0)
			wroteStructured = true
		}
		if len(env.Messages) > 0 && !isJSONNull(env.Messages) {
			bw.writeString("messages:")
			writeCanonicalRaw(bw, env.Messages, "messages")
			wroteStructured = true
		}
	case "comp":
		if len(env.Prompt) > 0 && !isJSONNull(env.Prompt) {
			bw.writeString("prompt:")
			writeCanonicalRaw(bw, env.Prompt, "prompt")
			wroteStructured = true
		}
	case "embed":
		if len(env.Input) > 0 && !isJSONNull(env.Input) {
			bw.writeString("input:")
			writeCanonicalRaw(bw, env.Input, "input")
			wroteStructured = true
		}
	default:
		// OpenAI /v1/chat/completions ("chat"): key-sorted tools before messages[].
		if len(env.Tools) > 0 && !isJSONNull(env.Tools) {
			bw.writeString("tools:")
			writeCanonicalRaw(bw, env.Tools, "tools")
			bw.writeByte(0)
			wroteStructured = true
		}
		if len(env.ToolChoice) > 0 && !isJSONNull(env.ToolChoice) {
			bw.writeString("tool_choice:")
			writeCanonicalRaw(bw, env.ToolChoice, "tool_choice")
			bw.writeByte(0)
			wroteStructured = true
		}
		if len(env.ResponseFormat) > 0 && !isJSONNull(env.ResponseFormat) {
			bw.writeString("response_format:")
			writeCanonicalRaw(bw, env.ResponseFormat, "response_format")
			bw.writeByte(0)
			wroteStructured = true
		}
		if len(env.Messages) > 0 && !isJSONNull(env.Messages) {
			bw.writeString("messages:")
			writeCanonicalRaw(bw, env.Messages, "messages")
			wroteStructured = true
		}
	}

	if !wroteStructured {
		writeCanonicalRaw(bw, reqBody, "")
	}

	return bw.buf
}

func isJSONNull(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}

func writeCanonicalRaw(bw *boundedBuf, raw []byte, parentKey string) {
	if bw.full() || len(raw) == 0 {
		return
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var val any
	if err := dec.Decode(&val); err != nil {
		bw.writeBytes(raw)
		return
	}
	writeCanonicalValue(bw, val, parentKey, false)
}

func writeCanonicalValue(bw *boundedBuf, v any, keyName string, insideImage bool) {
	if bw.full() {
		return
	}

	switch typed := v.(type) {
	case nil:
		bw.writeString("null")
	case bool:
		if typed {
			bw.writeString("true")
		} else {
			bw.writeString("false")
		}
	case json.Number:
		bw.writeString(typed.String())
	case float64:
		bw.writeString(strconv.FormatFloat(typed, 'g', -1, 64))
	case string:
		if shouldHashBinaryField(keyName, insideImage, typed) {
			sum := sha256.Sum256([]byte(typed))
			bw.writeString(`"sha256:`)
			bw.writeString(hex.EncodeToString(sum[:]))
			bw.writeByte('"')
			return
		}
		writeQuotedJSONString(bw, typed)
	case []any:
		bw.writeByte('[')
		for i, elem := range typed {
			if bw.full() {
				return
			}
			if i > 0 {
				bw.writeByte(',')
			}
			writeCanonicalValue(bw, elem, "", insideImage)
		}
		bw.writeByte(']')
	case map[string]any:
		keys := make([]string, 0, len(typed))
		for k := range typed {
			keys = append(keys, k)
		}
		slices.Sort(keys)

		childImage := insideImage || keyName == "image_url" || isImageSourceObject(typed)

		bw.writeByte('{')
		for i, k := range keys {
			if bw.full() {
				return
			}
			if i > 0 {
				bw.writeByte(',')
			}
			writeQuotedJSONString(bw, k)
			bw.writeByte(':')
			writeCanonicalValue(bw, typed[k], k, childImage)
		}
		bw.writeByte('}')
	default:
		encoded, err := json.Marshal(typed)
		if err == nil {
			bw.writeBytes(encoded)
		}
	}
}

func isImageSourceObject(m map[string]any) bool {
	t, ok := m["type"].(string)
	if !ok {
		return false
	}
	if t == "base64" {
		if _, hasData := m["data"]; hasData {
			return true
		}
	}
	return t == "image" || t == "image_url"
}

func shouldHashBinaryField(keyName string, insideImage bool, val string) bool {
	if keyName == "image_url" {
		return true
	}
	if insideImage && (keyName == "url" || keyName == "data") {
		return true
	}
	if len(val) >= imageDataURISubstMinSize && strings.HasPrefix(val, "data:image/") {
		return true
	}
	return false
}

func writeQuotedJSONString(bw *boundedBuf, s string) {
	if bw.full() {
		return
	}
	// Limit work on huge strings that already exceed remaining canonical buffer capacity
	// while keeping the cut strictly on a valid UTF-8 rune boundary before json.Marshal.
	rem := bw.cap - len(bw.buf)
	if len(s) > rem+4 {
		s = truncateUTF8String(s, rem+4)
	}
	encoded, err := json.Marshal(s)
	if err != nil {
		bw.writeString(strconv.Quote(s))
		return
	}
	bw.writeBytes(encoded)
}
