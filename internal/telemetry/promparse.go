// SPDX-License-Identifier: Apache-2.0

package telemetry

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"math"
	"strconv"

	"github.com/vantbhp/magic-box-mesh/internal/planner"
)

type metricSlot uint8

const (
	slotNone metricSlot = iota

	// SGLang slots.
	slotSGLangRunning
	slotSGLangQueue
	slotSGLangPreallocQueue
	slotSGLangTokenUsage
	slotSGLangCachedTokens
	slotSGLangPromptTokens
	slotSGLangCacheHitRate

	// vLLM / vLLM-Neuron slots.
	slotVLLMRunning
	slotVLLMWaiting
	slotVLLMSwapped
	slotVLLMKVUsagePrimary
	slotVLLMKVUsageFallback
	slotVLLMCacheHitsTotal
	slotVLLMCacheHitsBare
	slotVLLMCacheQueriesTotal
	slotVLLMCacheQueriesBare
	slotVLLMCacheHitRateGauge
	slotVLLMNeuronDiag

	// NKI Gateway slots.
	slotNKIRunning
	slotNKIWaiting
	slotNKIKVUsage
	slotNKICacheHitRate

	// llama.cpp server Prometheus slots.
	slotLlamaCppRunning
	slotLlamaCppDeferred
	slotLlamaCppKVUsage
	slotLlamaCppBusySlotsPerDecode

	// Generic adapter slots.
	slotGenericRunning
	slotGenericWaiting
	slotGenericQueue
	slotGenericKVUsage
	slotGenericCacheHitRate
)

type parsedLabels struct {
	modelName    string
	hasModelName bool
	dpRank       string
	tpRank       string
	ppRank       string
	cacheSource  string
	engine       string
}

type parseMeta struct {
	hasCacheCounters bool
	hasHitRateGauge  bool
	hitRateGauge     float64
}

type sglangDPKey struct {
	modelName string
	dpRank    string
}

type sglangRankKey struct {
	modelName string
	dpRank    string
	tpRank    string
	ppRank    string
}

type sglangDPAgg struct {
	running            float64
	queue              float64
	prealloc           float64
	promptTokens       float64
	hasPrompt          bool
	hitRate            float64
	hasHitRate         bool
	cachedByRankSource map[sglangRankSourceKey]float64
	hasCachedTokens    bool
}

type sglangRankSourceKey struct {
	modelName   string
	dpRank      string
	tpRank      string
	ppRank      string
	cacheSource string
}

type vllmEngineKey struct {
	modelName string
	engine    string
}

type vllmEngineAgg struct {
	running         float64
	waiting         float64
	swapped         float64
	kvPrimary       float64
	hasKVPrimary    bool
	kvFallback      float64
	hasKVFallback   bool
	hitsTotal       float64
	hasHitsTotal    bool
	hitsBare        float64
	hasHitsBare     bool
	queriesTotal    float64
	hasQueriesTotal bool
	queriesBare     float64
	hasQueriesBare  bool
	hitRateGauge    float64
	hasHitRateGauge bool
}

type nkiAgg struct {
	running      float64
	hasRunning   bool
	waiting      float64
	hasWaiting   bool
	kvUsage      float64
	hasKVUsage   bool
	hitRateSum   float64
	hitRateCount int
}

type llamacppAgg struct {
	running         float64
	hasRunning      bool
	deferred        float64
	hasWait         bool
	kvUsage         float64
	hasKVUsage      bool
	busySlotsPerDec float64
	hasBusySlots    bool
}

type genericAgg struct {
	running      float64
	waiting      float64
	queue        float64
	kvUsage      float64
	hasKVUsage   bool
	hitRateSum   float64
	hitRateCount int
}

// ParsePrometheusStream parses Prometheus 0.0.4 / OpenMetrics text with strict
// maxBodyBytes cap, zero regex, NaN/±Inf/negative rejection, and
// SGLang/vLLM/vLLM-Neuron/NKI/Generic normalization.
func ParsePrometheusStream(
	r io.Reader,
	adapter planner.TelemetryAdapter,
	modelFilter string,
	override *planner.GenericMetricOverride,
	maxBodyBytes int64,
) (SliceMetricsSnapshot, error) {
	snap, _, err := parsePrometheusStreamDetailed(r, adapter, modelFilter, override, maxBodyBytes)
	return snap, err
}

func parsePrometheusStreamDetailed(
	r io.Reader,
	adapter planner.TelemetryAdapter,
	modelFilter string,
	override *planner.GenericMetricOverride,
	maxBodyBytes int64,
) (SliceMetricsSnapshot, parseMeta, error) {
	snap := newEmptySnapshot("", "", adapter)
	var meta parseMeta

	if adapter == planner.AdapterPassiveOnly {
		return snap, meta, nil
	}
	if r == nil {
		return snap, meta, errors.New("nil prometheus reader")
	}
	if maxBodyBytes <= 0 {
		maxBodyBytes = DefaultMaxScrapeBodyBytes
	}

	kvScale := 1.0
	if override != nil && override.KVUsageScale > 0 && !math.IsNaN(override.KVUsageScale) && !math.IsInf(override.KVUsageScale, 0) {
		kvScale = override.KVUsageScale
	}

	state := newStreamAggregator(adapter, modelFilter, override, kvScale)

	// TRAP-03 & TRAP-08: Hard body cap via LimitedReader + bufio.Reader.ReadSlice
	// so single lines exceeding 64 KiB are drained cleanly without aborting the scrape.
	lr := &io.LimitedReader{R: r, N: maxBodyBytes + 1}
	br := bufio.NewReaderSize(lr, MaxLineBytes)

	var totalRead int64
	for {
		line, err := br.ReadSlice('\n')
		if errors.Is(err, bufio.ErrBufferFull) {
			totalRead += int64(len(line))
			snap.ParseErrors++
			// Drain the remainder of this oversized line cleanly without allocating.
			hitEOF, drainErr := drainOversizedLine(br, &totalRead)
			if totalRead > maxBodyBytes {
				snap.Truncated = true
				break
			}
			if drainErr != nil {
				return snap, meta, drainErr
			}
			if hitEOF {
				if lr.N == 0 {
					snap.Truncated = true
				}
				break
			}
			continue
		}

		totalRead += int64(len(line))

		if errors.Is(err, io.EOF) {
			if lr.N == 0 || totalRead > maxBodyBytes {
				snap.Truncated = true
				break
			}
			if len(line) > 0 {
				state.processLine(line, &snap)
			}
			break
		}
		if err != nil {
			return snap, meta, err
		}

		if totalRead > maxBodyBytes {
			snap.Truncated = true
			break
		}

		state.processLine(line, &snap)
	}

	state.finalize(&snap, &meta)
	return snap, meta, nil
}

func drainOversizedLine(br *bufio.Reader, totalRead *int64) (hitEOF bool, err error) {
	for {
		chunk, rerr := br.ReadSlice('\n')
		*totalRead += int64(len(chunk))
		if errors.Is(rerr, bufio.ErrBufferFull) {
			continue
		}
		if errors.Is(rerr, io.EOF) {
			return true, nil
		}
		if rerr != nil {
			return false, rerr
		}
		return false, nil
	}
}

type streamAggregator struct {
	adapter     planner.TelemetryAdapter
	modelFilter string
	override    *planner.GenericMetricOverride
	kvScale     float64

	sglangDPs      map[sglangDPKey]*sglangDPAgg
	sglangMaxKV    float64
	sglangHasKV    bool
	vllmEngines    map[vllmEngineKey]*vllmEngineAgg
	nki            nkiAgg
	llamacpp       llamacppAgg
	generic        genericAgg
	matchedQueueKV int
}

func newStreamAggregator(
	adapter planner.TelemetryAdapter,
	modelFilter string,
	override *planner.GenericMetricOverride,
	kvScale float64,
) *streamAggregator {
	return &streamAggregator{
		adapter:     adapter,
		modelFilter: modelFilter,
		override:    override,
		kvScale:     kvScale,
	}
}

func (a *streamAggregator) processLine(rawLine []byte, snap *SliceMetricsSnapshot) {
	line := trimASCIIWhitespace(rawLine)
	if len(line) == 0 || line[0] == '#' {
		return
	}

	// Scan metric name: [a-zA-Z_:][a-zA-Z0-9_:]*
	if !isMetricNameStart(line[0]) {
		snap.ParseErrors++
		return
	}
	nameEnd := 1
	for nameEnd < len(line) && isMetricNameChar(line[nameEnd]) {
		nameEnd++
	}
	metricName := line[:nameEnd]
	rest := line[nameEnd:]

	// Next byte must begin a label block or whitespace delimiter before value.
	if len(rest) == 0 || (rest[0] != '{' && rest[0] != ' ' && rest[0] != '\t') {
		snap.ParseErrors++
		return
	}

	// Pre-filter metric family BEFORE allocating any label strings/maps.
	slot := a.classifyMetric(metricName)

	var labels parsedLabels
	pos := 0
	if rest[0] == '{' {
		var ok bool
		labels, pos, ok = parseLabelBlock(rest, slot != slotNone)
		if !ok {
			snap.ParseErrors++
			return
		}
		rest = rest[pos:]
	}

	// Skip unwanted metric families without further work or allocations.
	if slot == slotNone {
		return
	}

	// Apply model_name filter if configured and present on this series.
	if a.modelFilter != "" && labels.hasModelName && labels.modelName != a.modelFilter {
		return
	}

	// Parse sample value token (first whitespace-delimited token; ignore trailing timestamp/exemplar).
	rest = trimLeadingSpaceTab(rest)
	if len(rest) == 0 {
		snap.ParseErrors++
		return
	}
	valEnd := 0
	for valEnd < len(rest) && rest[valEnd] != ' ' && rest[valEnd] != '\t' {
		valEnd++
	}
	valToken := rest[:valEnd]

	val, err := strconv.ParseFloat(string(valToken), 64)
	if err != nil {
		snap.ParseErrors++
		return
	}
	// TRAP-11: Reject NaN, ±Inf, and negative values.
	if math.IsNaN(val) || math.IsInf(val, 0) || val < 0 {
		snap.InvalidFloats++
		return
	}
	if val == 0 {
		val = 0 // Normalize -0.0 to +0.0.
	}

	a.recordSample(slot, labels, val)
}

func (a *streamAggregator) classifyMetric(name []byte) metricSlot {
	switch a.adapter {
	case planner.AdapterSGLang:
		return classifySGLangMetric(name)
	case planner.AdapterVLLM:
		return classifyVLLMMetric(name, false)
	case planner.AdapterVLLMNeuron:
		return classifyVLLMMetric(name, true)
	case planner.AdapterNKIGateway:
		if s := classifyNKIMetric(name); s != slotNone {
			return s
		}
		return classifyVLLMMetric(name, false)
	case planner.AdapterLlamaCpp:
		return classifyLlamaCppMetric(name)
	case planner.AdapterGeneric:
		return a.classifyGenericMetric(name)
	default:
		return slotNone
	}
}

func classifySGLangMetric(name []byte) metricSlot {
	// Normalize leading "sglang_" -> "sglang:" without heap allocation.
	var suffix []byte
	switch {
	case bytes.HasPrefix(name, []byte("sglang:")):
		suffix = name[len("sglang:"):]
	case bytes.HasPrefix(name, []byte("sglang_")):
		suffix = name[len("sglang_"):]
	default:
		return slotNone
	}

	switch string(suffix) {
	case "num_running_reqs":
		return slotSGLangRunning
	case "num_queue_reqs":
		return slotSGLangQueue
	case "num_prefill_prealloc_queue_reqs":
		return slotSGLangPreallocQueue
	case "token_usage":
		return slotSGLangTokenUsage
	case "cached_tokens_total", "cached_tokens":
		return slotSGLangCachedTokens
	case "prompt_tokens_total", "prompt_tokens":
		return slotSGLangPromptTokens
	case "cache_hit_rate":
		return slotSGLangCacheHitRate
	default:
		return slotNone
	}
}

func classifyVLLMMetric(name []byte, includeNeuron bool) metricSlot {
	if bytes.HasPrefix(name, []byte("vllm:")) {
		switch string(name[len("vllm:"):]) {
		case "num_requests_running":
			return slotVLLMRunning
		case "num_requests_waiting":
			return slotVLLMWaiting
		case "num_requests_swapped":
			return slotVLLMSwapped
		case "kv_cache_usage_perc":
			return slotVLLMKVUsagePrimary
		case "gpu_cache_usage_perc":
			return slotVLLMKVUsageFallback
		case "prefix_cache_hits_total":
			return slotVLLMCacheHitsTotal
		case "prefix_cache_hits":
			return slotVLLMCacheHitsBare
		case "prefix_cache_queries_total":
			return slotVLLMCacheQueriesTotal
		case "prefix_cache_queries":
			return slotVLLMCacheQueriesBare
		case "gpu_prefix_cache_hit_rate":
			return slotVLLMCacheHitRateGauge
		default:
			return slotNone
		}
	}
	if includeNeuron && bytes.HasPrefix(name, []byte("vllm_neuron:")) {
		switch string(name[len("vllm_neuron:"):]) {
		case "neff_execution_count",
			"neff_execution_count_total",
			"num_seqs_padding_count",
			"num_seqs_padding_sum",
			"num_batched_tokens_padding_count",
			"num_batched_tokens_padding_sum":
			return slotVLLMNeuronDiag
		default:
			return slotNone
		}
	}
	return slotNone
}

func classifyNKIMetric(name []byte) metricSlot {
	switch string(name) {
	case "nki_box_inflight_requests":
		return slotNKIRunning
	case "nki_box_queue_depth":
		return slotNKIWaiting
	case "nki_box_kv_cache_utilization":
		return slotNKIKVUsage
	case "nki_box_prefix_cache_hit_rate", "nki_box_cache_hit_rate":
		return slotNKICacheHitRate
	default:
		return slotNone
	}
}

func classifyLlamaCppMetric(name []byte) metricSlot {
	var suffix []byte
	switch {
	case bytes.HasPrefix(name, []byte("llamacpp:")):
		suffix = name[len("llamacpp:"):]
	case bytes.HasPrefix(name, []byte("llamacpp_")):
		suffix = name[len("llamacpp_"):]
	default:
		return slotNone
	}
	switch string(suffix) {
	case "requests_processing":
		return slotLlamaCppRunning
	case "requests_deferred":
		return slotLlamaCppDeferred
	case "kv_cache_usage_ratio":
		return slotLlamaCppKVUsage
	case "n_busy_slots_per_decode":
		return slotLlamaCppBusySlotsPerDecode
	default:
		return slotNone
	}
}

func (a *streamAggregator) classifyGenericMetric(name []byte) metricSlot {
	if a.override == nil {
		return slotNone
	}
	s := string(name)
	switch {
	case a.override.RunningMetric != "" && s == a.override.RunningMetric:
		return slotGenericRunning
	case a.override.WaitingMetric != "" && s == a.override.WaitingMetric:
		return slotGenericWaiting
	case a.override.QueueMetric != "" && s == a.override.QueueMetric:
		return slotGenericQueue
	case a.override.KVUsageMetric != "" && s == a.override.KVUsageMetric:
		return slotGenericKVUsage
	case a.override.CacheHitMetric != "" && s == a.override.CacheHitMetric:
		return slotGenericCacheHitRate
	default:
		return slotNone
	}
}

func (a *streamAggregator) getSGLangDP(labels parsedLabels) *sglangDPAgg {
	if a.sglangDPs == nil {
		a.sglangDPs = make(map[sglangDPKey]*sglangDPAgg, 4)
	}
	dpRank := labels.dpRank
	if dpRank == "" {
		dpRank = "0"
	}
	key := sglangDPKey{
		modelName: labels.modelName,
		dpRank:    dpRank,
	}
	agg, ok := a.sglangDPs[key]
	if !ok {
		agg = &sglangDPAgg{}
		a.sglangDPs[key] = agg
	}
	return agg
}

func (a *streamAggregator) getVLLMEngine(labels parsedLabels) *vllmEngineAgg {
	if a.vllmEngines == nil {
		a.vllmEngines = make(map[vllmEngineKey]*vllmEngineAgg, 4)
	}
	eng := labels.engine
	if eng == "" {
		eng = "0"
	}
	key := vllmEngineKey{
		modelName: labels.modelName,
		engine:    eng,
	}
	agg, ok := a.vllmEngines[key]
	if !ok {
		agg = &vllmEngineAgg{}
		a.vllmEngines[key] = agg
	}
	return agg
}

func (a *streamAggregator) recordSample(slot metricSlot, labels parsedLabels, val float64) {
	switch slot {
	// SGLang: max across (tp_rank, pp_rank) within dp_rank; sum across dp_rank.
	case slotSGLangRunning:
		a.matchedQueueKV++
		dp := a.getSGLangDP(labels)
		if val > dp.running {
			dp.running = val
		}
	case slotSGLangQueue:
		a.matchedQueueKV++
		dp := a.getSGLangDP(labels)
		if val > dp.queue {
			dp.queue = val
		}
	case slotSGLangPreallocQueue:
		a.matchedQueueKV++
		dp := a.getSGLangDP(labels)
		if val > dp.prealloc {
			dp.prealloc = val
		}
	case slotSGLangTokenUsage:
		a.matchedQueueKV++
		clamped := clamp01(val)
		if !a.sglangHasKV || clamped > a.sglangMaxKV {
			a.sglangMaxKV = clamped
			a.sglangHasKV = true
		}
	case slotSGLangCachedTokens:
		dp := a.getSGLangDP(labels)
		dp.hasCachedTokens = true
		if dp.cachedByRankSource == nil {
			dp.cachedByRankSource = make(map[sglangRankSourceKey]float64, 4)
		}
		dpRank := labels.dpRank
		if dpRank == "" {
			dpRank = "0"
		}
		rsk := sglangRankSourceKey{
			modelName:   labels.modelName,
			dpRank:      dpRank,
			tpRank:      labels.tpRank,
			ppRank:      labels.ppRank,
			cacheSource: labels.cacheSource,
		}
		if prev, exists := dp.cachedByRankSource[rsk]; !exists || val > prev {
			dp.cachedByRankSource[rsk] = val
		}
	case slotSGLangPromptTokens:
		dp := a.getSGLangDP(labels)
		if !dp.hasPrompt || val > dp.promptTokens {
			dp.promptTokens = val
			dp.hasPrompt = true
		}
	case slotSGLangCacheHitRate:
		dp := a.getSGLangDP(labels)
		clamped := clamp01(val)
		if !dp.hasHitRate || clamped > dp.hitRate {
			dp.hitRate = clamped
			dp.hasHitRate = true
		}

	// vLLM / vLLM-Neuron: group by (model_name, engine).
	case slotVLLMRunning:
		a.matchedQueueKV++
		eng := a.getVLLMEngine(labels)
		if val > eng.running {
			eng.running = val
		}
	case slotVLLMWaiting:
		a.matchedQueueKV++
		eng := a.getVLLMEngine(labels)
		if val > eng.waiting {
			eng.waiting = val
		}
	case slotVLLMSwapped:
		a.matchedQueueKV++
		eng := a.getVLLMEngine(labels)
		if val > eng.swapped {
			eng.swapped = val
		}
	case slotVLLMKVUsagePrimary:
		a.matchedQueueKV++
		// TRAP-11: vllm:kv_cache_usage_perc is already [0.0, 1.0] ratio (NEVER divide by 100).
		eng := a.getVLLMEngine(labels)
		clamped := clamp01(val)
		if !eng.hasKVPrimary || clamped > eng.kvPrimary {
			eng.kvPrimary = clamped
			eng.hasKVPrimary = true
		}
	case slotVLLMKVUsageFallback:
		a.matchedQueueKV++
		// TRAP-11: vllm:gpu_cache_usage_perc (V0) is also [0.0, 1.0] ratio.
		eng := a.getVLLMEngine(labels)
		clamped := clamp01(val)
		if !eng.hasKVFallback || clamped > eng.kvFallback {
			eng.kvFallback = clamped
			eng.hasKVFallback = true
		}
	case slotVLLMCacheHitsTotal:
		eng := a.getVLLMEngine(labels)
		if !eng.hasHitsTotal || val > eng.hitsTotal {
			eng.hitsTotal = val
			eng.hasHitsTotal = true
		}
	case slotVLLMCacheHitsBare:
		eng := a.getVLLMEngine(labels)
		if !eng.hasHitsBare || val > eng.hitsBare {
			eng.hitsBare = val
			eng.hasHitsBare = true
		}
	case slotVLLMCacheQueriesTotal:
		eng := a.getVLLMEngine(labels)
		if !eng.hasQueriesTotal || val > eng.queriesTotal {
			eng.queriesTotal = val
			eng.hasQueriesTotal = true
		}
	case slotVLLMCacheQueriesBare:
		eng := a.getVLLMEngine(labels)
		if !eng.hasQueriesBare || val > eng.queriesBare {
			eng.queriesBare = val
			eng.hasQueriesBare = true
		}
	case slotVLLMCacheHitRateGauge:
		eng := a.getVLLMEngine(labels)
		clamped := clamp01(val)
		if !eng.hasHitRateGauge || clamped > eng.hitRateGauge {
			eng.hitRateGauge = clamped
			eng.hasHitRateGauge = true
		}
	case slotVLLMNeuronDiag:
		// Validated diagnostic counter/histogram from vllm-neuron.

	// NKI Gateway primary metrics.
	case slotNKIRunning:
		a.matchedQueueKV++
		a.nki.running += val
		a.nki.hasRunning = true
	case slotNKIWaiting:
		a.matchedQueueKV++
		a.nki.waiting += val
		a.nki.hasWaiting = true
	case slotNKIKVUsage:
		a.matchedQueueKV++
		clamped := clamp01(val / a.kvScale)
		if !a.nki.hasKVUsage || clamped > a.nki.kvUsage {
			a.nki.kvUsage = clamped
			a.nki.hasKVUsage = true
		}
	case slotNKICacheHitRate:
		a.nki.hitRateSum += clamp01(val)
		a.nki.hitRateCount++

	// llama.cpp server metrics.
	case slotLlamaCppRunning:
		a.matchedQueueKV++
		a.llamacpp.running += val
		a.llamacpp.hasRunning = true
	case slotLlamaCppDeferred:
		a.matchedQueueKV++
		a.llamacpp.deferred += val
		a.llamacpp.hasWait = true
	case slotLlamaCppKVUsage:
		a.matchedQueueKV++
		clamped := clamp01(val / a.kvScale)
		if !a.llamacpp.hasKVUsage || clamped > a.llamacpp.kvUsage {
			a.llamacpp.kvUsage = clamped
			a.llamacpp.hasKVUsage = true
		}
	case slotLlamaCppBusySlotsPerDecode:
		a.matchedQueueKV++
		a.llamacpp.busySlotsPerDec += val
		a.llamacpp.hasBusySlots = true

	// Generic adapter metrics.
	case slotGenericRunning:
		a.matchedQueueKV++
		a.generic.running += val
	case slotGenericWaiting:
		a.matchedQueueKV++
		a.generic.waiting += val
	case slotGenericQueue:
		a.matchedQueueKV++
		a.generic.queue += val
	case slotGenericKVUsage:
		a.matchedQueueKV++
		clamped := clamp01(val / a.kvScale)
		if !a.generic.hasKVUsage || clamped > a.generic.kvUsage {
			a.generic.kvUsage = clamped
			a.generic.hasKVUsage = true
		}
	case slotGenericCacheHitRate:
		a.generic.hitRateSum += clamp01(val)
		a.generic.hitRateCount++
	}
}

func (a *streamAggregator) finalize(snap *SliceMetricsSnapshot, meta *parseMeta) {
	snap.MatchedSeries = a.matchedQueueKV
	switch a.adapter {
	case planner.AdapterSGLang:
		a.finalizeSGLang(snap, meta)
	case planner.AdapterVLLM, planner.AdapterVLLMNeuron:
		a.finalizeVLLM(snap, meta)
	case planner.AdapterNKIGateway:
		a.finalizeNKIGateway(snap, meta)
	case planner.AdapterLlamaCpp:
		a.finalizeLlamaCpp(snap)
	case planner.AdapterGeneric:
		a.finalizeGeneric(snap, meta)
	}
}

func (a *streamAggregator) finalizeSGLang(snap *SliceMetricsSnapshot, meta *parseMeta) {
	var (
		runningSum   float64
		waitingSum   float64
		hitsSum      float64
		queriesSum   float64
		hasHits      bool
		hasQueries   bool
		hitRateSum   float64
		hitRateCount int
	)

	for _, dp := range a.sglangDPs {
		runningSum += dp.running
		waitingSum += dp.queue + dp.prealloc
		if dp.hasCachedTokens {
			byRank := make(map[sglangRankKey]float64, len(dp.cachedByRankSource))
			for rsk, v := range dp.cachedByRankSource {
				rk := sglangRankKey{
					modelName: rsk.modelName,
					dpRank:    rsk.dpRank,
					tpRank:    rsk.tpRank,
					ppRank:    rsk.ppRank,
				}
				byRank[rk] += v
			}
			var maxRankCached float64
			for _, v := range byRank {
				if v > maxRankCached {
					maxRankCached = v
				}
			}
			hitsSum += maxRankCached
			hasHits = true
		}
		if dp.hasPrompt {
			queriesSum += dp.promptTokens
			hasQueries = true
		}
		if dp.hasHitRate {
			hitRateSum += dp.hitRate
			hitRateCount++
		}
	}

	snap.ScrapedRunning = runningSum
	snap.ScrapedWaiting = waitingSum
	if a.sglangHasKV {
		snap.KVUsage = a.sglangMaxKV
		snap.HasKVUsage = true
	}
	if hasHits {
		snap.PrefixCacheHits = hitsSum
	}
	if hasQueries {
		snap.PrefixCacheQuery = queriesSum
	}
	if hasHits && hasQueries {
		meta.hasCacheCounters = true
	}
	if hitRateCount > 0 {
		meta.hasHitRateGauge = true
		meta.hitRateGauge = clamp01(hitRateSum / float64(hitRateCount))
	}

	if meta.hasCacheCounters && snap.PrefixCacheQuery > 0 {
		snap.CacheHitRate = clamp01(snap.PrefixCacheHits / snap.PrefixCacheQuery)
	} else if meta.hasHitRateGauge {
		snap.CacheHitRate = meta.hitRateGauge
	}
}

func (a *streamAggregator) finalizeVLLM(snap *SliceMetricsSnapshot, meta *parseMeta) {
	var (
		runningSum   float64
		waitingSum   float64
		maxKV        float64
		hasKV        bool
		hitsSum      float64
		queriesSum   float64
		hasHits      bool
		hasQueries   bool
		hitRateSum   float64
		hitRateCount int
	)

	for _, eng := range a.vllmEngines {
		runningSum += eng.running
		waitingSum += eng.waiting + eng.swapped

		switch {
		case eng.hasKVPrimary:
			if !hasKV || eng.kvPrimary > maxKV {
				maxKV = eng.kvPrimary
				hasKV = true
			}
		case eng.hasKVFallback:
			if !hasKV || eng.kvFallback > maxKV {
				maxKV = eng.kvFallback
				hasKV = true
			}
		}

		if eng.hasHitsTotal {
			hitsSum += eng.hitsTotal
			hasHits = true
		} else if eng.hasHitsBare {
			hitsSum += eng.hitsBare
			hasHits = true
		}

		if eng.hasQueriesTotal {
			queriesSum += eng.queriesTotal
			hasQueries = true
		} else if eng.hasQueriesBare {
			queriesSum += eng.queriesBare
			hasQueries = true
		}

		if eng.hasHitRateGauge {
			hitRateSum += eng.hitRateGauge
			hitRateCount++
		}
	}

	snap.ScrapedRunning = runningSum
	snap.ScrapedWaiting = waitingSum
	if hasKV {
		snap.KVUsage = maxKV
		snap.HasKVUsage = true
	}
	if hasHits {
		snap.PrefixCacheHits = hitsSum
	}
	if hasQueries {
		snap.PrefixCacheQuery = queriesSum
	}
	if hasHits && hasQueries {
		meta.hasCacheCounters = true
	}
	if hitRateCount > 0 {
		meta.hasHitRateGauge = true
		meta.hitRateGauge = clamp01(hitRateSum / float64(hitRateCount))
	}

	if meta.hasCacheCounters && snap.PrefixCacheQuery > 0 {
		snap.CacheHitRate = clamp01(snap.PrefixCacheHits / snap.PrefixCacheQuery)
	} else if meta.hasHitRateGauge {
		snap.CacheHitRate = meta.hitRateGauge
	}
}

func (a *streamAggregator) finalizeNKIGateway(snap *SliceMetricsSnapshot, meta *parseMeta) {
	// Populate fallback vLLM metrics first if any were emitted.
	if len(a.vllmEngines) > 0 {
		a.finalizeVLLM(snap, meta)
	}

	// Primary nki_box_* metrics override fallback vLLM values when present.
	if a.nki.hasRunning {
		snap.ScrapedRunning = a.nki.running
	}
	if a.nki.hasWaiting {
		snap.ScrapedWaiting = a.nki.waiting
	}
	if a.nki.hasKVUsage {
		snap.KVUsage = a.nki.kvUsage
		snap.HasKVUsage = true
	}
	if a.nki.hitRateCount > 0 {
		rate := clamp01(a.nki.hitRateSum / float64(a.nki.hitRateCount))
		meta.hasHitRateGauge = true
		meta.hitRateGauge = rate
		if !meta.hasCacheCounters || snap.PrefixCacheQuery == 0 {
			snap.CacheHitRate = rate
		}
	}
}

func (a *streamAggregator) finalizeLlamaCpp(snap *SliceMetricsSnapshot) {
	switch {
	case a.llamacpp.hasRunning:
		snap.ScrapedRunning = a.llamacpp.running
	case a.llamacpp.hasBusySlots:
		snap.ScrapedRunning = a.llamacpp.busySlotsPerDec
	}
	if a.llamacpp.hasWait {
		snap.ScrapedWaiting = a.llamacpp.deferred
	}
	if a.llamacpp.hasKVUsage {
		snap.KVUsage = a.llamacpp.kvUsage
		snap.HasKVUsage = true
	}
}

func (a *streamAggregator) finalizeGeneric(snap *SliceMetricsSnapshot, meta *parseMeta) {
	snap.ScrapedRunning = a.generic.running
	snap.ScrapedWaiting = a.generic.waiting + a.generic.queue
	if a.generic.hasKVUsage {
		snap.KVUsage = a.generic.kvUsage
		snap.HasKVUsage = true
	}
	if a.generic.hitRateCount > 0 {
		rate := clamp01(a.generic.hitRateSum / float64(a.generic.hitRateCount))
		meta.hasHitRateGauge = true
		meta.hitRateGauge = rate
		snap.CacheHitRate = rate
	}
}

// parseLabelBlock parses `{k="v", ...}` starting at line[0] == '{'.
// When capture is false, it validates syntax with zero heap allocations.
func parseLabelBlock(line []byte, capture bool) (parsedLabels, int, bool) {
	var labels parsedLabels
	n := len(line)
	if n == 0 || line[0] != '{' {
		return labels, 0, false
	}

	pos := 1
	for {
		pos = skipSpaceTab(line, pos)
		if pos >= n {
			return labels, pos, false
		}
		if line[pos] == '}' {
			return labels, pos + 1, true
		}

		// Parse label key: [a-zA-Z_][a-zA-Z0-9_]*
		if !isLabelNameStart(line[pos]) {
			return labels, pos, false
		}
		keyStart := pos
		pos++
		for pos < n && isLabelNameChar(line[pos]) {
			pos++
		}
		keyBytes := line[keyStart:pos]

		pos = skipSpaceTab(line, pos)
		if pos >= n || line[pos] != '=' {
			return labels, pos, false
		}
		pos++

		pos = skipSpaceTab(line, pos)
		if pos >= n || line[pos] != '"' {
			return labels, pos, false
		}

		wantKey := capture && isTrackedLabel(keyBytes)
		val, nextPos, ok := parseQuotedLabelValue(line, pos, wantKey)
		if !ok {
			return labels, nextPos, false
		}
		pos = nextPos

		if wantKey {
			assignTrackedLabel(&labels, keyBytes, val)
		}

		pos = skipSpaceTab(line, pos)
		if pos >= n {
			return labels, pos, false
		}
		if line[pos] == ',' {
			pos++
			continue
		}
		if line[pos] == '}' {
			return labels, pos + 1, true
		}
		return labels, pos, false
	}
}

func isTrackedLabel(key []byte) bool {
	switch string(key) {
	case "model_name", "dp_rank", "tp_rank", "pp_rank", "cache_source", "engine":
		return true
	default:
		return false
	}
}

func assignTrackedLabel(labels *parsedLabels, key []byte, val string) {
	switch string(key) {
	case "model_name":
		labels.modelName = val
		labels.hasModelName = true
	case "dp_rank":
		labels.dpRank = val
	case "tp_rank":
		labels.tpRank = val
	case "pp_rank":
		labels.ppRank = val
	case "cache_source":
		labels.cacheSource = val
	case "engine":
		labels.engine = val
	}
}

// parseQuotedLabelValue parses a Prometheus double-quoted label value starting at line[pos] == '"',
// supporting \\, \n, and \" escapes and rejecting unclosed quotes or invalid escapes.
func parseQuotedLabelValue(line []byte, pos int, capture bool) (string, int, bool) {
	n := len(line)
	if pos >= n || line[pos] != '"' {
		return "", pos, false
	}
	pos++ // skip opening '"'
	start := pos

	hasEscape := false
	for i := pos; i < n; i++ {
		c := line[i]
		if c == '"' {
			if !capture {
				return "", i + 1, true
			}
			if !hasEscape {
				return string(line[start:i]), i + 1, true
			}
			// Decode escapes into a stack-backed buffer.
			var scratch [256]byte
			buf := scratch[:0]
			for j := start; j < i; j++ {
				if line[j] == '\\' {
					j++
					switch line[j] {
					case '\\':
						buf = append(buf, '\\')
					case 'n':
						buf = append(buf, '\n')
					case '"':
						buf = append(buf, '"')
					default:
						return "", j, false
					}
					continue
				}
				buf = append(buf, line[j])
			}
			return string(buf), i + 1, true
		}
		if c == '\\' {
			hasEscape = true
			i++
			if i >= n {
				return "", i, false
			}
			switch line[i] {
			case '\\', 'n', '"':
				// Valid Prometheus escape sequence.
			default:
				return "", i, false
			}
		}
	}

	return "", n, false
}

func trimASCIIWhitespace(b []byte) []byte {
	start := 0
	for start < len(b) && isASCIIWhitespace(b[start]) {
		start++
	}
	end := len(b)
	for end > start && isASCIIWhitespace(b[end-1]) {
		end--
	}
	return b[start:end]
}

func trimLeadingSpaceTab(b []byte) []byte {
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t') {
		i++
	}
	return b[i:]
}

func skipSpaceTab(b []byte, pos int) int {
	for pos < len(b) && (b[pos] == ' ' || b[pos] == '\t') {
		pos++
	}
	return pos
}

func isASCIIWhitespace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n'
}

func isMetricNameStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == ':'
}

func isMetricNameChar(c byte) bool {
	return isMetricNameStart(c) || (c >= '0' && c <= '9')
}

func isLabelNameStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isLabelNameChar(c byte) bool {
	return isLabelNameStart(c) || (c >= '0' && c <= '9')
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v <= 0 {
		return 0
	}
	if math.IsInf(v, 1) || v >= 1 {
		return 1
	}
	return v
}
