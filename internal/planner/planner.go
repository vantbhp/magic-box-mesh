// SPDX-License-Identifier: Apache-2.0

package planner

import (
	"errors"
	"math"
	"sort"
)

// Plan validates cfg and computes a deterministic PlanReport summarizing per-node HBM
// utilization, logical model routing tables, invariant statuses, and guard violations.
func Plan(cfg *MeshConfig) (*PlanReport, error) {
	if cfg == nil {
		return nil, errors.New("planner: nil MeshConfig")
	}

	violations := Validate(cfg)

	invariants := make(map[string]string, len(allGuardCodes))
	for _, code := range allGuardCodes {
		invariants[code] = "PASS"
	}

	errCount := 0
	warnCount := 0
	hasDegraded := false
	for _, viol := range violations {
		switch viol.Severity {
		case SeverityError:
			errCount++
			invariants[viol.Code] = "FAIL"
		case SeverityWarn:
			warnCount++
			if invariants[viol.Code] != "FAIL" {
				invariants[viol.Code] = "WARN"
			}
			if viol.Code == GuardCode05 {
				hasDegraded = true
			}
		}
	}

	// Accumulate per-node slice counts and HBM allocations.
	nodeAllocHBM := make(map[string]float64, len(cfg.Nodes))
	nodeSliceCount := make(map[string]int, len(cfg.Nodes))
	poolByID := make(map[string]PoolConfig, len(cfg.Pools))
	totalSlices := 0

	for _, p := range cfg.Pools {
		poolByID[p.PoolID] = p
		for _, sl := range p.Slices {
			totalSlices++
			if sl.ResidencyPolicy != ResidencyWarmStandbyL1 && sl.ResidencyPolicy != ResidencyColdStandbyL2 {
				nodeAllocHBM[sl.NodeID] += sl.HBMBudgetGiB
			}
			nodeSliceCount[sl.NodeID]++
		}
	}

	sortedNodes := make([]NodeConfig, len(cfg.Nodes))
	copy(sortedNodes, cfg.Nodes)
	sort.Slice(sortedNodes, func(i, j int) bool {
		return sortedNodes[i].NodeID < sortedNodes[j].NodeID
	})

	nodeSummaries := make([]NodePlanSummary, 0, len(sortedNodes))
	totalMeshHBM := 0.0
	totalMeshAlloc := 0.0

	for _, n := range sortedNodes {
		totalHBM := round2(float64(n.DeviceCount) * n.HBMGiBPerDevice)
		allocHBM := round2(nodeAllocHBM[n.NodeID])
		utilPct := 0.0
		if totalHBM > 0 {
			utilPct = round2((allocHBM / totalHBM) * 100.0)
		}
		totalMeshHBM += totalHBM
		totalMeshAlloc += allocHBM

		var hourlyCopy *float64
		if n.Cost.HourlyUSD != nil {
			val := *n.Cost.HourlyUSD
			hourlyCopy = &val
		}

		nodeSummaries = append(nodeSummaries, NodePlanSummary{
			NodeID:          n.NodeID,
			Vendor:          n.Vendor,
			SKU:             n.SKU,
			Arch:            n.Arch,
			FabricDomainID:  n.FabricDomainID,
			TotalHBMGiB:     totalHBM,
			AllocatedHBMGiB: allocHBM,
			UtilizationPct:  utilPct,
			SliceCount:      nodeSliceCount[n.NodeID],
			CostTier:        n.Cost.CostTier,
			HourlyUSD:       hourlyCopy,
		})
	}

	// Track active canary models
	canaryModels := make(map[string]bool)
	if cfg.Canary.Enabled {
		for _, exp := range cfg.Canary.Experiments {
			if exp.Enabled == nil || *exp.Enabled {
				canaryModels[exp.ModelID] = true
			}
		}
	}

	sortedModels := make([]ModelConfig, len(cfg.Models))
	copy(sortedModels, cfg.Models)
	sort.Slice(sortedModels, func(i, j int) bool {
		return sortedModels[i].ModelID < sortedModels[j].ModelID
	})

	modelRoutes := make([]ModelRouteSummary, 0, len(sortedModels))
	for _, m := range sortedModels {
		orderedPools := make([]PoolConfig, 0, len(m.PoolIDs))
		for _, pid := range m.PoolIDs {
			if p, ok := poolByID[pid]; ok {
				orderedPools = append(orderedPools, p)
			}
		}
		sort.SliceStable(orderedPools, func(i, j int) bool {
			if orderedPools[i].Priority != orderedPools[j].Priority {
				return orderedPools[i].Priority < orderedPools[j].Priority
			}
			return orderedPools[i].PoolID < orderedPools[j].PoolID
		})

		orderedIDs := make([]string, 0, len(orderedPools))
		vendorSet := make(map[Vendor]bool)
		sliceCount := 0
		for _, p := range orderedPools {
			orderedIDs = append(orderedIDs, p.PoolID)
			vendorSet[p.Vendor] = true
			sliceCount += len(p.Slices)
		}

		vendors := make([]Vendor, 0, len(vendorSet))
		for ven := range vendorSet {
			vendors = append(vendors, ven)
		}
		sort.Slice(vendors, func(i, j int) bool { return vendors[i] < vendors[j] })

		modelRoutes = append(modelRoutes, ModelRouteSummary{
			ModelID:        m.ModelID,
			DefaultSLATier: m.DefaultSLATier,
			OrderedPoolIDs: orderedIDs,
			SliceCount:     sliceCount,
			Vendors:        vendors,
			HasCanary:      canaryModels[m.ModelID],
		})
	}

	return &PlanReport{
		MeshName:           cfg.Metadata.Name,
		ClusterID:          cfg.Metadata.ClusterID,
		Feasible:           errCount == 0,
		HasWarnings:        warnCount > 0,
		HasDegradedCompute: hasDegraded,
		NodeCount:          len(cfg.Nodes),
		FabricDomainCount:  len(cfg.FabricDomains),
		PoolCount:          len(cfg.Pools),
		SliceCount:         totalSlices,
		ModelCount:         len(cfg.Models),
		TotalHBMGiB:        round2(totalMeshHBM),
		AllocatedHBMGiB:    round2(totalMeshAlloc),
		Nodes:              nodeSummaries,
		ModelRoutes:        modelRoutes,
		Invariants:         invariants,
		Violations:         violations,
	}, nil
}

func round2(v float64) float64 {
	return math.Round(v*100.0) / 100.0
}
