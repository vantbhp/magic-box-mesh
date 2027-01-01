// SPDX-License-Identifier: Apache-2.0

package planner

import (
	"math"
	"strings"
)

func makeNVIDIAMIGProfiles(
	g1Name, g1TwoXName, g2Name, g3Name, g4Name, g7Name string,
	g1GiB, fullGiB float64,
) map[string]MIGProfileSpec {
	g2GiB := math.Round(g1GiB*2.0*100.0) / 100.0
	g4GiB := math.Round(fullGiB*0.5*100.0) / 100.0
	return map[string]MIGProfileSpec{
		g1Name:     {Name: g1Name, ComputeSlices: 1, MemorySlices: 1, UsableHBMGiB: g1GiB},
		g1TwoXName: {Name: g1TwoXName, ComputeSlices: 1, MemorySlices: 2, UsableHBMGiB: g2GiB},
		g2Name:     {Name: g2Name, ComputeSlices: 2, MemorySlices: 2, UsableHBMGiB: g2GiB},
		g3Name:     {Name: g3Name, ComputeSlices: 3, MemorySlices: 4, UsableHBMGiB: g4GiB},
		g4Name:     {Name: g4Name, ComputeSlices: 4, MemorySlices: 4, UsableHBMGiB: g4GiB},
		g7Name:     {Name: g7Name, ComputeSlices: 7, MemorySlices: 8, UsableHBMGiB: fullGiB},
	}
}

var hardwareCatalog = map[string]HardwareProfile{
	// NVIDIA Hopper & Blackwell (verified against cuda-magic-box/src/cuda_box/hardware/profiles.py)
	"H100_SXM": {
		SKU:                  "H100_SXM",
		Vendor:               VendorNVIDIA,
		Hypervisor:           HypervisorCUDA,
		Arch:                 "sm_90a",
		HBMGiBPerAccelerator: 79.65,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"nvidia_exclusive", "nvidia_mig", "nvidia_mps", "nvidia_mps_on_mig", "nvidia_static_colocated"},
		SupportedInterconnects: []string{
			"nvswitch_4", "local_pcie", "infiniband_ndr", "roce_v2",
		},
		PatchKillSwitchEnv: "CUDA_BOX_USE_PATCH",
		MIGProfiles: makeNVIDIAMIGProfiles(
			"1g.10gb", "1g.20gb", "2g.20gb", "3g.40gb", "4g.40gb", "7g.80gb",
			9.50, 79.65,
		),
	},
	"H100_NVL": {
		SKU:                  "H100_NVL",
		Vendor:               VendorNVIDIA,
		Hypervisor:           HypervisorCUDA,
		Arch:                 "sm_90a",
		HBMGiBPerAccelerator: 93.58,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"nvidia_exclusive", "nvidia_mig", "nvidia_mps", "nvidia_mps_on_mig", "nvidia_static_colocated"},
		SupportedInterconnects: []string{
			"nvlink_bridge_pair", "local_pcie", "infiniband_ndr", "roce_v2",
		},
		PatchKillSwitchEnv: "CUDA_BOX_USE_PATCH",
		NVLinkBridgePairs:  [][2]int{{0, 1}, {2, 3}, {4, 5}, {6, 7}},
		MIGProfiles: makeNVIDIAMIGProfiles(
			"1g.12gb", "1g.24gb", "2g.24gb", "3g.47gb", "4g.47gb", "7g.94gb",
			11.20, 93.58,
		),
	},
	"H200_SXM": {
		SKU:                  "H200_SXM",
		Vendor:               VendorNVIDIA,
		Hypervisor:           HypervisorCUDA,
		Arch:                 "sm_90a",
		HBMGiBPerAccelerator: 140.40,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"nvidia_exclusive", "nvidia_mig", "nvidia_mps", "nvidia_mps_on_mig", "nvidia_static_colocated"},
		SupportedInterconnects: []string{
			"nvswitch_4", "local_pcie", "infiniband_ndr", "roce_v2",
		},
		PatchKillSwitchEnv: "CUDA_BOX_USE_PATCH",
		MIGProfiles: makeNVIDIAMIGProfiles(
			"1g.18gb", "1g.35gb", "2g.35gb", "3g.71gb", "4g.71gb", "7g.141gb",
			16.90, 140.40,
		),
	},
	"B200_SXM": {
		SKU:                  "B200_SXM",
		Vendor:               VendorNVIDIA,
		Hypervisor:           HypervisorCUDA,
		Arch:                 "sm_100a",
		HBMGiBPerAccelerator: 179.06,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          true,
		NativeMXFP4:          true,
		NativeMXFP8:          true,
		SupportedSliceKinds:  []string{"nvidia_exclusive", "nvidia_mig", "nvidia_mps", "nvidia_mps_on_mig", "nvidia_static_colocated"},
		SupportedInterconnects: []string{
			"nvswitch_5", "local_pcie", "infiniband_ndr", "roce_v2",
		},
		PatchKillSwitchEnv: "CUDA_BOX_USE_PATCH",
		MIGProfiles: makeNVIDIAMIGProfiles(
			"1g.23gb", "1g.45gb", "2g.45gb", "3g.90gb", "4g.90gb", "7g.180gb",
			21.70, 179.06,
		),
	},
	"B300_SXM": {
		SKU:                  "B300_SXM",
		Vendor:               VendorNVIDIA,
		Hypervisor:           HypervisorCUDA,
		Arch:                 "sm_103a",
		HBMGiBPerAccelerator: 268.59,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          true,
		NativeMXFP4:          true,
		NativeMXFP8:          true,
		SupportedSliceKinds:  []string{"nvidia_exclusive", "nvidia_mig", "nvidia_mps", "nvidia_mps_on_mig", "nvidia_static_colocated"},
		SupportedInterconnects: []string{
			"nvswitch_5", "local_pcie", "infiniband_ndr", "roce_v2",
		},
		PatchKillSwitchEnv: "CUDA_BOX_USE_PATCH",
		MIGProfiles: makeNVIDIAMIGProfiles(
			"1g.34gb", "1g.67gb", "2g.67gb", "3g.135gb", "4g.135gb", "7g.269gb",
			32.80, 268.59,
		),
	},

	// AMD Instinct CDNA3 & CDNA4 (verified against rocm-magic-box/src/rocm_box/hardware/profiles.py)
	"MI300X": {
		SKU:                  "MI300X",
		Vendor:               VendorAMD,
		Hypervisor:           HypervisorROCm,
		Arch:                 "gfx942",
		HBMGiBPerAccelerator: 192.0,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8FNUZ,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"amd_spx", "amd_dpx", "amd_qpx", "amd_cpx"},
		SupportedMemModes:    []string{"NPS1", "NPS4"},
		SupportedInterconnects: []string{
			"xgmi_k4", "xgmi_full_8", "local_pcie", "roce_v2", "infiniband_ndr",
		},
		PatchKillSwitchEnv: "ROCM_BOX_USE_PATCH",
	},
	"MI325X": {
		SKU:                  "MI325X",
		Vendor:               VendorAMD,
		Hypervisor:           HypervisorROCm,
		Arch:                 "gfx942",
		HBMGiBPerAccelerator: 256.0,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8FNUZ,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"amd_spx", "amd_dpx", "amd_qpx", "amd_cpx"},
		SupportedMemModes:    []string{"NPS1", "NPS4"},
		SupportedInterconnects: []string{
			"xgmi_k4", "xgmi_full_8", "local_pcie", "roce_v2", "infiniband_ndr",
		},
		PatchKillSwitchEnv: "ROCM_BOX_USE_PATCH",
	},
	"MI350X": {
		SKU:                  "MI350X",
		Vendor:               VendorAMD,
		Hypervisor:           HypervisorROCm,
		Arch:                 "gfx950",
		HBMGiBPerAccelerator: 288.0,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8OCP,
		NativeNVFP4:          false,
		NativeMXFP4:          true,
		NativeMXFP8:          true,
		SupportedSliceKinds:  []string{"amd_spx", "amd_dpx", "amd_qpx", "amd_cpx"},
		SupportedMemModes:    []string{"NPS1", "NPS2", "NPS4"},
		SupportedInterconnects: []string{
			"xgmi_k4", "xgmi_full_8", "local_pcie", "roce_v2", "infiniband_ndr",
		},
		PatchKillSwitchEnv: "ROCM_BOX_USE_PATCH",
	},
	"MI355X": {
		SKU:                  "MI355X",
		Vendor:               VendorAMD,
		Hypervisor:           HypervisorROCm,
		Arch:                 "gfx950",
		HBMGiBPerAccelerator: 288.0,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8OCP,
		NativeNVFP4:          false,
		NativeMXFP4:          true,
		NativeMXFP8:          true,
		SupportedSliceKinds:  []string{"amd_spx", "amd_dpx", "amd_qpx", "amd_cpx"},
		SupportedMemModes:    []string{"NPS1", "NPS2", "NPS4"},
		SupportedInterconnects: []string{
			"xgmi_k4", "xgmi_full_8", "local_pcie", "roce_v2", "infiniband_ndr",
		},
		PatchKillSwitchEnv: "ROCM_BOX_USE_PATCH",
	},

	// AWS Trainium (verified against nki-magic-box/configs/hardware/{trn1_2xlarge,trn2_48xlarge,trn3_profile}.yaml)
	"trn1.2xlarge": {
		SKU:                  "trn1.2xlarge",
		Vendor:               VendorAWSNeuron,
		Hypervisor:           HypervisorNKI,
		Arch:                 "trn1_ncv2",
		HBMGiBPerAccelerator: 32.0,
		NativeFP8:            false,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"aws_trn1_lnc", "aws_trn2_lnc"},
		SupportedInterconnects: []string{
			"local_pcie", "efa_v2",
		},
		PatchKillSwitchEnv:   "NKI_KERNEL_POLICY",
		PhysicalCoresPerChip: 2,
		DefaultLNC:           1,
		SupportedLNCs:        []int{1},
	},
	"trn2.48xlarge": {
		SKU:                  "trn2.48xlarge",
		Vendor:               VendorAWSNeuron,
		Hypervisor:           HypervisorNKI,
		Arch:                 "trn2_ncv3",
		HBMGiBPerAccelerator: 96.0,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          false,
		NativeMXFP4:          false,
		NativeMXFP8:          false,
		SupportedSliceKinds:  []string{"aws_trn2_lnc"},
		SupportedInterconnects: []string{
			"neuronlink_v3_torus_4x4", "efa_v2", "local_pcie",
		},
		PatchKillSwitchEnv:   "NKI_KERNEL_POLICY",
		PhysicalCoresPerChip: 8,
		DefaultLNC:           2,
		SupportedLNCs:        []int{1, 2},
	},
	"trn3.48xlarge": {
		SKU:                  "trn3.48xlarge",
		Vendor:               VendorAWSNeuron,
		Hypervisor:           HypervisorNKI,
		Arch:                 "trn3_ncv4",
		HBMGiBPerAccelerator: 128.0,
		NativeFP8:            true,
		NativeFP8Format:      QuantFP8E4M3,
		NativeNVFP4:          false,
		NativeMXFP4:          true,
		NativeMXFP8:          true,
		SupportedSliceKinds:  []string{"aws_trn2_lnc", "aws_trn3_lnc"},
		SupportedInterconnects: []string{
			"neuronlink_v4_torus_4x4", "neuronlink_v3_torus_4x4", "efa_v2", "local_pcie",
		},
		PatchKillSwitchEnv:   "NKI_KERNEL_POLICY",
		PhysicalCoresPerChip: 8,
		DefaultLNC:           2,
		SupportedLNCs:        []int{1, 2},
	},

	// Google Cloud TPU (tpu-magic-box)
	"tpu_v5p": {
		SKU:                    "tpu_v5p",
		Vendor:                 VendorGoogleTPU,
		Hypervisor:             HypervisorTPU,
		Arch:                   "tpu_v5p",
		HBMGiBPerAccelerator:   95.0,
		NativeFP8:              false,
		NativeNVFP4:            false,
		NativeMXFP4:            false,
		NativeMXFP8:            false,
		SupportedSliceKinds:    []string{"gcp_tpu_slice"},
		SupportedInterconnects: []string{"ici_torus"},
		PatchKillSwitchEnv:     "TPU_BOX_USE_PATCH",
	},
	"tpu_v6e": {
		SKU:                    "tpu_v6e",
		Vendor:                 VendorGoogleTPU,
		Hypervisor:             HypervisorTPU,
		Arch:                   "tpu_v6e",
		HBMGiBPerAccelerator:   32.0,
		NativeFP8:              true,
		NativeFP8Format:        QuantFP8E4M3,
		NativeNVFP4:            false,
		NativeMXFP4:            false,
		NativeMXFP8:            false,
		SupportedSliceKinds:    []string{"gcp_tpu_slice"},
		SupportedInterconnects: []string{"ici_torus"},
		PatchKillSwitchEnv:     "TPU_BOX_USE_PATCH",
	},
}

var skuAliases = map[string]string{
	"H100":          "H100_SXM",
	"H100_SXM":      "H100_SXM",
	"H100SXM":       "H100_SXM",
	"H100_NVL":      "H100_NVL",
	"H100NVL":       "H100_NVL",
	"H200":          "H200_SXM",
	"H200_SXM":      "H200_SXM",
	"H200SXM":       "H200_SXM",
	"B200":          "B200_SXM",
	"B200_SXM":      "B200_SXM",
	"B200SXM":       "B200_SXM",
	"B300":          "B300_SXM",
	"B300_SXM":      "B300_SXM",
	"B300SXM":       "B300_SXM",
	"MI300X":        "MI300X",
	"MI325X":        "MI325X",
	"MI350X":        "MI350X",
	"MI355X":        "MI355X",
	"TRN1":          "trn1.2xlarge",
	"TRN1.2XLARGE":  "trn1.2xlarge",
	"TRN1_2XLARGE":  "trn1.2xlarge",
	"TRN2":          "trn2.48xlarge",
	"TRN2.48XLARGE": "trn2.48xlarge",
	"TRN2_48XLARGE": "trn2.48xlarge",
	"TRN3":          "trn3.48xlarge",
	"TRN3.48XLARGE": "trn3.48xlarge",
	"TRN3_48XLARGE": "trn3.48xlarge",
	"TPU_V5P":       "tpu_v5p",
	"TPU_V6E":       "tpu_v6e",
}

// LookupHardwareProfile resolves a canonical SKU or recognized alias into its verified HardwareProfile.
func LookupHardwareProfile(sku string) (HardwareProfile, bool) {
	trimmed := strings.TrimSpace(sku)
	if trimmed == "" {
		return HardwareProfile{}, false
	}
	if prof, ok := hardwareCatalog[trimmed]; ok {
		return prof, true
	}
	norm := strings.ToUpper(strings.ReplaceAll(trimmed, "-", "_"))
	if canonical, ok := skuAliases[norm]; ok {
		prof, found := hardwareCatalog[canonical]
		return prof, found
	}
	return HardwareProfile{}, false
}
