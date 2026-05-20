package bootstrap

import (
	"math/rand"
	"sort"

	"evaltool/internal/data"
	"evaltool/internal/metrics"
)

type ConfidenceInterval struct {
	Lower float64
	Upper float64
}

type BootstrapResult struct {
	AccuracyCI        ConfidenceInterval
	PrecisionMacroCI  ConfidenceInterval
	RecallMacroCI     ConfidenceInterval
	F1MacroCI         ConfidenceInterval
	MAECI             ConfidenceInterval
	MSECI             ConfidenceInterval
	R2CI              ConfidenceInterval
}

func ComputeBootstrap(samples []data.Sample, nIterations int, isClassification bool) BootstrapResult {
	if nIterations <= 0 {
		nIterations = 1000
	}

	n := len(samples)
	rng := rand.New(rand.NewSource(42))

	var accuracyVals, precisionVals, recallVals, f1Vals []float64
	var maeVals, mseVals, r2Vals []float64

	boot := make([]data.Sample, n)

	for iter := 0; iter < nIterations; iter++ {
		for i := 0; i < n; i++ {
			idx := rng.Intn(n)
			boot[i] = samples[idx]
		}

		if isClassification {
			cm := metrics.ComputeClassification(boot)
			accuracyVals = append(accuracyVals, cm.Accuracy)
			precisionVals = append(precisionVals, cm.PrecisionMacro)
			recallVals = append(recallVals, cm.RecallMacro)
			f1Vals = append(f1Vals, cm.F1Macro)
		} else {
			rm := metrics.ComputeRegression(boot)
			maeVals = append(maeVals, rm.MAE)
			mseVals = append(mseVals, rm.MSE)
			r2Vals = append(r2Vals, rm.R2)
		}
	}

	result := BootstrapResult{}

	if isClassification {
		result.AccuracyCI = ci(accuracyVals)
		result.PrecisionMacroCI = ci(precisionVals)
		result.RecallMacroCI = ci(recallVals)
		result.F1MacroCI = ci(f1Vals)
	} else {
		result.MAECI = ci(maeVals)
		result.MSECI = ci(mseVals)
		result.R2CI = ci(r2Vals)
	}

	return result
}

func ci(vals []float64) ConfidenceInterval {
	if len(vals) == 0 {
		return ConfidenceInterval{}
	}
	sorted := make([]float64, len(vals))
	copy(sorted, vals)
	sort.Float64s(sorted)

	lo := int(0.025 * float64(len(sorted)))
	hi := int(0.975 * float64(len(sorted)))
	if lo < 0 {
		lo = 0
	}
	if hi >= len(sorted) {
		hi = len(sorted) - 1
	}
	return ConfidenceInterval{
		Lower: sorted[lo],
		Upper: sorted[hi],
	}
}
