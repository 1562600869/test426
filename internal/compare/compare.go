package compare

import (
	"math"

	"evaltool/internal/data"
	"evaltool/internal/metrics"
)

type CompareResult struct {
	ModelAInfo       ModelInfo
	ModelBInfo       ModelInfo
	MetricDiffs      map[string]float64
	McNemarPValue    float64
	McNemarChi2      float64
}

type ModelInfo struct {
	Name              string
	Accuracy          float64
	PrecisionMacro    float64
	RecallMacro       float64
	F1Macro           float64
	MAE               float64
	MSE               float64
	R2                float64
}

func CompareModels(samplesA, samplesB []data.Sample, nameA, nameB string) CompareResult {
	result := CompareResult{
		MetricDiffs: make(map[string]float64),
	}

	isClsA := allIntLabels(samplesA)
	isClsB := allIntLabels(samplesB)

	if isClsA {
		cmA := metrics.ComputeClassification(samplesA)
		result.ModelAInfo = ModelInfo{
			Name:           nameA,
			Accuracy:       cmA.Accuracy,
			PrecisionMacro: cmA.PrecisionMacro,
			RecallMacro:    cmA.RecallMacro,
			F1Macro:        cmA.F1Macro,
		}
	} else {
		rmA := metrics.ComputeRegression(samplesA)
		result.ModelAInfo = ModelInfo{
			Name: nameA,
			MAE:  rmA.MAE,
			MSE:  rmA.MSE,
			R2:   rmA.R2,
		}
	}

	if isClsB {
		cmB := metrics.ComputeClassification(samplesB)
		result.ModelBInfo = ModelInfo{
			Name:           nameB,
			Accuracy:       cmB.Accuracy,
			PrecisionMacro: cmB.PrecisionMacro,
			RecallMacro:    cmB.RecallMacro,
			F1Macro:        cmB.F1Macro,
		}
	} else {
		rmB := metrics.ComputeRegression(samplesB)
		result.ModelBInfo = ModelInfo{
			Name: nameB,
			MAE:  rmB.MAE,
			MSE:  rmB.MSE,
			R2:   rmB.R2,
		}
	}

	result.MetricDiffs["Accuracy"] = result.ModelBInfo.Accuracy - result.ModelAInfo.Accuracy
	result.MetricDiffs["PrecisionMacro"] = result.ModelBInfo.PrecisionMacro - result.ModelAInfo.PrecisionMacro
	result.MetricDiffs["RecallMacro"] = result.ModelBInfo.RecallMacro - result.ModelAInfo.RecallMacro
	result.MetricDiffs["F1Macro"] = result.ModelBInfo.F1Macro - result.ModelAInfo.F1Macro
	result.MetricDiffs["MAE"] = result.ModelBInfo.MAE - result.ModelAInfo.MAE
	result.MetricDiffs["MSE"] = result.ModelBInfo.MSE - result.ModelAInfo.MSE
	result.MetricDiffs["R2"] = result.ModelBInfo.R2 - result.ModelAInfo.R2

	if isClsA && isClsB {
		b, c := mcnemarCounts(samplesA, samplesB)
		result.McNemarChi2, result.McNemarPValue = mcnemarTest(b, c)
	}

	return result
}

func allIntLabels(samples []data.Sample) bool {
	for _, s := range samples {
		if s.Label != float64(int(s.Label)) || s.Prediction != float64(int(s.Prediction)) {
			return false
		}
	}
	return true
}

func mcnemarCounts(a, b []data.Sample) (int, int) {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var bCount, cCount int
	for i := 0; i < n; i++ {
		correctA := a[i].LabelInt() == a[i].PredictionInt()
		correctB := b[i].LabelInt() == b[i].PredictionInt()
		if !correctA && correctB {
			bCount++
		} else if correctA && !correctB {
			cCount++
		}
	}
	return bCount, cCount
}

func mcnemarTest(b, c int) (float64, float64) {
	denom := float64(b + c)
	if denom == 0 {
		return 0, 1.0
	}
	diff := float64(b - c)
	if diff < 0 {
		diff = -diff
	}
	chi2 := (diff - 1) * (diff - 1) / denom
	if chi2 < 0 {
		chi2 = 0
	}
	p := math.Erfc(math.Sqrt(chi2 / 2))
	if p > 1 {
		p = 1
	}
	return chi2, p
}
