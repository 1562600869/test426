package error_analysis

import (
	"sort"

	"evaltool/internal/data"
)

type HardSample struct {
	Index       int
	Label       int
	Prediction  int
	Probability float64
	Features    map[string]float64
}

type FeatureErrorGroup struct {
	Feature   string
	BinCenter float64
	Count     int
	ErrorRate float64
}

type ErrorAnalysisResult struct {
	HardestSamples   []HardSample
	FeatureErrorRates []FeatureErrorGroup
	TotalErrors       int
}

func AnalyzeErrors(samples []data.Sample, topK int) ErrorAnalysisResult {
	if topK <= 0 {
		topK = 10
	}

	var hard []HardSample
	for i, s := range samples {
		if s.LabelInt() != s.PredictionInt() {
			hard = append(hard, HardSample{
				Index:       i,
				Label:       s.LabelInt(),
				Prediction:  s.PredictionInt(),
				Probability: s.Probability,
				Features:    s.Features,
			})
		}
	}

	sort.Slice(hard, func(i, j int) bool {
		return hard[i].Probability > hard[j].Probability
	})

	if len(hard) > topK {
		hard = hard[:topK]
	}

	featureGroups := computeFeatureErrorRates(samples)

	return ErrorAnalysisResult{
		HardestSamples:    hard,
		FeatureErrorRates: featureGroups,
		TotalErrors:       func() int { c := 0; for _, s := range samples { if s.LabelInt() != s.PredictionInt() { c++ } }; return c }(),
	}
}

func computeFeatureErrorRates(samples []data.Sample) []FeatureErrorGroup {
	if len(samples) == 0 {
		return nil
	}

	featureKeys := make([]string, 0, len(samples[0].Features))
	for k := range samples[0].Features {
		featureKeys = append(featureKeys, k)
	}
	sort.Strings(featureKeys)

	numBins := 10
	var results []FeatureErrorGroup

	for _, key := range featureKeys {
		var vals []float64
		for _, s := range samples {
			vals = append(vals, s.Features[key])
		}
		if len(vals) == 0 {
			continue
		}

		minV, maxV := vals[0], vals[0]
		for _, v := range vals[1:] {
			if v < minV {
				minV = v
			}
			if v > maxV {
				maxV = v
			}
		}
		if maxV == minV {
			continue
		}

		binSize := (maxV - minV) / float64(numBins)
		binCount := make([]int, numBins)
		binError := make([]int, numBins)

		for i, s := range samples {
			idx := int((vals[i] - minV) / binSize)
			if idx >= numBins {
				idx = numBins - 1
			}
			if idx < 0 {
				idx = 0
			}
			binCount[idx]++
			if s.LabelInt() != s.PredictionInt() {
				binError[idx]++
			}
		}

		for i := 0; i < numBins; i++ {
			if binCount[i] > 0 {
				results = append(results, FeatureErrorGroup{
					Feature:   key,
					BinCenter: minV + binSize*(float64(i)+0.5),
					Count:     binCount[i],
					ErrorRate: float64(binError[i]) / float64(binCount[i]),
				})
			}
		}
	}

	return results
}
