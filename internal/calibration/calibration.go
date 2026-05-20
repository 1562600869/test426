package calibration

import (
	"evaltool/internal/data"
)

type ReliabilityBin struct {
	Lower         float64
	Upper         float64
	Count         int
	MeanPredicted float64
	FractionPos   float64
}

type CalibrationResult struct {
	BrierScore float64
	Bins       []ReliabilityBin
}

func ComputeCalibration(samples []data.Sample, numBins int) CalibrationResult {
	if numBins < 1 {
		numBins = 10
	}

	var brierSum float64
	for _, s := range samples {
		pred := s.Probability
		actual := float64(0)
		if s.LabelInt() == s.PredictionInt() {
			actual = 1.0
		}
		diff := pred - actual
		brierSum += diff * diff
	}
	brier := brierSum / float64(len(samples))

	binSize := 1.0 / float64(numBins)
	bins := make([]ReliabilityBin, numBins)
	for i := range bins {
		bins[i].Lower = float64(i) * binSize
		bins[i].Upper = float64(i+1) * binSize
	}

	binPredSum := make([]float64, numBins)
	binPosCount := make([]int, numBins)
	binCount := make([]int, numBins)

	for _, s := range samples {
		pred := s.Probability
		idx := int(pred / binSize)
		if idx >= numBins {
			idx = numBins - 1
		}
		if idx < 0 {
			idx = 0
		}
		binPredSum[idx] += pred
		binCount[idx]++
		if s.LabelInt() == s.PredictionInt() {
			binPosCount[idx]++
		}
	}

	for i := range bins {
		bins[i].Count = binCount[i]
		if binCount[i] > 0 {
			bins[i].MeanPredicted = binPredSum[i] / float64(binCount[i])
			bins[i].FractionPos = float64(binPosCount[i]) / float64(binCount[i])
		}
	}

	return CalibrationResult{
		BrierScore: brier,
		Bins:       bins,
	}
}
