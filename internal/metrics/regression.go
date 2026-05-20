package metrics

import (
	"evaltool/internal/data"
)

func ComputeRegression(samples []data.Sample) RegressionMetrics {
	n := float64(len(samples))
	if n == 0 {
		return RegressionMetrics{}
	}

	var sumAbsErr, sumSqErr float64
	var yMean float64
	for _, s := range samples {
		diff := s.Prediction - s.Label
		sumAbsErr += abs(diff)
		sumSqErr += diff * diff
		yMean += s.Label
	}
	yMean /= n

	mae := sumAbsErr / n
	mse := sumSqErr / n
	rmse := sqrt(mse)

	var ssRes, ssTot float64
	for _, s := range samples {
		diff := s.Prediction - s.Label
		ssRes += diff * diff
		ssTot += (s.Label - yMean) * (s.Label - yMean)
	}

	var r2 float64
	if ssTot > 0 {
		r2 = 1 - ssRes/ssTot
	}

	return RegressionMetrics{
		MAE:  mae,
		MSE:  mse,
		RMSE: rmse,
		R2:   r2,
	}
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

func sqrt(x float64) float64 {
	if x == 0 {
		return 0
	}
	if x < 0 {
		return 0
	}
	z := x
	for i := 0; i < 20; i++ {
		z = (z + x/z) / 2
	}
	return z
}
