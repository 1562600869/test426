package metrics

type ConfusionMatrix struct {
	Classes []int
	Matrix  [][]int
}

type ClassificationMetrics struct {
	Accuracy        float64
	PrecisionMacro  float64
	PrecisionMicro  float64
	PrecisionWeighted float64
	RecallMacro     float64
	RecallMicro     float64
	RecallWeighted  float64
	F1Macro         float64
	F1Micro         float64
	F1Weighted      float64
	PerClass        []PerClassMetrics
	ConfusionMatrix ConfusionMatrix
}

type PerClassMetrics struct {
	Class     int
	Precision float64
	Recall    float64
	F1        float64
	Support   int
}

type RegressionMetrics struct {
	MAE  float64
	MSE  float64
	RMSE float64
	R2   float64
}

func min(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}

func max(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
