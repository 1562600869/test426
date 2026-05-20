package metrics

import (
	"sort"

	"evaltool/internal/data"
)

func BuildConfusionMatrix(samples []data.Sample) ConfusionMatrix {
	classSet := make(map[int]struct{})
	for _, s := range samples {
		classSet[s.LabelInt()] = struct{}{}
		classSet[s.PredictionInt()] = struct{}{}
	}
	classes := make([]int, 0, len(classSet))
	for c := range classSet {
		classes = append(classes, c)
	}
	sort.Ints(classes)

	classIdx := make(map[int]int, len(classes))
	for i, c := range classes {
		classIdx[c] = i
	}

	n := len(classes)
	matrix := make([][]int, n)
	for i := range matrix {
		matrix[i] = make([]int, n)
	}

	for _, s := range samples {
		trueIdx := classIdx[s.LabelInt()]
		predIdx := classIdx[s.PredictionInt()]
		matrix[trueIdx][predIdx]++
	}

	return ConfusionMatrix{Classes: classes, Matrix: matrix}
}

func ComputeClassification(samples []data.Sample) ClassificationMetrics {
	cm := BuildConfusionMatrix(samples)
	n := len(cm.Classes)

	totalCorrect := 0
	totalSamples := len(samples)
	for i := 0; i < n; i++ {
		totalCorrect += cm.Matrix[i][i]
	}
	accuracy := float64(totalCorrect) / float64(totalSamples)

	perClass := make([]PerClassMetrics, n)
	for i := 0; i < n; i++ {
		tp := cm.Matrix[i][i]
		fp := 0
		fn := 0
		support := 0
		for j := 0; j < n; j++ {
			fp += cm.Matrix[j][i]
			fn += cm.Matrix[i][j]
			support += cm.Matrix[i][j]
		}
		fp -= tp
		fn -= tp

		var precision, recall, f1 float64
		if tp+fp > 0 {
			precision = float64(tp) / float64(tp+fp)
		}
		if tp+fn > 0 {
			recall = float64(tp) / float64(tp+fn)
		}
		if precision+recall > 0 {
			f1 = 2 * precision * recall / (precision + recall)
		}

		perClass[i] = PerClassMetrics{
			Class:     cm.Classes[i],
			Precision: precision,
			Recall:    recall,
			F1:        f1,
			Support:   support,
		}
	}

	var sumPrecisionMacro, sumRecallMacro, sumF1Macro float64
	var sumPrecisionWeighted, sumRecallWeighted, sumF1Weighted float64
	var totalTP, totalFP, totalFN int

	for _, p := range perClass {
		sumPrecisionMacro += p.Precision
		sumRecallMacro += p.Recall
		sumF1Macro += p.F1
		sumPrecisionWeighted += p.Precision * float64(p.Support)
		sumRecallWeighted += p.Recall * float64(p.Support)
		sumF1Weighted += p.F1 * float64(p.Support)
	}

	for i := 0; i < n; i++ {
		tp := cm.Matrix[i][i]
		totalTP += tp
		for j := 0; j < n; j++ {
			if i != j {
				totalFP += cm.Matrix[j][i]
				totalFN += cm.Matrix[i][j]
			}
		}
	}

	precisionMacro := sumPrecisionMacro / float64(n)
	recallMacro := sumRecallMacro / float64(n)
	f1Macro := sumF1Macro / float64(n)

	precisionWeighted := sumPrecisionWeighted / float64(totalSamples)
	recallWeighted := sumRecallWeighted / float64(totalSamples)
	f1Weighted := sumF1Weighted / float64(totalSamples)

	var precisionMicro, recallMicro, f1Micro float64
	if totalTP+totalFP > 0 {
		precisionMicro = float64(totalTP) / float64(totalTP+totalFP)
	}
	if totalTP+totalFN > 0 {
		recallMicro = float64(totalTP) / float64(totalTP+totalFN)
	}
	if precisionMicro+recallMicro > 0 {
		f1Micro = 2 * precisionMicro * recallMicro / (precisionMicro + recallMicro)
	}

	return ClassificationMetrics{
		Accuracy:           accuracy,
		PrecisionMacro:     precisionMacro,
		PrecisionMicro:     precisionMicro,
		PrecisionWeighted:  precisionWeighted,
		RecallMacro:        recallMacro,
		RecallMicro:        recallMicro,
		RecallWeighted:     recallWeighted,
		F1Macro:            f1Macro,
		F1Micro:            f1Micro,
		F1Weighted:         f1Weighted,
		PerClass:           perClass,
		ConfusionMatrix:    cm,
	}
}
