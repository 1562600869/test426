package report

import (
	"encoding/json"
	"fmt"
	"strings"

	"evaltool/internal/bootstrap"
	"evaltool/internal/calibration"
	"evaltool/internal/compare"
	"evaltool/internal/error_analysis"
	"evaltool/internal/metrics"
)

type MarkdownReport struct {
	IsClassification bool
	ClsMetrics       *metrics.ClassificationMetrics
	RegMetrics       *metrics.RegressionMetrics
	Calibration      *calibration.CalibrationResult
	ErrorAnalysis    *error_analysis.ErrorAnalysisResult
	Bootstrap        *bootstrap.BootstrapResult
	Compare          *compare.CompareResult
}

func GenerateMarkdown(r MarkdownReport) string {
	var sb strings.Builder

	sb.WriteString("# 模型性能评估报告\n\n")

	if r.Compare != nil {
		writeCompareSection(&sb, r.Compare)
		return sb.String()
	}

	if r.IsClassification {
		if r.ClsMetrics != nil {
			writeClassificationSection(&sb, r.ClsMetrics, r.Bootstrap)
		}
	} else {
		if r.RegMetrics != nil {
			writeRegressionSection(&sb, r.RegMetrics, r.Bootstrap)
		}
	}

	if r.Calibration != nil {
		writeCalibrationSection(&sb, r.Calibration)
	}

	if r.ErrorAnalysis != nil {
		writeErrorSection(&sb, r.ErrorAnalysis)
	}

	return sb.String()
}

func writeClassificationSection(sb *strings.Builder, cm *metrics.ClassificationMetrics, bs *bootstrap.BootstrapResult) {
	sb.WriteString("## 分类指标\n\n")
	sb.WriteString(fmt.Sprintf("- **Accuracy**: %.4f\n", cm.Accuracy))
	sb.WriteString(fmt.Sprintf("- **Precision (Macro)**: %.4f\n", cm.PrecisionMacro))
	sb.WriteString(fmt.Sprintf("- **Precision (Micro)**: %.4f\n", cm.PrecisionMicro))
	sb.WriteString(fmt.Sprintf("- **Precision (Weighted)**: %.4f\n", cm.PrecisionWeighted))
	sb.WriteString(fmt.Sprintf("- **Recall (Macro)**: %.4f\n", cm.RecallMacro))
	sb.WriteString(fmt.Sprintf("- **Recall (Micro)**: %.4f\n", cm.RecallMicro))
	sb.WriteString(fmt.Sprintf("- **Recall (Weighted)**: %.4f\n", cm.RecallWeighted))
	sb.WriteString(fmt.Sprintf("- **F1 (Macro)**: %.4f\n", cm.F1Macro))
	sb.WriteString(fmt.Sprintf("- **F1 (Micro)**: %.4f\n", cm.F1Micro))
	sb.WriteString(fmt.Sprintf("- **F1 (Weighted)**: %.4f\n\n", cm.F1Weighted))

	if bs != nil {
		sb.WriteString("### Bootstrap 95% 置信区间\n\n")
		sb.WriteString(fmt.Sprintf("- **Accuracy**: [%.4f, %.4f]\n", bs.AccuracyCI.Lower, bs.AccuracyCI.Upper))
		sb.WriteString(fmt.Sprintf("- **Precision (Macro)**: [%.4f, %.4f]\n", bs.PrecisionMacroCI.Lower, bs.PrecisionMacroCI.Upper))
		sb.WriteString(fmt.Sprintf("- **Recall (Macro)**: [%.4f, %.4f]\n", bs.RecallMacroCI.Lower, bs.RecallMacroCI.Upper))
		sb.WriteString(fmt.Sprintf("- **F1 (Macro)**: [%.4f, %.4f]\n\n", bs.F1MacroCI.Lower, bs.F1MacroCI.Upper))
	}

	sb.WriteString("### 混淆矩阵\n\n")
	writeConfusionMatrix(sb, &cm.ConfusionMatrix)

	sb.WriteString("### 各类别指标\n\n")
	sb.WriteString("| 类别 | Precision | Recall | F1 | Support |\n")
	sb.WriteString("|------|-----------|--------|----|--------|\n")
	for _, p := range cm.PerClass {
		sb.WriteString(fmt.Sprintf("| %d | %.4f | %.4f | %.4f | %d |\n",
			p.Class, p.Precision, p.Recall, p.F1, p.Support))
	}
	sb.WriteString("\n")
}

func writeConfusionMatrix(sb *strings.Builder, cm *metrics.ConfusionMatrix) {
	sb.WriteString("| 真实\\预测 |")
	for _, c := range cm.Classes {
		sb.WriteString(fmt.Sprintf(" %d |", c))
	}
	sb.WriteString("\n|")
	for range cm.Classes {
		sb.WriteString("---|")
	}
	sb.WriteString("\n")

	for i, row := range cm.Matrix {
		sb.WriteString(fmt.Sprintf("| **%d** |", cm.Classes[i]))
		for _, v := range row {
			sb.WriteString(fmt.Sprintf(" %d |", v))
		}
		sb.WriteString("\n")
	}
	sb.WriteString("\n")
}

func writeRegressionSection(sb *strings.Builder, rm *metrics.RegressionMetrics, bs *bootstrap.BootstrapResult) {
	sb.WriteString("## 回归指标\n\n")
	sb.WriteString(fmt.Sprintf("- **MAE**: %.4f\n", rm.MAE))
	sb.WriteString(fmt.Sprintf("- **MSE**: %.4f\n", rm.MSE))
	sb.WriteString(fmt.Sprintf("- **RMSE**: %.4f\n", rm.RMSE))
	sb.WriteString(fmt.Sprintf("- **R²**: %.4f\n\n", rm.R2))

	if bs != nil {
		sb.WriteString("### Bootstrap 95% 置信区间\n\n")
		sb.WriteString(fmt.Sprintf("- **MAE**: [%.4f, %.4f]\n", bs.MAECI.Lower, bs.MAECI.Upper))
		sb.WriteString(fmt.Sprintf("- **MSE**: [%.4f, %.4f]\n", bs.MSECI.Lower, bs.MSECI.Upper))
		sb.WriteString(fmt.Sprintf("- **R²**: [%.4f, %.4f]\n\n", bs.R2CI.Lower, bs.R2CI.Upper))
	}
}

func writeCalibrationSection(sb *strings.Builder, cr *calibration.CalibrationResult) {
	sb.WriteString("## 概率校准\n\n")
	sb.WriteString(fmt.Sprintf("- **Brier Score**: %.4f\n\n", cr.BrierScore))

	sb.WriteString("### 可靠性图\n\n")
	sb.WriteString("| 分箱 | 样本数 | 平均预测概率 | 实际频率 |\n")
	sb.WriteString("|------|--------|-------------|----------|\n")
	for _, b := range cr.Bins {
		if b.Count > 0 {
			sb.WriteString(fmt.Sprintf("| [%.2f, %.2f) | %d | %.4f | %.4f |\n",
				b.Lower, b.Upper, b.Count, b.MeanPredicted, b.FractionPos))
		}
	}
	sb.WriteString("\n")
}

func writeErrorSection(sb *strings.Builder, er *error_analysis.ErrorAnalysisResult) {
	sb.WriteString("## 错误分析\n\n")
	sb.WriteString(fmt.Sprintf("总错误数: **%d**\n\n", er.TotalErrors))

	if len(er.HardestSamples) > 0 {
		sb.WriteString("### 最难分类的样本 (高置信度但预测错误)\n\n")
		sb.WriteString("| 序号 | 真实标签 | 预测标签 | 概率 |\n")
		sb.WriteString("|------|---------|---------|------|\n")
		for _, h := range er.HardestSamples {
			sb.WriteString(fmt.Sprintf("| %d | %d | %d | %.4f |\n",
				h.Index, h.Label, h.Prediction, h.Probability))
		}
		sb.WriteString("\n")
	}

	if len(er.FeatureErrorRates) > 0 {
		sb.WriteString("### 特征分组错误率\n\n")
		sb.WriteString("| 特征 | 分箱中心 | 样本数 | 错误率 |\n")
		sb.WriteString("|------|---------|--------|--------|\n")
		for _, g := range er.FeatureErrorRates {
			sb.WriteString(fmt.Sprintf("| %s | %.4f | %d | %.4f |\n",
				g.Feature, g.BinCenter, g.Count, g.ErrorRate))
		}
		sb.WriteString("\n")
	}
}

func writeCompareSection(sb *strings.Builder, cr *compare.CompareResult) {
	sb.WriteString("## 模型对比\n\n")

	sb.WriteString("### 指标对比\n\n")
	sb.WriteString(fmt.Sprintf("| 指标 | %s | %s | 差值 |\n", cr.ModelAInfo.Name, cr.ModelBInfo.Name))
	sb.WriteString("|------|-------|-------|------|\n")

	sb.WriteString(fmt.Sprintf("| Accuracy | %.4f | %.4f | %+.4f |\n",
		cr.ModelAInfo.Accuracy, cr.ModelBInfo.Accuracy, cr.MetricDiffs["Accuracy"]))
	sb.WriteString(fmt.Sprintf("| Precision (Macro) | %.4f | %.4f | %+.4f |\n",
		cr.ModelAInfo.PrecisionMacro, cr.ModelBInfo.PrecisionMacro, cr.MetricDiffs["PrecisionMacro"]))
	sb.WriteString(fmt.Sprintf("| Recall (Macro) | %.4f | %.4f | %+.4f |\n",
		cr.ModelAInfo.RecallMacro, cr.ModelBInfo.RecallMacro, cr.MetricDiffs["RecallMacro"]))
	sb.WriteString(fmt.Sprintf("| F1 (Macro) | %.4f | %.4f | %+.4f |\n",
		cr.ModelAInfo.F1Macro, cr.ModelBInfo.F1Macro, cr.MetricDiffs["F1Macro"]))
	sb.WriteString("\n")

	if cr.McNemarPValue > 0 || cr.McNemarChi2 > 0 {
		sb.WriteString("### McNemar 检验\n\n")
		sb.WriteString(fmt.Sprintf("- **Chi²**: %.4f\n", cr.McNemarChi2))
		sb.WriteString(fmt.Sprintf("- **P-value**: %.6f\n\n", cr.McNemarPValue))
	}
}

func GenerateJSON(r MarkdownReport) (string, error) {
	type jsonReport struct {
		IsClassification bool                                    `json:"is_classification"`
		Classification   *metrics.ClassificationMetrics          `json:"classification_metrics,omitempty"`
		Regression       *metrics.RegressionMetrics              `json:"regression_metrics,omitempty"`
		Calibration      *calibration.CalibrationResult          `json:"calibration,omitempty"`
		ErrorAnalysis    *error_analysis.ErrorAnalysisResult     `json:"error_analysis,omitempty"`
		Bootstrap        *bootstrap.BootstrapResult              `json:"bootstrap,omitempty"`
		Compare          *compare.CompareResult                  `json:"compare,omitempty"`
	}

	jr := jsonReport{
		IsClassification: r.IsClassification,
		Calibration:      r.Calibration,
		ErrorAnalysis:    r.ErrorAnalysis,
		Bootstrap:        r.Bootstrap,
		Compare:          r.Compare,
	}

	if r.IsClassification {
		jr.Classification = r.ClsMetrics
	} else {
		jr.Regression = r.RegMetrics
	}

	data, err := json.MarshalIndent(jr, "", "  ")
	if err != nil {
		return "", fmt.Errorf("marshal JSON: %w", err)
	}
	return string(data), nil
}
