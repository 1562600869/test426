package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"evaltool/internal/bootstrap"
	"evaltool/internal/calibration"
	"evaltool/internal/compare"
	"evaltool/internal/data"
	"evaltool/internal/error_analysis"
	"evaltool/internal/metrics"
	"evaltool/internal/report"
)

func main() {
	inputPath := flag.String("input", "", "输入的 JSON Lines 文件路径")
	compareFlag := flag.Bool("compare", false, "对比两个模型，后跟两个 JSON Lines 文件路径")
	outputMD := flag.String("output-md", "", "Markdown 报告输出路径 (默认 stdout)")
	outputJSON := flag.String("output-json", "", "JSON 原始数据输出路径 (可选)")
	bins := flag.Int("bins", 10, "可靠性图分箱数量")
	bootstrapN := flag.Int("bootstrap", 1000, "Bootstrap 采样次数")
	topErrors := flag.Int("top-errors", 10, "错误分析中最难样本数量")
	flag.Parse()

	if *compareFlag {
		args := flag.Args()
		if len(args) < 2 {
			fmt.Fprintf(os.Stderr, "用法: go run main.go --compare <a.jsonl> <b.jsonl>\n")
			os.Exit(1)
		}
		if err := runCompare(args[0], args[1], *outputMD, *outputJSON); err != nil {
			fmt.Fprintf(os.Stderr, "对比失败: %v\n", err)
			os.Exit(1)
		}
		return
	}

	if *inputPath == "" {
		fmt.Fprintf(os.Stderr, "用法: go run main.go --input <predictions.jsonl>\n")
		fmt.Fprintf(os.Stderr, "   或: go run main.go --compare a.jsonl b.jsonl\n")
		flag.PrintDefaults()
		os.Exit(1)
	}

	if err := runSingle(*inputPath, *outputMD, *outputJSON, *bins, *bootstrapN, *topErrors); err != nil {
		fmt.Fprintf(os.Stderr, "评估失败: %v\n", err)
		os.Exit(1)
	}
}

func runSingle(inputPath, outputMD, outputJSON string, bins, bootstrapN, topErrors int) error {
	samples, err := data.LoadJSONL(inputPath)
	if err != nil {
		return fmt.Errorf("加载数据: %w", err)
	}

	isCls := isClassification(samples)

	r := report.MarkdownReport{
		IsClassification: isCls,
	}

	if isCls {
		cm := metrics.ComputeClassification(samples)
		r.ClsMetrics = &cm
	} else {
		rm := metrics.ComputeRegression(samples)
		r.RegMetrics = &rm
	}

	cr := calibration.ComputeCalibration(samples, bins)
	r.Calibration = &cr

	er := error_analysis.AnalyzeErrors(samples, topErrors)
	r.ErrorAnalysis = &er

	br := bootstrap.ComputeBootstrap(samples, bootstrapN, isCls)
	r.Bootstrap = &br

	md := report.GenerateMarkdown(r)

	if outputMD != "" {
		if err := os.WriteFile(outputMD, []byte(md), 0644); err != nil {
			return fmt.Errorf("写入 Markdown: %w", err)
		}
		fmt.Fprintf(os.Stderr, "Markdown 报告已写入: %s\n", outputMD)
	} else {
		fmt.Println(md)
	}

	if outputJSON != "" {
		js, err := report.GenerateJSON(r)
		if err != nil {
			return fmt.Errorf("生成 JSON: %w", err)
		}
		if err := os.WriteFile(outputJSON, []byte(js), 0644); err != nil {
			return fmt.Errorf("写入 JSON: %w", err)
		}
		fmt.Fprintf(os.Stderr, "JSON 数据已写入: %s\n", outputJSON)
	}

	return nil
}

func runCompare(pathA, pathB, outputMD, outputJSON string) error {
	samplesA, err := data.LoadJSONL(pathA)
	if err != nil {
		return fmt.Errorf("加载模型 A 数据: %w", err)
	}
	samplesB, err := data.LoadJSONL(pathB)
	if err != nil {
		return fmt.Errorf("加载模型 B 数据: %w", err)
	}

	nameA := filepath.Base(pathA)
	nameB := filepath.Base(pathB)

	isCls := isClassification(samplesA)
	cr := compare.CompareModels(samplesA, samplesB, nameA, nameB)

	r := report.MarkdownReport{
		IsClassification: isCls,
		Compare:          &cr,
	}

	md := report.GenerateMarkdown(r)

	if outputMD != "" {
		if err := os.WriteFile(outputMD, []byte(md), 0644); err != nil {
			return fmt.Errorf("写入 Markdown: %w", err)
		}
		fmt.Fprintf(os.Stderr, "对比报告已写入: %s\n", outputMD)
	} else {
		fmt.Println(md)
	}

	if outputJSON != "" {
		js, err := report.GenerateJSON(r)
		if err != nil {
			return fmt.Errorf("生成 JSON: %w", err)
		}
		if err := os.WriteFile(outputJSON, []byte(js), 0644); err != nil {
			return fmt.Errorf("写入 JSON: %w", err)
		}
		fmt.Fprintf(os.Stderr, "JSON 数据已写入: %s\n", outputJSON)
	}

	return nil
}

func isClassification(samples []data.Sample) bool {
	for _, s := range samples {
		if s.Label != float64(int(s.Label)) || s.Prediction != float64(int(s.Prediction)) {
			return false
		}
	}
	return true
}
