package data

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
)

type Sample struct {
	Label       float64            `json:"label"`
	Prediction  float64            `json:"prediction"`
	Probability float64            `json:"probability"`
	Features    map[string]float64 `json:"features"`
}

func LoadJSONL(path string) ([]Sample, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open file: %w", err)
	}
	defer f.Close()

	var samples []Sample
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	lineNo := 0
	for scanner.Scan() {
		lineNo++
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var s Sample
		if err := json.Unmarshal(line, &s); err != nil {
			return nil, fmt.Errorf("line %d: %w", lineNo, err)
		}
		samples = append(samples, s)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read file: %w", err)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("no samples found")
	}
	return samples, nil
}

func (s *Sample) LabelInt() int { return int(s.Label) }
func (s *Sample) PredictionInt() int { return int(s.Prediction) }
func (s *Sample) IsClassification() bool {
	return s.Label == float64(int(s.Label)) && s.Prediction == float64(int(s.Prediction))
}
