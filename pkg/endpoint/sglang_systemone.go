/*
Copyright 2026 The llm-d-inference-sim Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package endpoint

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"strconv"
	"strings"
	"unicode"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

// SystemOneSchemaError is one entry in SGLang's FastAPI validation detail list.
// The simulator reports the first invalid field without echoing its input.
type SystemOneSchemaError struct {
	Type string   `json:"type"`
	Loc  []string `json:"loc"`
	Msg  string   `json:"msg"`
}

func (e *SystemOneSchemaError) Error() string { return e.Msg }

func systemOneSchemaError(kind, message string, loc ...string) *SystemOneSchemaError {
	return &SystemOneSchemaError{Type: kind, Loc: append([]string{"body"}, loc...), Msg: message}
}

// DecisionText is a string, object, or array. Optional descriptions may be null.
func validSystemOneText(raw json.RawMessage, optional, nonblank bool) bool {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return optional
	}
	switch raw[0] {
	case '"':
		var s string
		return json.Unmarshal(raw, &s) == nil && (!nonblank || strings.TrimSpace(s) != "")
	case '{':
		var obj map[string]json.RawMessage
		return json.Unmarshal(raw, &obj) == nil && (!nonblank || len(obj) != 0)
	case '[':
		var arr []json.RawMessage
		return json.Unmarshal(raw, &arr) == nil && (!nonblank || len(arr) != 0)
	default:
		return false
	}
}

func (d *DecisionRequest) parseSGLangSystemOne(data []byte) error {
	d.questions = nil
	d.unsupportedControls = false
	d.systemOne = api.SystemOneRequest{}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil || fields == nil {
		return systemOneSchemaError("value_error", "Request body must be a JSON object")
	}

	for _, field := range []string{"temperature", "prompt_format_version", "return_prompt_token_ids"} {
		if present(fields[field]) != nil {
			return systemOneSchemaError("value_error", field+" is not part of this API; use /v1/decisions", field)
		}
	}

	if present(fields["model"]) == nil {
		return systemOneSchemaError("missing", "Field required", "model")
	}
	var model string
	if err := json.Unmarshal(fields["model"], &model); err != nil {
		return systemOneSchemaError("string_type", "Input should be a valid string", "model")
	}
	// SGLang answers with the served model regardless of the requested name.
	d.Model = d.DefaultModel

	if present(fields["state"]) == nil {
		return systemOneSchemaError("missing", "Field required", "state")
	}
	if !validSystemOneText(fields["state"], false, false) {
		return systemOneSchemaError("value_error", "State must be a string, object or array", "state")
	}
	d.input = decisionText(fields["state"])

	if raw, ok := fields["chat_template_kwargs"]; ok {
		if present(raw) == nil || json.Unmarshal(raw, &d.systemOne.ChatTemplateKwargs) != nil {
			return systemOneSchemaError("dict_type", "Input should be a valid dictionary", "chat_template_kwargs")
		}
	}

	if raw, ok := fields["images"]; ok {
		var images []json.RawMessage
		if present(raw) == nil || json.Unmarshal(raw, &images) != nil {
			return systemOneSchemaError("list_type", "Input should be a valid list", "images")
		}
		for i, image := range images {
			var url string
			if present(image) != nil && json.Unmarshal(image, &url) == nil {
				continue
			}
			var obj struct {
				URL *string `json:"url"`
			}
			if json.Unmarshal(image, &obj) != nil || obj.URL == nil {
				return systemOneSchemaError("value_error", "Image must be a URL or image URL object", "images", strconv.Itoa(i))
			}
		}
		d.unsupportedControls = len(images) != 0
	}

	if present(fields["questions"]) == nil {
		return systemOneSchemaError("missing", "Field required", "questions")
	}
	questions, err := parseDecisionObject(fields["questions"])
	if err != nil {
		return systemOneSchemaError("dict_type", "Questions must be an object", "questions")
	}
	if len(questions) == 0 {
		return systemOneSchemaError("too_short", "Questions must not be empty", "questions")
	}
	// SGLang does not impose vLLM's 64-question limit.
	for _, field := range questions {
		q, err := parseSGLangSystemOneQuestion(field)
		if err != nil {
			return err
		}
		d.questions = append(d.questions, q)
	}
	return nil
}

func parseSGLangSystemOneQuestion(field decisionField) (decisionQuestion, error) {
	q := decisionQuestion{id: field.key, prompt: string(field.value)}
	fail := func(kind, message string, loc ...string) (decisionQuestion, error) {
		return q, systemOneSchemaError(kind, message, append([]string{"questions", field.key}, loc...)...)
	}
	questionFields, err := parseDecisionObject(field.value)
	if err != nil {
		return fail("dict_type", "Question must be an object")
	}
	var instructions, criteria json.RawMessage
	for _, f := range questionFields {
		switch f.key {
		case "type":
			if json.Unmarshal(f.value, &q.kind) != nil {
				return fail("union_tag_invalid", "Invalid question type", "type")
			}
		case "instructions":
			instructions = f.value
		case "criteria":
			criteria = f.value
		default:
			return fail("extra_forbidden", "Extra inputs are not permitted", f.key)
		}
	}
	if !validSystemOneText(instructions, true, false) {
		return fail("value_error", "Instructions must be a string, object or array", "instructions")
	}
	switch q.kind {
	case "choice":
		options, err := parseDecisionObject(criteria)
		if err != nil {
			return fail("dict_type", "Choice criteria must be an object", "criteria")
		}
		if len(options) < 1 || len(options) > 255 {
			return fail("value_error", "Choice criteria must contain 1 to 255 options", "criteria")
		}
		var names []string
		for _, opt := range options {
			name := strings.TrimSpace(opt.key)
			if name == "" || strings.ContainsFunc(opt.key, func(r rune) bool {
				return unicode.IsControl(r) || unicode.Is(unicode.Zl, r) || unicode.Is(unicode.Zp, r)
			}) {
				return fail("value_error", "Invalid option name", "criteria")
			}
			for _, seen := range names {
				if strings.EqualFold(seen, name) {
					return fail("value_error", "Option names must be distinct", "criteria")
				}
			}
			names = append(names, name)
			if !validSystemOneText(opt.value, true, false) {
				return fail("value_error", "Invalid option description", "criteria", opt.key)
			}
			q.values = append(q.values, opt.key)
		}
	case "score":
		if present(criteria) == nil || json.Unmarshal(criteria, &q.legend) != nil {
			return fail("list_type", "Score criteria must be a list", "criteria")
		}
		if len(q.legend) < 1 || len(q.legend) > 10 {
			return fail("value_error", "Score criteria must contain 1 to 10 levels", "criteria")
		}
		for i, level := range q.legend {
			if !validSystemOneText(level, false, true) {
				return fail("value_error", "Score level must be nonblank text, object or array", "criteria", strconv.Itoa(i))
			}
			q.values = append(q.values, strconv.Itoa(i))
		}
	case "noul":
		asksSomething := present(instructions) != nil && validSystemOneText(instructions, false, true)
		if present(criteria) != nil {
			descriptions, err := parseDecisionObject(criteria)
			if err != nil {
				return fail("dict_type", "Noul criteria must be an object", "criteria")
			}
			for _, f := range descriptions {
				if f.key != "true" && f.key != "false" {
					return fail("extra_forbidden", "Extra inputs are not permitted", "criteria", f.key)
				}
				if !validSystemOneText(f.value, true, false) {
					return fail("value_error", "Invalid noul description", "criteria", f.key)
				}
				asksSomething = asksSomething || (present(f.value) != nil && validSystemOneText(f.value, false, true))
			}
		}
		if !asksSomething {
			return fail("value_error", "A noul question needs instructions or a true or false description")
		}
		q.values = []any{"yes", "no"}
	default:
		return fail("union_tag_invalid", "Unknown question type", "type")
	}
	return q, nil
}

func (d *DecisionRequest) validateSGLangSystemOne() error {
	if d.unsupportedControls {
		return errors.New("systemone images require a model served with multimodal input")
	}
	if value, ok := d.systemOne.ChatTemplateKwargs["enable_thinking"]; ok && string(value) != "false" {
		return errors.New("thinking must be off for decisions")
	}
	return nil
}

// SGLangSystemOneAnswers keeps the engine-specific wire shape separate while
// using the same deterministic synthetic probabilities as the vLLM endpoint.
func (d *DecisionRequest) SGLangSystemOneAnswers() map[string]api.SGLangSystemOneAnswer {
	answers := make(map[string]api.SGLangSystemOneAnswer, len(d.questions))
	for _, q := range d.questions {
		p := decisionProbabilities(len(q.values))
		// Model-head detection is not simulated. Use the ordinary model's label
		// mass (synthetic 1) pending the maintainers' decision on issue #946.
		answer := api.SGLangSystemOneAnswer{Type: q.kind, XLabelMass: 1}
		if q.kind == "noul" {
			answer.Noul = &p[0]
			answers[q.id] = answer
			continue
		}
		answer.Probabilities = make(map[string]float64, len(p))
		for i, value := range q.values {
			answer.Probabilities[value.(string)] = p[i]
		}
		confidence := 1.0
		if q.kind == "choice" {
			choice := q.values[0].(string)
			answer.Choice = &choice
			if len(p) > 1 {
				confidence = (float64(len(p))*p[0] - 1) / float64(len(p)-1)
			}
		} else {
			score := 0.0
			uniformSpread := 0.0
			answer.Legend = make(map[string]json.RawMessage, len(p))
			for i, prob := range p {
				score += float64(i) * prob
				uniformSpread += math.Abs(float64(i) - float64(len(p)-1)/2)
				answer.Legend[strconv.Itoa(i)] = q.legend[i]
			}
			answer.Score = &score
			if len(p) > 1 {
				confidence = math.Max(0, 1-score/(uniformSpread/float64(len(p))))
			}
		}
		answer.Confidence = &confidence
		answers[q.id] = answer
	}
	return answers
}
