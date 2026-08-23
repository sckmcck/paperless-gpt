package main

import (
	"context"
	"testing"
	"text/template"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// Mock LLM for testing
type mockLLM struct {
	lastPrompt string
	Response   string
	Error      error
}

func (m *mockLLM) CreateEmbedding(_ context.Context, texts []string) ([][]float32, error) {
	return nil, nil // Not used in these tests
}

func (m *mockLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	m.lastPrompt = prompt
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.TextContent{Text: prompt}}}},
		options...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func (m *mockLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	if len(messages) > 0 && len(messages[0].Parts) > 0 {
		if textContent, ok := messages[0].Parts[0].(llms.TextContent); ok {
			m.lastPrompt = textContent.Text
		}
	}

	if m.Error != nil {
		return nil, m.Error
	}

	content := "test response"
	if m.Response != "" {
		content = m.Response
	}

	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{
			{
				Content: content,
			},
		},
	}, nil
}

// testVLMTemplate mirrors the fields used by prompts/vlm_extraction_prompt.tmpl
// without depending on its exact wording.
const testVLMTemplate = `
Current Date: {{.CurrentDate}}
Tags:{{range .Tags}} {{.Name}}{{end}}
Correspondents:{{range .Correspondents}} {{.Name}}{{end}}
Document Types:{{range .DocumentTypes}} {{.Name}}{{end}}
`

func TestExtractMetadataWithVLM(t *testing.T) {
	testLogger := logrus.WithField("test", "test")

	var err error
	vlmTemplate, err = template.New("vlm").Parse(testVLMTemplate)
	require.NoError(t, err)

	tagsMap := map[string]int{"invoice": 1, "receipt": 2}
	corrsMap := map[string]int{"Acme Corp": 1}
	docTypes := []DocumentType{{ID: 1, Name: "Invoice"}}
	images := [][]byte{[]byte("fake-image-bytes")}

	t.Run("parses well-formed JSON response", func(t *testing.T) {
		mockLLM := &mockLLM{Response: `{"title":"Test Invoice","correspondent":"Acme Corp","document_type":"Invoice","tags":["invoice","receipt"],"created_date":"2026-01-15"}`}
		app := &App{LLM: mockLLM}

		result, err := app.extractMetadataWithVLM(context.Background(), images, tagsMap, corrsMap, docTypes, testLogger)
		require.NoError(t, err)
		assert.Equal(t, "Test Invoice", result.Title)
		assert.Equal(t, "Acme Corp", result.Correspondent)
		assert.Equal(t, "Invoice", result.DocumentType)
		assert.Equal(t, []string{"invoice", "receipt"}, result.Tags)
		assert.Equal(t, "2026-01-15", result.CreatedDate)

		// The prompt sent to the LLM should reflect the available tags/correspondents/types.
		assert.Contains(t, mockLLM.lastPrompt, "invoice")
		assert.Contains(t, mockLLM.lastPrompt, "Acme Corp")
	})

	t.Run("strips markdown code fences before parsing", func(t *testing.T) {
		mockLLM := &mockLLM{Response: "```json\n{\"title\":\"Fenced\",\"correspondent\":\"\",\"document_type\":\"\",\"tags\":[],\"created_date\":\"\"}\n```"}
		app := &App{LLM: mockLLM}

		result, err := app.extractMetadataWithVLM(context.Background(), images, tagsMap, corrsMap, docTypes, testLogger)
		require.NoError(t, err)
		assert.Equal(t, "Fenced", result.Title)
	})

	t.Run("strips reasoning tags before parsing", func(t *testing.T) {
		mockLLM := &mockLLM{Response: "<think>reasoning about the document</think>\n{\"title\":\"After Think\",\"correspondent\":\"\",\"document_type\":\"\",\"tags\":[],\"created_date\":\"\"}"}
		app := &App{LLM: mockLLM}

		result, err := app.extractMetadataWithVLM(context.Background(), images, tagsMap, corrsMap, docTypes, testLogger)
		require.NoError(t, err)
		assert.Equal(t, "After Think", result.Title)
	})

	t.Run("returns error on malformed JSON", func(t *testing.T) {
		mockLLM := &mockLLM{Response: "not json"}
		app := &App{LLM: mockLLM}

		_, err := app.extractMetadataWithVLM(context.Background(), images, tagsMap, corrsMap, docTypes, testLogger)
		assert.Error(t, err)
	})

	t.Run("returns error when the LLM call fails", func(t *testing.T) {
		mockLLM := &mockLLM{Error: assert.AnError}
		app := &App{LLM: mockLLM}

		_, err := app.extractMetadataWithVLM(context.Background(), images, tagsMap, corrsMap, docTypes, testLogger)
		assert.Error(t, err)
	})
}

func TestStripReasoning(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{
			name:     "No reasoning tags",
			input:    "This is a test content without reasoning tags.",
			expected: "This is a test content without reasoning tags.",
		},
		{
			name:     "Reasoning tags at the start",
			input:    "<think>Start reasoning</think>\n\nContent      \n\n",
			expected: "Content",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			result := stripReasoning(tc.input)
			assert.Equal(t, tc.expected, result)
		})
	}
}

func TestStripMarkdown(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{
			name:     "no code block",
			input:    `{"title":"plain"}`,
			expected: `{"title":"plain"}`,
		},
		{
			name:     "json code block",
			input:    "```json\n{\"title\":\"fenced\"}\n```",
			expected: `{"title":"fenced"}`,
		},
		{
			name:     "generic code block",
			input:    "```\n{\"title\":\"fenced\"}\n```",
			expected: `{"title":"fenced"}`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			result := stripMarkdown(tc.input)
			assert.Equal(t, tc.expected, result)
		})
	}
}
