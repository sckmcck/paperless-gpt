package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"text/template"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
	"gorm.io/gorm"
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

// mockGenSuggestionsClient is a minimal ClientInterface implementation for
// exercising generateDocumentSuggestions without any real Paperless server.
// DownloadDocumentAsImages returns no files by default; wrap it in
// downloadStubClient to point at a real on-disk file.
type mockGenSuggestionsClient struct{}

func (m *mockGenSuggestionsClient) GetDocumentsByTag(ctx context.Context, tag string, pageSize int) ([]Document, error) {
	return nil, nil
}
func (m *mockGenSuggestionsClient) GetDocumentCountByTag(ctx context.Context, tag string) (int, error) {
	return 0, nil
}
func (m *mockGenSuggestionsClient) UpdateDocuments(ctx context.Context, documents []DocumentSuggestion, db *gorm.DB, isUndo bool) error {
	return nil
}
func (m *mockGenSuggestionsClient) GetDocument(ctx context.Context, documentID int) (Document, error) {
	return Document{}, nil
}
func (m *mockGenSuggestionsClient) GetAllTags(ctx context.Context) (map[string]int, error) {
	return map[string]int{"invoice": 1}, nil
}
func (m *mockGenSuggestionsClient) GetAllCorrespondents(ctx context.Context) (map[string]int, error) {
	return map[string]int{"Acme Corp": 1}, nil
}
func (m *mockGenSuggestionsClient) GetAllDocumentTypes(ctx context.Context) ([]DocumentType, error) {
	return []DocumentType{{ID: 1, Name: "Invoice"}}, nil
}
func (m *mockGenSuggestionsClient) GetCustomFields(ctx context.Context) ([]CustomField, error) {
	return nil, nil
}
func (m *mockGenSuggestionsClient) CreateTag(ctx context.Context, tagName string) (int, error) {
	return 0, nil
}
func (m *mockGenSuggestionsClient) DownloadDocumentAsImages(ctx context.Context, documentID int, pageLimit int) ([]string, int, error) {
	return nil, 1, nil
}
func (m *mockGenSuggestionsClient) DownloadDocumentAsPDF(ctx context.Context, documentID int, limitPages int, split bool) ([]string, []byte, int, error) {
	return nil, nil, 0, nil
}
func (m *mockGenSuggestionsClient) UploadDocument(ctx context.Context, data []byte, filename string, metadata map[string]interface{}) (string, error) {
	return "", nil
}
func (m *mockGenSuggestionsClient) GetTaskStatus(ctx context.Context, taskID string) (map[string]interface{}, error) {
	return nil, nil
}
func (m *mockGenSuggestionsClient) DeleteDocument(ctx context.Context, documentID int) error {
	return nil
}

// newTestImageFile writes a throwaway image file that
// generateDocumentSuggestions can download-and-delete during the test.
func newTestImageFile(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "page-1.jpg")
	require.NoError(t, os.WriteFile(path, []byte("fake-image-bytes"), 0644))
	return path
}

func TestGenerateDocumentSuggestions(t *testing.T) {
	testLogger := logrus.WithField("test", "test")

	var err error
	vlmTemplate, err = template.New("vlm").Parse(testVLMTemplate)
	require.NoError(t, err)

	vlmResponse := `{"title":"Test Invoice","correspondent":"Acme Corp","document_type":"Invoice","tags":["invoice"],"created_date":"2026-01-15"}`

	t.Run("removes the configured auto tag, not a hardcoded literal", func(t *testing.T) {
		originalAutoTag := autoTag
		autoTag = "custom-auto-tag"
		defer func() { autoTag = originalAutoTag }()

		client := &downloadStubClient{mockGenSuggestionsClient: &mockGenSuggestionsClient{}, path: newTestImageFile(t)}

		app := &App{
			LLM:    &mockLLM{Response: vlmResponse},
			Client: client,
		}

		req := GenerateSuggestionsRequest{
			Documents:              []Document{{ID: 1}},
			GenerateTitles:         true,
			GenerateTags:           true,
			GenerateCorrespondents: true,
			GenerateDocumentTypes:  true,
			GenerateCreatedDate:    true,
		}

		results, err := app.generateDocumentSuggestions(context.Background(), req, testLogger)
		require.NoError(t, err)
		require.Len(t, results, 1)
		assert.Equal(t, []string{"custom-auto-tag"}, results[0].RemoveTags)
	})

	t.Run("only applies fields the caller asked to generate", func(t *testing.T) {
		client := &downloadStubClient{mockGenSuggestionsClient: &mockGenSuggestionsClient{}, path: newTestImageFile(t)}

		app := &App{
			LLM:    &mockLLM{Response: vlmResponse},
			Client: client,
		}

		req := GenerateSuggestionsRequest{
			Documents:              []Document{{ID: 1}},
			GenerateTitles:         true,
			GenerateTags:           false,
			GenerateCorrespondents: false,
			GenerateDocumentTypes:  true,
			GenerateCreatedDate:    false,
		}

		results, err := app.generateDocumentSuggestions(context.Background(), req, testLogger)
		require.NoError(t, err)
		require.Len(t, results, 1)

		suggestion := results[0]
		assert.Equal(t, "Test Invoice", suggestion.SuggestedTitle)
		assert.Equal(t, "Invoice", suggestion.SuggestedDocumentType)
		assert.Empty(t, suggestion.SuggestedTags, "tags were not requested")
		assert.Empty(t, suggestion.SuggestedCorrespondent, "correspondent was not requested")
		assert.Empty(t, suggestion.SuggestedCreatedDate, "created date was not requested")
	})
}

// downloadStubClient overrides DownloadDocumentAsImages to return a real,
// on-disk file path (as the real client would), while delegating everything
// else to the embedded mock.
type downloadStubClient struct {
	*mockGenSuggestionsClient
	path string
}

func (c *downloadStubClient) DownloadDocumentAsImages(ctx context.Context, documentID int, pageLimit int) ([]string, int, error) {
	return []string{c.path}, 1, nil
}
