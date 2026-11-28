package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"text/template"

	"github.com/Masterminds/sprig/v3"
	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// recordingVisionLLM records what is sent to it and answers with Response.
type recordingVisionLLM struct {
	Response string
	Error    error
	Messages []llms.MessageContent
	Calls    int
}

func (m *recordingVisionLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return "", errors.New("not used")
}

func (m *recordingVisionLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.Calls++
	m.Messages = messages
	if m.Error != nil {
		return nil, m.Error
	}
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: m.Response}}}, nil
}

// imageClient is a mockPaperlessClient that renders pages as small files.
type imageClient struct {
	mockPaperlessClient
	dir        string
	pages      int
	totalPages int
	gotLimit   int
	paths      []string
}

func (c *imageClient) DownloadDocumentAsImages(ctx context.Context, documentID int, pageLimit int) ([]string, int, error) {
	c.gotLimit = pageLimit
	for i := 0; i < c.pages; i++ {
		p := filepath.Join(c.dir, "page"+string(rune('a'+i))+".jpg")
		if err := os.WriteFile(p, []byte{0xFF, 0xD8, 0xFF, byte(i)}, 0o644); err != nil {
			return nil, 0, err
		}
		c.paths = append(c.paths, p)
	}
	return c.paths, c.totalPages, nil
}

func loadDefaultVisionTemplate(t *testing.T) {
	t.Helper()
	content, err := os.ReadFile(filepath.Join("default_prompts", "vision_extraction_prompt.tmpl"))
	require.NoError(t, err)
	tmpl, err := template.New("vision").Funcs(sprig.FuncMap()).Parse(string(content))
	require.NoError(t, err)
	old := visionExtractionTemplate
	visionExtractionTemplate = tmpl
	t.Cleanup(func() { visionExtractionTemplate = old })
}

func allFieldsRequest() GenerateSuggestionsRequest {
	return GenerateSuggestionsRequest{
		GenerateTitles:         true,
		GenerateTags:           true,
		GenerateCorrespondents: true,
		GenerateDocumentTypes:  true,
		GenerateCreatedDate:    true,
	}
}

func TestParseVisionExtractionResponse(t *testing.T) {
	want := visionExtractionResult{Title: "Bill", Tags: []string{"a", "b"}, Correspondent: "Acme", DocumentType: "Invoice", CreatedDate: "2026-03-15"}
	plain := `{"title":"Bill","tags":["a","b"],"correspondent":"Acme","document_type":"Invoice","created_date":"2026-03-15"}`
	cases := map[string]string{
		"plain":       plain,
		"fenced":      "```json\n" + plain + "\n```",
		"reasoning":   "<think>looking at the page</think>\n" + plain,
		"surrounding": "Here is the metadata:\n" + plain + "\nHope this helps.",
	}
	for name, input := range cases {
		t.Run(name, func(t *testing.T) {
			got, err := parseVisionExtractionResponse(input)
			require.NoError(t, err)
			assert.Equal(t, want, got)
		})
	}

	_, err := parseVisionExtractionResponse("I cannot read this page.")
	assert.Error(t, err)
	_, err = parseVisionExtractionResponse(`{"title": "unterminated`)
	assert.Error(t, err)
}

func TestCheckVisionExtraction(t *testing.T) {
	oldBlack := correspondentBlackList
	correspondentBlackList = []string{"Me Myself"}
	t.Cleanup(func() { correspondentBlackList = oldBlack })

	gc := suggestionGenerationContext{
		availableTagNames:           []string{"Utilities", "taxes-2026"},
		availableCorrespondentNames: []string{"City Power"},
		availableDocumentTypeNames:  []string{"Invoice"},
	}
	doc := Document{Title: "scan_001", Tags: []string{"inbox"}}
	logger := logrus.NewEntry(logrus.New())

	raw := visionExtractionResult{
		Title:         ` "Electricity bill March 2026" `,
		Tags:          []string{"utilities", "Made Up", " taxes-2026 "},
		Correspondent: "city power",
		DocumentType:  "invoice",
		CreatedDate:   "2026.3.15",
	}
	got := checkVisionExtraction(raw, allFieldsRequest(), gc, gc.availableTagNames, doc, logger)
	assert.Equal(t, "Electricity bill March 2026", got.Title)
	// Existing names keep their casing, unknown tags are dropped. The original
	// tag "inbox" is not in the available list, so it is dropped as in the text path.
	assert.ElementsMatch(t, []string{"Utilities", "taxes-2026"}, got.Tags)
	assert.Equal(t, "City Power", got.Correspondent)
	assert.Equal(t, "Invoice", got.DocumentType)
	assert.Equal(t, "2026-03-15", got.CreatedDate)

	t.Run("unknown document type and blacklisted correspondent are dropped", func(t *testing.T) {
		got := checkVisionExtraction(visionExtractionResult{DocumentType: "Letter", Correspondent: "me myself"}, allFieldsRequest(), gc, gc.availableTagNames, doc, logger)
		assert.Empty(t, got.DocumentType)
		assert.Empty(t, got.Correspondent)
	})

	t.Run("empty title keeps the current one", func(t *testing.T) {
		got := checkVisionExtraction(visionExtractionResult{}, allFieldsRequest(), gc, gc.availableTagNames, doc, logger)
		assert.Equal(t, "scan_001", got.Title)
	})

	t.Run("fields not asked for stay empty", func(t *testing.T) {
		got := checkVisionExtraction(raw, GenerateSuggestionsRequest{GenerateTitles: true}, gc, gc.availableTagNames, doc, logger)
		assert.Equal(t, "Electricity bill March 2026", got.Title)
		assert.Nil(t, got.Tags)
		assert.Empty(t, got.Correspondent)
		assert.Empty(t, got.DocumentType)
		assert.Empty(t, got.CreatedDate)
	})
}

func TestDefaultVisionPromptRendersOnlyRequestedSections(t *testing.T) {
	loadDefaultVisionTemplate(t)
	render := func(data map[string]interface{}) string {
		var b strings.Builder
		require.NoError(t, visionExtractionTemplate.Execute(&b, data))
		return b.String()
	}
	base := map[string]interface{}{
		"Language": "English", "Today": "2026-11-28", "Title": "scan", "PageCount": 1, "TotalPages": 4,
		"AvailableTags": []string{"Utilities"}, "AvailableCorrespondents": []string{"City Power"},
		"AvailableDocumentTypes": []string{"Invoice"}, "BlackList": []string{""}, "CreateNewTags": false,
		"GenerateTitle": true, "GenerateTags": true, "GenerateCorrespondent": true,
		"GenerateDocumentType": true, "GenerateCreatedDate": true,
	}
	full := render(base)
	for _, s := range []string{"## title", "## tags", "- Utilities", "- City Power", "## document_type", "- Invoice", "## created_date", "1 of 4 page(s)"} {
		assert.Contains(t, full, s)
	}

	base["GenerateTags"] = false
	base["GenerateDocumentType"] = false
	partial := render(base)
	assert.NotContains(t, partial, "## tags")
	assert.NotContains(t, partial, "## document_type")
	assert.Contains(t, partial, "## title")
}

func TestWantsVisionExtraction(t *testing.T) {
	on, off := true, false
	t.Setenv("VISION_EXTRACTION_ENABLED", "")
	assert.False(t, wantsVisionExtraction(nil))
	assert.True(t, wantsVisionExtraction(&WorkflowConfig{VisionExtraction: &on}))

	t.Setenv("VISION_EXTRACTION_ENABLED", "true")
	assert.True(t, wantsVisionExtraction(nil))
	assert.True(t, wantsVisionExtraction(&WorkflowConfig{}))
	assert.False(t, wantsVisionExtraction(&WorkflowConfig{VisionExtraction: &off}))
}

func TestVisionExtractionLimitPages(t *testing.T) {
	t.Setenv("VISION_EXTRACTION_LIMIT_PAGES", "")
	assert.Equal(t, 3, visionExtractionLimitPages())
	t.Setenv("VISION_EXTRACTION_LIMIT_PAGES", "0")
	assert.Equal(t, 0, visionExtractionLimitPages())
	t.Setenv("VISION_EXTRACTION_LIMIT_PAGES", "-2")
	assert.Equal(t, 3, visionExtractionLimitPages())
}

func TestValidateWorkflowVisionConfig(t *testing.T) {
	on := true
	wf := WorkflowConfig{VisionExtraction: &on}
	assert.Error(t, validateWorkflowVisionConfig(&App{}, wf))
	assert.NoError(t, validateWorkflowVisionConfig(&App{VisionLLM: &recordingVisionLLM{}}, wf))
	assert.NoError(t, validateWorkflowVisionConfig(&App{}, WorkflowConfig{}))
}

func TestGenerateSuggestionWithVisionExtraction(t *testing.T) {
	loadDefaultVisionTemplate(t)
	t.Setenv("VISION_EXTRACTION_ENABLED", "")
	t.Setenv("VISION_EXTRACTION_LIMIT_PAGES", "2")
	oldProvider := visionLlmProvider
	visionLlmProvider = "openai"
	t.Cleanup(func() { visionLlmProvider = oldProvider })

	client := &imageClient{dir: t.TempDir(), pages: 2, totalPages: 5}
	vision := &recordingVisionLLM{Response: `{"title":"Invoice March","tags":["INVOICE","nope"],"correspondent":"vendor","document_type":"Invoice","created_date":"2026/03/01"}`}
	// The text LLM must not be called: it fails the document if it is.
	textLLM := &mockLLM{Error: errors.New("text LLM must not be called")}
	app := &App{Client: client, LLM: textLLM, VisionLLM: vision}

	on := true
	wf := &WorkflowConfig{ID: "vision", Name: "Vision", TriggerTag: "paperless-gpt-vision", VisionExtraction: &on}
	req := allFieldsRequest()
	req.Workflow = wf
	req.Documents = []Document{{ID: 42, Title: "scan_42"}}

	gc, err := app.prepareSuggestionGenerationContext(context.Background(), req)
	require.NoError(t, err)
	suggestion, err := app.generateSingleDocumentSuggestion(context.Background(), req, req.Documents[0], gc, logrus.NewEntry(logrus.New()))
	require.NoError(t, err)

	assert.Equal(t, 1, vision.Calls)
	assert.Equal(t, 2, client.gotLimit)
	assert.Equal(t, "Invoice March", suggestion.SuggestedTitle)
	assert.Equal(t, []string{"invoice"}, suggestion.SuggestedTags)
	assert.Equal(t, "Vendor", suggestion.SuggestedCorrespondent)
	assert.Equal(t, "Invoice", suggestion.SuggestedDocumentType)
	assert.Equal(t, "2026-03-01", suggestion.SuggestedCreatedDate)

	// One message: the two page images first, then the prompt.
	require.Len(t, vision.Messages, 1)
	parts := vision.Messages[0].Parts
	require.Len(t, parts, 3)
	img, ok := parts[0].(llms.ImageURLContent)
	require.True(t, ok, "page images go first as image parts")
	assert.True(t, strings.HasPrefix(img.URL, "data:image/jpeg;base64,"))
	prompt, ok := parts[2].(llms.TextContent)
	require.True(t, ok)
	assert.Contains(t, prompt.Text, "2 of 5 page(s)")
	assert.Contains(t, prompt.Text, "- Vendor")
	assert.NotContains(t, prompt.Text, "Never use these", "an unset blacklist adds no line")

	// Temporary page images are removed.
	for _, p := range client.paths {
		_, statErr := os.Stat(p)
		assert.True(t, os.IsNotExist(statErr), "page image %s left behind", p)
	}
}

func TestGenerateSuggestionVisionFailureFailsDocument(t *testing.T) {
	loadDefaultVisionTemplate(t)
	client := &imageClient{dir: t.TempDir(), pages: 1, totalPages: 1}
	app := &App{Client: client, LLM: &mockLLM{}, VisionLLM: &recordingVisionLLM{Response: "sorry, no JSON here"}}
	on := true
	req := GenerateSuggestionsRequest{GenerateTitles: true, Workflow: &WorkflowConfig{ID: "v", TriggerTag: "t", VisionExtraction: &on}}
	_, err := app.generateSingleDocumentSuggestion(context.Background(), req, Document{ID: 1}, suggestionGenerationContext{}, logrus.NewEntry(logrus.New()))
	assert.ErrorContains(t, err, "no JSON object")
}

func TestGenerateSuggestionWithoutVisionUsesTextPath(t *testing.T) {
	t.Setenv("VISION_EXTRACTION_ENABLED", "")
	oldLimit := tokenLimit
	tokenLimit = 0 // other tests change the global token limit
	t.Cleanup(func() { tokenLimit = oldLimit })
	vision := &recordingVisionLLM{}
	app := &App{Client: &mockPaperlessClient{}, LLM: &mockLLM{Response: "Text title"}, VisionLLM: vision}
	templateMutex.Lock()
	oldTitle := titleTemplate
	titleTemplate = template.Must(template.New("title").Parse("Title for {{.Content}}"))
	templateMutex.Unlock()
	t.Cleanup(func() { templateMutex.Lock(); titleTemplate = oldTitle; templateMutex.Unlock() })

	req := GenerateSuggestionsRequest{GenerateTitles: true}
	suggestion, err := app.generateSingleDocumentSuggestion(context.Background(), req, Document{ID: 1, Content: "hello"}, suggestionGenerationContext{}, logrus.NewEntry(logrus.New()))
	require.NoError(t, err)
	assert.Equal(t, "Text title", suggestion.SuggestedTitle)
	assert.Equal(t, 0, vision.Calls)
}
