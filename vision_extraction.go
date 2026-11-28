package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"text/template"

	"paperless-gpt/internal/textsanitize"
	"paperless-gpt/sanitize"

	"github.com/sirupsen/logrus"
	"github.com/tmc/langchaingo/llms"
)

// Vision extraction: the vision LLM looks at the page images and returns
// title, tags, correspondent, document type and created date in one call.
// No OCR text is needed first. The answer goes through the same checks as
// the text path (existing tags only unless CREATE_NEW_TAGS, document types
// from the list, YYYY-MM-DD dates).

const defaultVisionExtractionLimitPages = 3

// visionExtractionEnabled is the global default (VISION_EXTRACTION_ENABLED)
// that a workflow inherits when it does not set vision_extraction.
func visionExtractionEnabled() bool {
	return strings.EqualFold(strings.TrimSpace(os.Getenv("VISION_EXTRACTION_ENABLED")), "true")
}

// visionExtractionLimitPages is how many pages are sent to the vision LLM
// (VISION_EXTRACTION_LIMIT_PAGES, default 3; 0 = all pages). The first pages
// carry the metadata, and every page costs context.
func visionExtractionLimitPages() int {
	raw := strings.TrimSpace(os.Getenv("VISION_EXTRACTION_LIMIT_PAGES"))
	if raw == "" {
		return defaultVisionExtractionLimitPages
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		log.Warnf("Invalid VISION_EXTRACTION_LIMIT_PAGES %q, using %d", raw, defaultVisionExtractionLimitPages)
		return defaultVisionExtractionLimitPages
	}
	return n
}

// wantsVisionExtraction resolves the workflow setting over the global one.
func wantsVisionExtraction(wf *WorkflowConfig) bool {
	if wf != nil && wf.VisionExtraction != nil {
		return *wf.VisionExtraction
	}
	return visionExtractionEnabled()
}

// validateWorkflowVisionConfig rejects a workflow that turns vision
// extraction on while no vision LLM is configured.
func validateWorkflowVisionConfig(app *App, wf WorkflowConfig) error {
	if wf.VisionExtraction == nil || !*wf.VisionExtraction {
		return nil
	}
	if app != nil && app.VisionLLM == nil {
		return fmt.Errorf("vision_extraction needs a vision LLM (VISION_LLM_PROVIDER and VISION_LLM_MODEL), but none is configured")
	}
	return nil
}

// nonEmpty drops blank entries (CORRESPONDENT_BLACK_LIST="" splits to [""]).
func nonEmpty(in []string) []string {
	var out []string
	for _, s := range in {
		if s = strings.TrimSpace(s); s != "" {
			out = append(out, s)
		}
	}
	return out
}

// visionExtractionResult is the JSON the vision prompt asks for.
type visionExtractionResult struct {
	Title         string   `json:"title"`
	Tags          []string `json:"tags"`
	Correspondent string   `json:"correspondent"`
	DocumentType  string   `json:"document_type"`
	CreatedDate   string   `json:"created_date"`
}

// visionImagePart wraps one JPEG page in the form the vision provider takes.
// Same mapping as the LLM OCR provider.
func visionImagePart(provider string, jpeg []byte) llms.ContentPart {
	switch strings.ToLower(provider) {
	case "openai", "mistral":
		return llms.ImageURLPart("data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpeg))
	default:
		return llms.BinaryPart("image/jpeg", jpeg)
	}
}

// getVisionExtraction renders the page images of a document, sends them with
// the vision prompt to the vision LLM in one call, and returns the checked
// result. Fields the request does not ask for are left empty.
func (app *App) getVisionExtraction(
	ctx context.Context,
	doc Document,
	req GenerateSuggestionsRequest,
	gc suggestionGenerationContext,
	logger *logrus.Entry,
	tmplOverride *template.Template,
) (visionExtractionResult, error) {
	if app.VisionLLM == nil {
		return visionExtractionResult{}, fmt.Errorf("vision extraction needs a vision LLM (VISION_LLM_PROVIDER and VISION_LLM_MODEL)")
	}

	templateMutex.RLock()
	activeTmpl := visionExtractionTemplate
	templateMutex.RUnlock()
	if tmplOverride != nil {
		activeTmpl = tmplOverride
	}
	if activeTmpl == nil {
		return visionExtractionResult{}, fmt.Errorf("vision extraction prompt is not loaded")
	}

	availableTags := removeSystemTags(gc.availableTagNames)
	correspondents := filterCorrespondentsForPrompt(gc.availableCorrespondentNames, sanitize.Sanitize(doc.Content), doc.Title, correspondentPromptLimit)

	imagePaths, totalPages, err := app.Client.DownloadDocumentAsImages(ctx, doc.ID, visionExtractionLimitPages())
	defer func() {
		for _, p := range imagePaths {
			if rmErr := os.Remove(p); rmErr != nil {
				logger.WithError(rmErr).WithField("image_path", p).Warn("Failed to remove temporary image file")
			}
		}
	}()
	if err != nil {
		return visionExtractionResult{}, fmt.Errorf("error rendering page images: %w", err)
	}
	if len(imagePaths) == 0 {
		return visionExtractionResult{}, fmt.Errorf("document has no pages to look at")
	}

	templateData := map[string]interface{}{
		"Language":                getLikelyLanguage(),
		"Today":                   getTodayDate(),
		"Title":                   doc.Title,
		"OriginalTags":            doc.Tags,
		"AvailableTags":           availableTags,
		"AvailableCorrespondents": correspondents,
		"AvailableDocumentTypes":  gc.availableDocumentTypeNames,
		"BlackList":               nonEmpty(correspondentBlackList),
		"CreateNewTags":           createNewTags,
		"GenerateTitle":           req.GenerateTitles,
		"GenerateTags":            req.GenerateTags,
		"GenerateCorrespondent":   req.GenerateCorrespondents,
		"GenerateDocumentType":    req.GenerateDocumentTypes && len(gc.availableDocumentTypeNames) > 0,
		"GenerateCreatedDate":     req.GenerateCreatedDate,
		"PageCount":               len(imagePaths),
		"TotalPages":              totalPages,
	}
	var promptBuffer bytes.Buffer
	if err := activeTmpl.Execute(&promptBuffer, templateData); err != nil {
		return visionExtractionResult{}, fmt.Errorf("error executing vision extraction template: %w", err)
	}
	prompt := promptBuffer.String()
	logger.Debugf("Vision extraction prompt: %s", prompt)

	parts := make([]llms.ContentPart, 0, len(imagePaths)+1)
	for _, p := range imagePaths {
		data, err := os.ReadFile(p)
		if err != nil {
			return visionExtractionResult{}, fmt.Errorf("error reading page image: %w", err)
		}
		parts = append(parts, visionImagePart(visionLlmProvider, data))
	}
	parts = append(parts, llms.TextPart(prompt))

	logger.Infof("Vision extraction: sending %d of %d page(s) to the vision LLM", len(imagePaths), totalPages)
	completion, err := app.VisionLLM.GenerateContent(ctx, []llms.MessageContent{
		{Role: llms.ChatMessageTypeHuman, Parts: parts},
	}, app.visionExtractionCallOptions()...)
	if err != nil {
		return visionExtractionResult{}, fmt.Errorf("error getting response from vision LLM: %w", err)
	}
	if completion == nil || len(completion.Choices) == 0 {
		return visionExtractionResult{}, fmt.Errorf("vision LLM returned no answer")
	}

	raw, err := parseVisionExtractionResponse(completion.Choices[0].Content)
	if err != nil {
		logger.Warnf("Vision LLM answer was not valid JSON: %s", truncateForLog(completion.Choices[0].Content, 500))
		return visionExtractionResult{}, err
	}
	return checkVisionExtraction(raw, req, gc, availableTags, doc, logger), nil
}

// visionExtractionCallOptions applies the VISION_LLM_* generation settings.
func (app *App) visionExtractionCallOptions() []llms.CallOption {
	var opts []llms.CallOption
	if v, err := strconv.Atoi(os.Getenv("VISION_LLM_MAX_TOKENS")); err == nil && v > 0 {
		opts = append(opts, llms.WithMaxTokens(v))
	}
	if v, err := strconv.ParseFloat(os.Getenv("VISION_LLM_TEMPERATURE"), 64); err == nil {
		opts = append(opts, llms.WithTemperature(v))
	}
	return opts
}

// parseVisionExtractionResponse finds the JSON object in a model answer. It
// tolerates reasoning blocks, code fences and text around the object.
func parseVisionExtractionResponse(content string) (visionExtractionResult, error) {
	cleaned := cleanLLMJSON(textsanitize.StripReasoning(content))
	var result visionExtractionResult
	if err := json.Unmarshal([]byte(cleaned), &result); err == nil {
		return result, nil
	}
	start := strings.Index(cleaned, "{")
	end := strings.LastIndex(cleaned, "}")
	if start < 0 || end <= start {
		return visionExtractionResult{}, fmt.Errorf("vision LLM answer has no JSON object")
	}
	if err := json.Unmarshal([]byte(cleaned[start:end+1]), &result); err != nil {
		return visionExtractionResult{}, fmt.Errorf("vision LLM answer is not valid JSON: %w", err)
	}
	return result, nil
}

// checkVisionExtraction applies the text path's rules to the model's answer
// and clears fields the request did not ask for.
func checkVisionExtraction(raw visionExtractionResult, req GenerateSuggestionsRequest, gc suggestionGenerationContext, availableTags []string, doc Document, logger *logrus.Entry) visionExtractionResult {
	var out visionExtractionResult

	if req.GenerateTitles {
		out.Title = strings.TrimSpace(strings.Trim(strings.TrimSpace(raw.Title), "\""))
		if out.Title == "" {
			out.Title = doc.Title
		}
	}

	if req.GenerateTags {
		out.Tags = filterSuggestedTags(raw.Tags, availableTags, doc.Tags)
	}

	if req.GenerateCorrespondents {
		out.Correspondent = strings.TrimSpace(raw.Correspondent)
		for _, blocked := range correspondentBlackList {
			if blocked != "" && strings.EqualFold(out.Correspondent, strings.TrimSpace(blocked)) {
				logger.Infof("Vision LLM suggested blacklisted correspondent %q, ignoring", out.Correspondent)
				out.Correspondent = ""
				break
			}
		}
		// Use the existing correspondent's spelling when only the case differs.
		for _, name := range gc.availableCorrespondentNames {
			if strings.EqualFold(out.Correspondent, name) {
				out.Correspondent = name
				break
			}
		}
	}

	if req.GenerateDocumentTypes {
		suggested := strings.TrimSpace(raw.DocumentType)
		for _, docType := range gc.availableDocumentTypeNames {
			if strings.EqualFold(suggested, docType) {
				out.DocumentType = docType
				break
			}
		}
		if out.DocumentType == "" && suggested != "" {
			logger.Warnf("Vision LLM suggested document type '%s' not found in available types, ignoring", suggested)
		}
	}

	if req.GenerateCreatedDate {
		out.CreatedDate = normalizeCreatedDate(strings.TrimSpace(raw.CreatedDate))
	}

	return out
}
