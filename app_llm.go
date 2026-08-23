package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	_ "image/jpeg"

	"github.com/sirupsen/logrus"
	"github.com/tmc/langchaingo/llms"
)

// extractMetadataWithVLM replaces all individual text prompts with a single multimodal image prompt
func (app *App) extractMetadataWithVLM(
	ctx context.Context,
	images [][]byte,
	tagsMap map[string]int, // Update based on your Paperless Client return type
	corrsMap map[string]int, // Update based on your Paperless Client return type
	types []DocumentType, // Update based on your Paperless Client return type
	logger *logrus.Entry) (*VLMExtractionResult, error) {

	tags := []MetaItem{}
	for name, id := range tagsMap {
		tags = append(tags, MetaItem{name, id})
	}

	corrs := []MetaItem{}
	for name, id := range corrsMap {
		corrs = append(corrs, MetaItem{name, id})
	}

	// Inside this function, execute the template:
	templateData := map[string]interface{}{
		"CurrentDate":    time.Now().Format("2006-01-02"),
		"Tags":           tags,
		"Correspondents": corrs,
		"DocumentTypes":  types,
	}

	// 2. Execute the single VLM template (ensure vlmTemplate is loaded in main.go)
	var promptBuffer bytes.Buffer
	err := vlmTemplate.Execute(&promptBuffer, templateData)
	if err != nil {
		logger.Errorf("Error executing VLM template: %v", err)
		return nil, fmt.Errorf("error executing VLM template: %v", err)
	}

	systemPrompt := promptBuffer.String()
	logger.Debugf("VLM extraction prompt: %s", systemPrompt)

	// 3. Make the Multimodal VLM Call using LangChainGo
	// 1. Initialize the parts array with just your text prompt
	parts := []llms.ContentPart{
		llms.TextContent{
			Text: systemPrompt,
		},
	}

	// 2. Loop through your images and append each one to the parts array

	// Dynamically append each page to the prompt
	for i, imgBytes := range images {
		logger.Debugf("Appending page %d to VLM context", i+1)

		// 1. Manually encode the raw image bytes to a base64 string
		base64Data := base64.StdEncoding.EncodeToString(imgBytes)

		// 2. Format it as a standard Data URI
		dataURI := fmt.Sprintf("data:image/jpeg;base64,%s", base64Data)

		// 3. Force LangChainGo to use the "image_url" type
		parts = append(parts, llms.ImageURLContent{
			URL: dataURI,
		})
	}

	// 3. Pass the fully assembled parts array into GenerateContent
	completion, err := app.LLM.GenerateContent(ctx, []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: parts,
		},
	})

	if err != nil {
		logger.Errorf("Error getting response from VLM: %v", err)
		return nil, fmt.Errorf("error getting response from VLM: %v", err)
	}

	// 4. Clean and parse the JSON response
	response := stripReasoning(completion.Choices[0].Content)
	response = stripMarkdown(response)
	logger.Debugf("Raw VLM JSON Response: %s", response)

	var result VLMExtractionResult
	err = json.Unmarshal([]byte(response), &result)
	if err != nil {
		logger.Errorf("Failed to unmarshal VLM JSON: %v. Response was: %s", err, response)
		return nil, fmt.Errorf("failed to unmarshal JSON: %v", err)
	}

	return &result, nil
}

type MetaItem struct {
	Name string
	ID   int
}

// generateDocumentSuggestions processes documents using the single-pass VLM workflow
func (app *App) generateDocumentSuggestions(ctx context.Context, suggestionRequest GenerateSuggestionsRequest, logger *logrus.Entry) ([]DocumentSuggestion, error) {

	// Fetch available tags. Modify this depending on how your Paperless API client returns them.
	// We need a map of Name -> ID to pass to the VLM template.
	_, err := app.Client.GetAllTags(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch available tags: %v", err)
	}

	documents := suggestionRequest.Documents
	documentSuggestions := []DocumentSuggestion{}

	var wg sync.WaitGroup
	var mu sync.Mutex
	errorsList := make([]error, 0)

	// ... [the for i := range documents loop begins here] ...
	for i := range documents {
		wg.Add(1)
		go func(doc Document) {
			defer wg.Done()
			documentID := doc.ID
			docLogger := documentLogger(documentID)
			startTime := time.Now()

			// Download images centrally (returns a list of temporary file paths)
			docLogger.Printf("Downloading images for Document ID %d via VLM...", documentID)
			imagePaths, _, err := app.Client.DownloadDocumentAsImages(ctx, documentID, limitOcrPages)
			if err != nil {
				mu.Lock()
				errorsList = append(errorsList, fmt.Errorf("Document %d: failed to download images: %v", documentID, err))
				mu.Unlock()
				docLogger.Errorf("Error downloading images for document %d: %v", documentID, err)
				return
			}

			// 2. Read the files into memory and clean up the disk
			var imageBytes [][]byte
			for _, path := range imagePaths {
				data, readErr := os.ReadFile(path)
				if readErr != nil {
					docLogger.Errorf("Failed to read image file %s: %v", path, readErr)
					continue
				}
				imageBytes = append(imageBytes, data)

				// CRITICAL: Delete the temp file so your Proxmox drive doesn't fill up!
				os.Remove(path)
			}
			// 3. Prepare the data for the VLM prompt
			// We fetch the latest metadata fresh for every document process
			tags, _ := app.Client.GetAllTags(ctx)
			corrs, _ := app.Client.GetAllCorrespondents(ctx)
			types, _ := app.Client.GetAllDocumentTypes(ctx)
			// 3. Execute the single-pass VLM extraction using the loaded bytes

			vlmResult, err := app.extractMetadataWithVLM(ctx, imageBytes, tags, corrs, types, docLogger)

			if err != nil {
				mu.Lock()
				errorsList = append(errorsList, fmt.Errorf("Document %d: %v", documentID, err))
				mu.Unlock()
				docLogger.Errorf("Error processing document %d: %v", documentID, err)
				return // <--- CRITICAL: Make sure this return is here so it doesn't crash on the next line!
			}

			// 3. Map the VLM JSON result to the DocumentSuggestion struct expected by the
			// frontend, honoring which fields the caller actually asked to generate. The VLM
			// itself always extracts everything in one pass (splitting it into per-field calls
			// would defeat the point of the single-pass design), so filtering happens here.
			mu.Lock()
			suggestion := DocumentSuggestion{
				ID:               documentID,
				OriginalDocument: doc,
				RemoveTags:       []string{autoTag},
			}
			if suggestionRequest.GenerateTitles {
				suggestion.SuggestedTitle = vlmResult.Title
			}
			if suggestionRequest.GenerateCorrespondents {
				suggestion.SuggestedCorrespondent = vlmResult.Correspondent
			}
			if suggestionRequest.GenerateCreatedDate {
				suggestion.SuggestedCreatedDate = vlmResult.CreatedDate
			}
			if suggestionRequest.GenerateDocumentTypes {
				suggestion.SuggestedDocumentType = vlmResult.DocumentType
			}
			if suggestionRequest.GenerateTags {
				suggestion.SuggestedTags = vlmResult.Tags
			}

			documentSuggestions = append(documentSuggestions, suggestion)
			mu.Unlock()

			elapsed := time.Since(startTime)
			runtime := time.Unix(0, elapsed.Nanoseconds()).UTC()
			docLogger.Printf("Document %d processed successfully via VLM. Runtime: %s",
				documentID, runtime.Format("15:04:05"))
		}(documents[i])
	}
	wg.Wait()

	if len(errorsList) > 0 {
		return nil, errorsList[0] // Return the first error encountered
	}

	return documentSuggestions, nil
}

// getTodayDate returns the current date in YYYY-MM-DD format
func getTodayDate() string {
	return time.Now().Format("2006-01-02")
}

// stripReasoning removes the reasoning from the content indicated by <think> and </think> tags.
func stripReasoning(content string) string {
	reasoningStart := strings.Index(content, "<think>")
	if reasoningStart != -1 {
		reasoningEnd := strings.Index(content, "</think>")
		if reasoningEnd != -1 {
			content = content[:reasoningStart] + content[reasoningEnd+len("</think>"):]
		}
	}
	return strings.TrimSpace(content)
}

// stripMarkdown removes the markdown code block from the content.
func stripMarkdown(content string) string {
	if strings.HasPrefix(content, "```json") {
		content = strings.TrimPrefix(content, "```json")
		content = strings.TrimSuffix(content, "```")
	} else if strings.HasPrefix(content, "```") {
		content = strings.TrimPrefix(content, "```")
		content = strings.TrimSuffix(content, "```")
	}
	return strings.TrimSpace(content)
}
