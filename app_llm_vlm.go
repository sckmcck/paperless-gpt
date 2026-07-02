package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/tmc/langchaingo/llms"
)

// VLMProvider implements the llms.Model interface for any OpenAI-compatible vision language model API
type VLMProvider struct {
	baseURL string
	model   string
	apiKey  string
	client  *http.Client
}

// NewVLMProvider creates a new VLMProvider instance
func NewVLMProvider(baseURL, model, apiKey string) *VLMProvider {
	if baseURL == "" {
		baseURL = "http://localhost:8080/v1"
	}
	// Trim trailing slash
	baseURL = strings.TrimSuffix(baseURL, "/")

	if model == "" {
		model = "qwen"
	}

	return &VLMProvider{
		baseURL: baseURL,
		model:   model,
		apiKey:  apiKey,
		client: &http.Client{
			Timeout: 120 * time.Second,
		},
	}
}

// ProviderName returns the provider name
func (p *VLMProvider) ProviderName() string {
	return "vlm"
}

// Call implements the llms.Model interface
func (p *VLMProvider) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	resp, err := p.GenerateContent(ctx, []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: prompt},
			},
		},
	}, opts...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("empty choices returned")
	}
	return resp.Choices[0].Content, nil
}

// GenerateContent implements the llms.Model interface
func (p *VLMProvider) GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	type OpenAIImageURL struct {
		URL string `json:"url"`
	}

	type OpenAIContentPart struct {
		Type     string          `json:"type"`
		Text     string          `json:"text,omitempty"`
		ImageURL *OpenAIImageURL `json:"image_url,omitempty"`
	}

	type OpenAIChatMessage struct {
		Role    string      `json:"role"`
		Content interface{} `json:"content"`
	}

	type OpenAIChatRequest struct {
		Model    string              `json:"model"`
		Messages []OpenAIChatMessage `json:"messages"`
	}

	type OpenAIChatResponseChoice struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	}

	type OpenAIChatResponse struct {
		Choices []OpenAIChatResponseChoice `json:"choices"`
	}

	var reqMessages []OpenAIChatMessage

	for _, msg := range messages {
		// Determine role
		role := "user"
		switch msg.Role {
		case llms.ChatMessageTypeSystem:
			role = "system"
		case llms.ChatMessageTypeAI:
			role = "assistant"
		case llms.ChatMessageTypeHuman:
			role = "user"
		}

		// Check if we have any images
		hasImage := false
		for _, part := range msg.Parts {
			switch part.(type) {
			case llms.ImageURLContent, llms.BinaryContent:
				hasImage = true
			}
		}

		if !hasImage {
			// Concatenate all text parts
			var textBuilder strings.Builder
			for _, part := range msg.Parts {
				if tc, ok := part.(llms.TextContent); ok {
					textBuilder.WriteString(tc.Text)
				}
			}
			reqMessages = append(reqMessages, OpenAIChatMessage{
				Role:    role,
				Content: textBuilder.String(),
			})
		} else {
			// Handle multi-part content with images
			var parts []OpenAIContentPart
			for _, part := range msg.Parts {
				switch p := part.(type) {
				case llms.TextContent:
					parts = append(parts, OpenAIContentPart{
						Type: "text",
						Text: p.Text,
					})
				case llms.ImageURLContent:
					parts = append(parts, OpenAIContentPart{
						Type: "image_url",
						ImageURL: &OpenAIImageURL{
							URL: p.URL,
						},
					})
				case llms.BinaryContent:
					b64 := base64.StdEncoding.EncodeToString(p.Data)
					parts = append(parts, OpenAIContentPart{
						Type: "image_url",
						ImageURL: &OpenAIImageURL{
							URL: fmt.Sprintf("data:%s;base64,%s", p.MIMEType, b64),
						},
					})
				}
			}
			reqMessages = append(reqMessages, OpenAIChatMessage{
				Role:    role,
				Content: parts,
			})
		}
	}

	reqBody := OpenAIChatRequest{
		Model:    p.model,
		Messages: reqMessages,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request body: %w", err)
	}

	url := fmt.Sprintf("%s/chat/completions", p.baseURL)
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(jsonData))
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	if p.apiKey != "" {
		req.Header.Set("Authorization", fmt.Sprintf("Bearer %s", p.apiKey))
	}

	resp, err := p.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to send request to VLM API: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		bodyBytes, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("VLM API returned error status %d: %s", resp.StatusCode, string(bodyBytes))
	}

	var chatResp OpenAIChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil {
		return nil, fmt.Errorf("failed to decode response from VLM API: %w", err)
	}

	if len(chatResp.Choices) == 0 {
		return nil, fmt.Errorf("VLM API returned empty choices")
	}

	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{
			{
				Content: chatResp.Choices[0].Message.Content,
			},
		},
	}, nil
}
