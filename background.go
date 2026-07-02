package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"
)

// This is our interface, allowing us to enable proper testing
type BackgroundProcessor interface {
	processAutoOcrTagDocuments(ctx context.Context) (int, error)
	processAutoTagDocuments(ctx context.Context) (int, error)
	isOcrEnabled() bool
}

// Start our background tasks in a goroutine
func StartBackgroundTasks(ctx context.Context, app BackgroundProcessor) {
	go func() {
		minBackoffDuration := 10 * time.Second
		maxBackoffDuration := time.Hour
		pollingInterval := 10 * time.Second

		backoffDuration := minBackoffDuration

		for {
			select {
			case <-ctx.Done():
				log.Infoln("Background tasks shutting down")
				return
			default: // needed to make this non-blocking
			}

			processedCount, err := func() (count int, err error) {
				count = 0

				// Run VLM processing for OCR tagged documents first
				ocrCount, err := app.processAutoOcrTagDocuments(ctx)
				if err != nil {
					return 0, fmt.Errorf("error in processAutoOcrTagDocuments: %w", err)
				}
				count += ocrCount

				// Run VLM processing for auto tagged documents
				autoCount, err := app.processAutoTagDocuments(ctx)
				if err != nil {
					return 0, fmt.Errorf("error in processAutoTagDocuments: %w", err)
				}
				count += autoCount

				return count, nil
			}()

			if err != nil {
				log.Errorf("Error in background tagging: %v", err)
				time.Sleep(backoffDuration)

				// Exponential backoff logic
				backoffDuration *= 2
				if backoffDuration > maxBackoffDuration {
					log.Warnf("Max backoff duration reached. Using %v", maxBackoffDuration)
					backoffDuration = maxBackoffDuration
				}
			} else {
				// Reset backoff when processing succeeds
				backoffDuration = minBackoffDuration
			}

			// If nothing was processed, pause before next cycle
			if processedCount == 0 {
				time.Sleep(pollingInterval)
			}
		}
	}()
}

// processAutoTagDocuments handles the background auto-tagging of documents using VLM single-pass workflow
func (app *App) processAutoTagDocuments(ctx context.Context) (int, error) {
	documents, err := app.Client.GetDocumentsByTag(ctx, autoTag, 25)
	if err != nil {
		return 0, fmt.Errorf("error fetching documents with autoTag: %w", err)
	}

	if len(documents) == 0 {
		log.Debugf("No documents with tag %s found", autoTag)
		return 0, nil // No documents to process
	}

	// Refresh the custom fields cache before processing, as we have documents
	refreshCustomFieldsCache(app.Client)

	log.Debugf("Found at least %d remaining documents with tag %s for VLM processing", len(documents), autoTag)

	var errs []error
	processedCount := 0

	for _, docSummary := range documents {
		docLogger := documentLogger(docSummary.ID)
		docLogger.Info("Processing document for auto-tagging via VLM")

		// Get the full document details
		document, err := app.Client.GetDocument(ctx, docSummary.ID)
		if err != nil {
			err = fmt.Errorf("error fetching full details for document %d: %w", docSummary.ID, err)
			docLogger.Error(err.Error())
			errs = append(errs, err)
			continue
		}

		// Skip documents that have the autoOcrTag to avoid duplicate processing in this cycle
		if slices.Contains(document.Tags, autoOcrTag) {
			log.Debugf("Skipping document %d as it has the OCR tag %s", document.ID, autoOcrTag)
			continue
		}

		err = app.processDocumentWithVLM(ctx, document, autoTag)
		if err != nil {
			err = fmt.Errorf("VLM processing failed for document %d: %w", document.ID, err)
			docLogger.Error(err.Error())
			errs = append(errs, err)
			continue
		}

		docLogger.Info("Successfully processed document via VLM")
		processedCount++
	}

	if len(errs) > 0 {
		return processedCount, errors.Join(errs...)
	}

	return processedCount, nil
}

// processAutoOcrTagDocuments handles the background auto-tagging of OCR documents using VLM single-pass workflow
func (app *App) processAutoOcrTagDocuments(ctx context.Context) (int, error) {
	documents, err := app.Client.GetDocumentsByTag(ctx, autoOcrTag, 25)
	if err != nil {
		return 0, fmt.Errorf("error fetching documents with autoOcrTag: %w", err)
	}

	if len(documents) == 0 {
		log.Debugf("No documents with tag %s found", autoOcrTag)
		return 0, nil
	}

	log.Debugf("Found %d documents with tag %s for VLM processing", len(documents), autoOcrTag)

	successCount := 0
	var errs []error

	for _, docSummary := range documents {
		docLogger := documentLogger(docSummary.ID)
		docLogger.Info("Processing document for OCR via VLM")

		// Get the full document details
		document, err := app.Client.GetDocument(ctx, docSummary.ID)
		if err != nil {
			err = fmt.Errorf("error fetching full details for document %d: %w", docSummary.ID, err)
			docLogger.Error(err.Error())
			errs = append(errs, err)
			continue
		}

		err = app.processDocumentWithVLM(ctx, document, autoOcrTag)
		if err != nil {
			err = fmt.Errorf("VLM processing failed for document %d: %w", document.ID, err)
			docLogger.Error(err.Error())
			errs = append(errs, err)
			continue
		}

		docLogger.Info("Successfully processed document OCR via VLM")
		successCount++
	}

	if len(errs) > 0 {
		return successCount, errors.Join(errs...)
	}

	return successCount, nil
}
