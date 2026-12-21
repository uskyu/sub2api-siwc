package service

import (
	"context"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
)

// OpenAISIWCUnsupportedCapabilityReason marks a request the SIWC route cannot
// serve (unsupported tools / input items / content) that should be retried on
// the group's non-SIWC accounts instead of returning the upstream 400. Which
// account handles the retry is decided by normal priority scheduling: an
// upstream gateway account (New API / Sub2API) or a local Codex OAuth account.
const OpenAISIWCUnsupportedCapabilityReason GatewayFailureReason = "openai_siwc_unsupported_capability"

type openAISIWCRouteState struct {
	requireCodex bool
}

type openAISIWCRouteKey struct{}

// WithOpenAISIWCRoute attaches the SIWC routing state for one request. The
// state is shared by pointer so every derived context (selection, failover,
// retries) observes later updates. Requests always try SIWC first; only an
// actual SIWC capability rejection marks the request SIWC-excluded for the
// remaining retries.
func WithOpenAISIWCRoute(ctx context.Context, body []byte) context.Context {
	if ctx == nil {
		return ctx
	}
	if _, ok := ctx.Value(openAISIWCRouteKey{}).(*openAISIWCRouteState); ok {
		return ctx
	}
	return context.WithValue(ctx, openAISIWCRouteKey{}, &openAISIWCRouteState{})
}

func openAISIWCRouteFrom(ctx context.Context) *openAISIWCRouteState {
	if ctx == nil {
		return nil
	}
	state, _ := ctx.Value(openAISIWCRouteKey{}).(*openAISIWCRouteState)
	return state
}

// OpenAIMarkRequireCodex excludes SIWC accounts from the rest of this request
// after a SIWC capability rejection. Remaining candidates (upstream gateway
// accounts and local Codex OAuth accounts) are chosen by normal priority.
func OpenAIMarkRequireCodex(ctx context.Context) {
	if state := openAISIWCRouteFrom(ctx); state != nil {
		state.requireCodex = true
	}
}

func OpenAIRequireCodex(ctx context.Context) bool {
	state := openAISIWCRouteFrom(ctx)
	return state != nil && state.requireCodex
}

// isSIWCUnsupportedCapabilityRejection recognizes OpenAI's SIWC capability
// rejections (current and legacy wording).
func isSIWCUnsupportedCapabilityRejection(account *Account, status int, body []byte) bool {
	if account == nil || !account.IsSIWCEnabled() || status != http.StatusBadRequest || len(body) == 0 || !gjson.ValidBytes(body) {
		return false
	}
	for _, path := range []string{
		"error.code", "error.type",
		"upstream_error.code", "upstream_error.type",
		"error.upstream_error.code", "error.upstream_error.type",
	} {
		if strings.EqualFold(strings.TrimSpace(gjson.GetBytes(body, path).String()), "subscription_sharing_unsupported_capability") {
			return true
		}
	}
	msg := strings.ToLower(strings.TrimSpace(gjson.GetBytes(body, "error.message").String()))
	if msg == "" {
		msg = strings.ToLower(strings.TrimSpace(gjson.GetBytes(body, "message").String()))
	}
	return strings.Contains(msg, "subscription sharing currently supports only") ||
		strings.Contains(msg, "subscription sharing supports text, image, and file input") ||
		strings.Contains(msg, "remove unsupported input items")
}

func isSIWCLocalUnsupportedCapabilityError(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "SIWC does not support this hosted tool") ||
		strings.Contains(msg, "SIWC namespaces support function/custom tools")
}

func (s *OpenAIGatewayService) siwcCapabilityFailover(c *gin.Context, account *Account, model string, body []byte, status int, headers http.Header, probeBody []byte) *UpstreamFailoverError {
	appendOpsUpstreamError(c, OpsUpstreamErrorEvent{
		ProxyID:            opsUpstreamProxyID(account),
		ProxyName:          opsUpstreamProxyName(account),
		Platform:           account.Platform,
		AccountID:          account.ID,
		AccountName:        account.Name,
		UpstreamStatusCode: status,
		UpstreamRequestID:  headers.Get("x-request-id"),
		Passthrough:        true,
		Kind:               "siwc_capability",
		Reason:             string(OpenAISIWCUnsupportedCapabilityReason),
		Message:            "SIWC route cannot serve this request; failing over to Codex",
	})
	return &UpstreamFailoverError{
		Stage:             GatewayFailureStageRequestCompatibility,
		Reason:            OpenAISIWCUnsupportedCapabilityReason,
		Scope:             GatewayFailureScopeRequest,
		NextAccountAction: NextAccountRetry,
		StatusCode:        status,
		ResponseBody:      probeBody,
		ResponseHeaders:   headers,
	}
}
