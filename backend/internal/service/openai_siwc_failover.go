package service

import (
	"context"
	"crypto/sha1"
	"encoding/hex"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
)

// OpenAISIWCUnsupportedCapabilityReason marks a request the SIWC route cannot
// serve (unsupported tools / input items / content) that should be retried on
// the group's non-SIWC accounts instead of returning the upstream 400. Which
// account handles the retry is decided by normal priority scheduling: an
// upstream gateway account (New API / Sub2API) or a local Codex OAuth account.
const OpenAISIWCUnsupportedCapabilityReason GatewayFailureReason = "openai_siwc_unsupported_capability"

const siwcCapabilityCacheTTL = 15 * time.Minute

type openAISIWCRouteState struct {
	requireCodex bool
	signature    string
}

type openAISIWCRouteKey struct{}

// WithOpenAISIWCRoute attaches the SIWC routing state for one request. The
// state is shared by pointer so every derived context (selection, failover,
// retries) observes later updates. Requests carrying capabilities SIWC cannot
// serve are marked SIWC-excluded up front and skip SIWC entirely.
func WithOpenAISIWCRoute(ctx context.Context, body []byte) context.Context {
	if ctx == nil {
		return ctx
	}
	if _, ok := ctx.Value(openAISIWCRouteKey{}).(*openAISIWCRouteState); ok {
		return ctx
	}
	state := &openAISIWCRouteState{
		requireCodex: OpenAIRequestRequiresCodex(body),
		signature:    siwcRequestSignature(body),
	}
	return context.WithValue(ctx, openAISIWCRouteKey{}, state)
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

func OpenAISIWCRequestSignature(ctx context.Context) string {
	state := openAISIWCRouteFrom(ctx)
	if state == nil {
		return ""
	}
	return state.signature
}

var siwcAllowedInputItemTypes = map[string]struct{}{
	"message": {}, "reasoning": {}, "function_call": {}, "function_call_output": {},
	"custom_tool_call": {}, "custom_tool_call_output": {}, "web_search_call": {},
	"additional_tools": {}, "compaction": {}, "compaction_trigger": {}, "configuration_update": {},
}

var siwcAllowedContentTypes = map[string]struct{}{
	"input_text": {}, "output_text": {}, "input_image": {}, "input_file": {},
	"refusal": {}, "summary_text": {}, "text": {}, "image_url": {}, "file": {},
}

var siwcAllowedToolTypes = map[string]struct{}{
	"function": {}, "custom": {}, "namespace": {}, "web_search": {}, "web_search_preview": {},
}

// OpenAIRequestRequiresCodex reports whether the request carries capabilities
// the SIWC route rejects (hosted tools, MCP/computer items, audio/video input,
// etc.) and should be routed directly to a Codex OAuth account.
func OpenAIRequestRequiresCodex(body []byte) bool {
	if len(body) == 0 || !gjson.ValidBytes(body) {
		return false
	}
	root := gjson.ParseBytes(body)
	requires := false
	scanTools := func(tools gjson.Result) {
		tools.ForEach(func(_, tool gjson.Result) bool {
			t := strings.ToLower(strings.TrimSpace(tool.Get("type").String()))
			if t == "" {
				return true
			}
			if _, ok := siwcAllowedToolTypes[t]; !ok {
				requires = true
				return false
			}
			if t == "namespace" {
				tool.Get("tools").ForEach(func(_, child gjson.Result) bool {
					ct := strings.ToLower(strings.TrimSpace(child.Get("type").String()))
					if _, ok := siwcAllowedToolTypes[ct]; !ok || ct == "namespace" {
						requires = true
						return false
					}
					return true
				})
			}
			return !requires
		})
	}
	scanContent := func(content gjson.Result) {
		content.ForEach(func(_, part gjson.Result) bool {
			pt := strings.ToLower(strings.TrimSpace(part.Get("type").String()))
			if pt != "" {
				if _, ok := siwcAllowedContentTypes[pt]; !ok {
					requires = true
					return false
				}
			}
			return true
		})
	}
	scanTools(root.Get("tools"))
	if requires {
		return true
	}
	root.Get("input").ForEach(func(_, item gjson.Result) bool {
		t := strings.ToLower(strings.TrimSpace(item.Get("type").String()))
		if t != "" {
			if _, ok := siwcAllowedInputItemTypes[t]; !ok {
				requires = true
				return false
			}
		}
		scanContent(item.Get("content"))
		return !requires
	})
	if requires {
		return true
	}
	root.Get("messages").ForEach(func(_, msg gjson.Result) bool {
		scanContent(msg.Get("content"))
		return !requires
	})
	return requires
}

func siwcRequestSignature(body []byte) string {
	if len(body) == 0 || !gjson.ValidBytes(body) {
		return ""
	}
	seen := map[string]struct{}{}
	add := func(prefix, value string) {
		value = strings.TrimSpace(strings.ToLower(value))
		if value != "" {
			seen[prefix+":"+value] = struct{}{}
		}
	}
	root := gjson.ParseBytes(body)
	add("model", root.Get("model").String())
	var walkTools func(tools gjson.Result)
	walkTools = func(tools gjson.Result) {
		tools.ForEach(func(_, tool gjson.Result) bool {
			add("tool", tool.Get("type").String())
			if strings.EqualFold(tool.Get("type").String(), "namespace") {
				walkTools(tool.Get("tools"))
			}
			return true
		})
	}
	walkTools(root.Get("tools"))
	root.Get("input").ForEach(func(_, item gjson.Result) bool {
		add("item", item.Get("type").String())
		item.Get("content").ForEach(func(_, part gjson.Result) bool {
			add("content", part.Get("type").String())
			return true
		})
		return true
	})
	root.Get("messages").ForEach(func(_, msg gjson.Result) bool {
		add("role", msg.Get("role").String())
		msg.Get("content").ForEach(func(_, part gjson.Result) bool {
			add("content", part.Get("type").String())
			return true
		})
		return true
	})
	keys := make([]string, 0, len(seen))
	for k := range seen {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	sum := sha1.Sum([]byte(strings.Join(keys, "|")))
	return hex.EncodeToString(sum[:8])
}

type siwcCapabilityCache struct {
	mu    sync.RWMutex
	until map[string]time.Time
}

var siwcRejectedCapabilities = &siwcCapabilityCache{}

func siwcCapabilityCacheKey(accountID int64, model, sig string) string {
	return fmt.Sprintf("%d|%s|%s", accountID, strings.ToLower(strings.TrimSpace(model)), sig)
}

func (c *siwcCapabilityCache) remember(accountID int64, model, sig string) {
	if sig == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.until == nil {
		c.until = make(map[string]time.Time, 64)
	}
	if len(c.until) > 4096 {
		now := time.Now()
		for k, v := range c.until {
			if now.After(v) {
				delete(c.until, k)
			}
		}
	}
	c.until[siwcCapabilityCacheKey(accountID, model, sig)] = time.Now().Add(siwcCapabilityCacheTTL)
}

func (c *siwcCapabilityCache) blocked(accountID int64, model, sig string) bool {
	if sig == "" {
		return false
	}
	c.mu.RLock()
	until, ok := c.until[siwcCapabilityCacheKey(accountID, model, sig)]
	c.mu.RUnlock()
	return ok && time.Now().Before(until)
}

func siwcCapabilityBlockedForRequest(account *Account, model string, ctx context.Context) bool {
	if account == nil || !account.IsSIWCEnabled() {
		return false
	}
	sig := OpenAISIWCRequestSignature(ctx)
	if sig == "" {
		return false
	}
	return siwcRejectedCapabilities.blocked(account.ID, model, sig)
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
	if sig := siwcRequestSignature(body); sig != "" {
		siwcRejectedCapabilities.remember(account.ID, model, sig)
	}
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
