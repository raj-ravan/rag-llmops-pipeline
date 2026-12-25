# LLMOps practices

Track token usage per request and multiply by the model price to get cost. Input and output tokens are priced separately.

Latency should be reported as percentiles. The P95 latency is the value below which 95 percent of requests complete, and it exposes slow tail requests that an average hides.

Graceful degradation means returning a safe fallback answer when the model times out or when retrieval returns nothing, instead of raising an error to the user.

Version your evaluation results alongside the configuration that produced them so that you can show measurable gains from tuning retrieval parameters.
