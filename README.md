# Together AI for Hermes

Install the provider and select **Together AI** in the model picker:

```sh
hermes plugins install Nutlope/hermes-together-provider
hermes model
```

Enter your [Together API key](https://api.together.ai/settings/api-keys) when prompted, or set `TOGETHER_API_KEY`. To chat directly:

```sh
hermes chat --provider together --model deepseek-ai/DeepSeek-V4.1-Flash
```

Hermes sends the key, model-list requests, prompts, and tool calls and results to `https://api.together.ai/v1`, or to the endpoint you configure with `TOGETHER_BASE_URL`. Inference is billed to your Together account.

Based on [Pepijn Devos's Together provider](https://github.com/pepijndevos/hermes-together-provider). [MIT license](LICENSE).
