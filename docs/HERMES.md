# Running on Hermes Agent

[Hermes Agent](https://github.com/NousResearch/hermes-agent) is made by Nous Research (MIT licence). Install it from their repository, then configure a **separate** Hermes home for Jarvis, so that your personal agent keeps its tools and this one has none.

`$HERMES_HOME/config.yaml`:

```yaml
model:                          # any model Hermes supports
  provider: custom
  base_url: http://127.0.0.1:3150/v1
  default: your-model
platform_toolsets:
  api_server: []
agent:
  disabled_toolsets: [mobile_device]
memory:
  memory_enabled: false
  user_profile_enabled: false
```

`$HERMES_HOME/.env`:

```bash
API_SERVER_ENABLED=true
API_SERVER_KEY=<a long random string>
```

Start it with `hermes gateway run`, then:

```bash
export JARVIS_PROVIDER=hermes HERMES_API_KEY=<the same string>
uv run jarvis doctor            # refuses if Hermes still has tools of its own
uv run jarvis chat "What is on my calendar tomorrow?"
uv run jarvis eval --out reports/hermes
```

`--sample N` runs only the first N cases of each category, which helps with a slow local model.
