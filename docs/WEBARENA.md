# Running WebArena through jevbench

WebArena is the most widely cited execution-based web-agent benchmark. Running a subset of it through the same harness gives your results external comparability. The core suite can't provide that.

**Status:** the loader and evaluator mapping are implemented and unit-tested against WebArena-format configs. They have **not** been run against a live WebArena deployment from this repo. Do a small pilot first, and check a few tasks by hand.

## 1. Host WebArena

Follow the official WebArena environment setup (Docker images for the shopping, shopping admin, Reddit-style forum, GitLab, map and Wikipedia sites). The sites need tens of GB of disk and a machine that can run several containers. A cloud VM is the usual choice. Generate the per-task config files and the login `storage_state` files with WebArena's own scripts.

## 2. Point jevbench at it

Create `resources/webarena.json`:

```json
{
  "config_dir": "/path/to/webarena/config_files",
  "auth_dir": "/path/to/webarena/.auth",
  "sites": {
    "__SHOPPING__": "http://<host>:7770",
    "__SHOPPING_ADMIN__": "http://<host>:7780/admin",
    "__REDDIT__": "http://<host>:9999",
    "__GITLAB__": "http://<host>:8023",
    "__MAP__": "http://<host>:3000",
    "__WIKIPEDIA__": "http://<host>:8888",
    "__HOMEPAGE__": "http://<host>:4399"
  },
  "task_ids": []
}
```

```bash
./jb tasks --suite webarena --webarena-config resources/webarena.json      # what is supported
./jb run --suite webarena --webarena-config resources/webarena.json \
  --techniques baseline my_technique --sample 50 --trials 3 --max-steps 30 --out results/webarena-pilot
```

## 3. What is and isn't supported

| WebArena evaluator | Here |
|---|---|
| `url_match` | Supported: same path, and the reference query parameters must be present |
| `program_html` with JS locators, or empty (full page) | Supported, including checks at other URLs (opened in a fresh tab in the same browser context) |
| `program_html` with `func:` helpers | Unsupported (needs WebArena's Python helpers): excluded |
| `string_match` `exact_match` / `must_include` | Supported through the Option-B answer step (identical for every technique) |
| `string_match` `fuzzy_match` | Unsupported (needs WebArena's LLM grader): excluded |

Use the same step limit as WebArena (`--max-steps 30`) when you compare with published results. Even then, published numbers come from different agents and prompts. What carries over directly is the **comparison between your techniques**.

## 4. State resets

Tasks with `require_reset: true` modify shared site state, and the campaign prints a warning for them. Either reset the deployment between trial blocks (for example, restart the containers from their snapshots) or exclude those tasks with `--tasks`. Cookies from `storage_state` are loaded into each episode's isolated browser context.
