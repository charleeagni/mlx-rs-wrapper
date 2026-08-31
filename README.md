# mlx-rs-wrapper

Local reusable MLX wrapper with a shared Rust API and CLI interface.

## Workspace

- `local-llm-core`: shared request/response and stable error contract.
- `local-llm-runtime-mlx`: model resolution + architecture adapter + MLX inference runtime.
- `local-llm-cli`: `local-llm run` command that uses the same runtime path as Rust API calls.

## Public Interfaces

Rust API:

```rust
use local_llm_runtime_mlx::run;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = run(
        "You are a strict parser.",
        "Extract a JSON summary.",
        "raw text input",
        "/path/to/local/model-or-hf-repo-id",
    )?;
    println!("{output}");
    Ok(())
}
```

CLI:

```bash
cargo run -p local-llm-cli -- \
  run \
  --system-prompt "You are a strict parser." \
  --prompt "Extract a JSON summary." \
  --data "raw text input" \
  --model "mlx-community/Mistral-7B-v0.1-4bit"
```

The binary name is `local-llm`.

## Input Contract (v1)

Exactly four required inputs are accepted:

1. `system_prompt`
2. `prompt`
3. `data`
4. `model`

All four are required and validated as non-empty.

## Model Resolution

- If `model` points to an existing local directory, local artifacts are used.
- Otherwise `model` is treated as a Hugging Face repo ID and resolved with `hf-hub`.
- Runtime currently supports one architecture family for v1: Mistral (`model_type` contains `mistral`).

## Stable Error Codes

- `MODEL_RESOLUTION_FAILED`
- `MODEL_LOAD_FAILED`
- `UNSUPPORTED_MODEL_ARCH`
- `INFERENCE_FAILED`
- `INVALID_INPUT`

## Runtime Notes

- Output is plain generated text only.
- No generation parameters are part of the public v1 interface.
- Inference runs in pure Rust using `mlx-rs` (Mistral graph adapted from `mlx-rs/examples/mistral`).
- Build/runtime requires Apple MLX prerequisites (Xcode + Metal Toolchain on macOS).
- If `xcode-select` points to Command Line Tools, run with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.

## Verify

```bash
cargo test --all
```
