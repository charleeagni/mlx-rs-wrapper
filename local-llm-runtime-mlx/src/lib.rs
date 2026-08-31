mod mistral;

use std::fs;
use std::path::{Path, PathBuf};

use hf_hub::api::sync::Api;
use local_llm_core::{
    INFERENCE_FAILED, MODEL_LOAD_FAILED, MODEL_RESOLUTION_FAILED, RunRequest, RunResponse,
    UNSUPPORTED_MODEL_ARCH, WrapperError, WrapperResult,
};
use mlx_rs::{
    Array, array,
    module::{Module, ModuleParametersExt},
    ops::indexing::{IndexOp, NewAxis, argmax_axis},
    random::categorical,
    transforms::eval,
};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::mistral::{Mistral, MistralInput, MistralOutput, ModelArgs};

const FILE_CONFIG: &str = "config.json";
const FILE_TOKENIZER: &str = "tokenizer.json";
const FILE_PARAMS: &str = "params.json";
const FILE_WEIGHTS: &str = "weights.safetensors";
const DEFAULT_MAX_TOKENS: usize = 128;
const DEFAULT_TEMPERATURE: f32 = 0.0;
const DEFAULT_TOKENS_PER_EVAL: usize = 16;
const DEFAULT_SEED: u64 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    LocalPath,
    HuggingFaceRepo,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifacts {
    pub model_dir: PathBuf,
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub params: PathBuf,
    pub weights: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    pub source: ModelSource,
    pub model_id: String,
    pub architecture: String,
    pub artifacts: ModelArtifacts,
}

pub trait ModelResolver: Send + Sync {
    fn resolve(&self, model: &str) -> WrapperResult<ResolvedModel>;
}

pub trait InferenceEngine: Send + Sync {
    fn generate(&self, model: &ResolvedModel, prompt: &str) -> WrapperResult<String>;
}

#[derive(Default)]
pub struct MlxModelResolver;

impl MlxModelResolver {
    pub fn new() -> Self {
        Self
    }
}

impl ModelResolver for MlxModelResolver {
    fn resolve(&self, model: &str) -> WrapperResult<ResolvedModel> {
        let candidate = Path::new(model);
        let (source, artifacts) = if candidate.exists() {
            if !candidate.is_dir() {
                return Err(WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("model path `{model}` exists but is not a directory"),
                ));
            }
            let model_dir = fs::canonicalize(candidate).map_err(|err| {
                WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("failed to resolve local model path `{model}`: {err}"),
                )
            })?;
            (
                ModelSource::LocalPath,
                ModelArtifacts {
                    config: model_dir.join(FILE_CONFIG),
                    tokenizer: model_dir.join(FILE_TOKENIZER),
                    params: model_dir.join(FILE_PARAMS),
                    weights: model_dir.join(FILE_WEIGHTS),
                    model_dir,
                },
            )
        } else {
            let api = Api::new().map_err(|err| {
                WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("failed to initialize hf-hub api client: {err}"),
                )
            })?;
            let repo = api.model(model.to_owned());
            let config = repo.get(FILE_CONFIG).map_err(|err| {
                WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("failed to resolve/download model config for `{model}`: {err}"),
                )
            })?;
            let tokenizer = repo.get(FILE_TOKENIZER).map_err(|err| {
                WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("failed to resolve/download tokenizer for `{model}`: {err}"),
                )
            })?;
            let params = repo.get(FILE_PARAMS).map_err(|err| {
                WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("failed to resolve/download params for `{model}`: {err}"),
                )
            })?;
            let weights = repo.get(FILE_WEIGHTS).map_err(|err| {
                WrapperError::new(
                    MODEL_RESOLUTION_FAILED,
                    format!("failed to resolve/download weights for `{model}`: {err}"),
                )
            })?;
            let model_dir = weights.parent().ok_or_else(|| {
                WrapperError::new(
                    MODEL_LOAD_FAILED,
                    format!("failed to determine cached model directory for `{model}`"),
                )
            })?;
            (
                ModelSource::HuggingFaceRepo,
                ModelArtifacts {
                    model_dir: model_dir.to_path_buf(),
                    config,
                    tokenizer,
                    params,
                    weights,
                },
            )
        };

        let architecture = detect_architecture(&artifacts.config)?;
        Ok(ResolvedModel {
            source,
            model_id: model.to_owned(),
            architecture,
            artifacts,
        })
    }
}

#[derive(Default)]
pub struct MistralInferenceEngine;

impl MistralInferenceEngine {
    pub fn new() -> Self {
        Self
    }
}

impl InferenceEngine for MistralInferenceEngine {
    fn generate(&self, model: &ResolvedModel, prompt: &str) -> WrapperResult<String> {
        ensure_supported_architecture(model)?;

        require_model_file(&model.artifacts.tokenizer, FILE_TOKENIZER)?;
        require_model_file(&model.artifacts.params, FILE_PARAMS)?;
        require_model_file(&model.artifacts.weights, FILE_WEIGHTS)?;

        mlx_rs::random::seed(DEFAULT_SEED).map_err(|err| {
            WrapperError::new(
                INFERENCE_FAILED,
                format!("failed to initialize MLX random seed: {err}"),
            )
        })?;

        let tokenizer = Tokenizer::from_file(&model.artifacts.tokenizer).map_err(|err| {
            WrapperError::new(
                MODEL_LOAD_FAILED,
                format!(
                    "failed to load tokenizer `{}`: {err}",
                    model.artifacts.tokenizer.to_string_lossy()
                ),
            )
        })?;
        let mut network = load_mistral_model(&model.artifacts)?;

        let encoding = tokenizer.encode(prompt, true).map_err(|err| {
            WrapperError::new(
                INFERENCE_FAILED,
                format!("failed to tokenize prompt: {err}"),
            )
        })?;
        let prompt_tokens = Array::from(encoding.get_ids()).index(NewAxis);

        generate_text(
            &mut network,
            &tokenizer,
            &prompt_tokens,
            DEFAULT_MAX_TOKENS,
            DEFAULT_TEMPERATURE,
            DEFAULT_TOKENS_PER_EVAL,
        )
    }
}

pub struct LocalLlmRuntime<R = MlxModelResolver, E = MistralInferenceEngine> {
    resolver: R,
    engine: E,
}

impl LocalLlmRuntime<MlxModelResolver, MistralInferenceEngine> {
    pub fn default_runtime() -> Self {
        Self::new(MlxModelResolver::new(), MistralInferenceEngine::new())
    }
}

impl Default for LocalLlmRuntime<MlxModelResolver, MistralInferenceEngine> {
    fn default() -> Self {
        Self::default_runtime()
    }
}

impl<R, E> LocalLlmRuntime<R, E>
where
    R: ModelResolver,
    E: InferenceEngine,
{
    pub fn new(resolver: R, engine: E) -> Self {
        Self { resolver, engine }
    }

    pub fn run_request(&self, request: RunRequest) -> WrapperResult<RunResponse> {
        request.validate()?;
        let resolved_model = self.resolver.resolve(&request.model)?;
        ensure_supported_architecture(&resolved_model)?;
        let final_prompt = request.assemble_prompt();
        let output = self.engine.generate(&resolved_model, &final_prompt)?;
        Ok(RunResponse { text: output })
    }
}

pub fn run(system_prompt: &str, prompt: &str, data: &str, model: &str) -> WrapperResult<String> {
    let runtime = LocalLlmRuntime::default();
    let request = RunRequest::new(system_prompt, prompt, data, model);
    let response = runtime.run_request(request)?;
    Ok(response.text)
}

fn ensure_supported_architecture(model: &ResolvedModel) -> WrapperResult<()> {
    if is_mistral_architecture(&model.architecture) {
        return Ok(());
    }
    Err(WrapperError::new(
        UNSUPPORTED_MODEL_ARCH,
        format!(
            "unsupported model architecture `{}` for model `{}`",
            model.architecture, model.model_id
        ),
    ))
}

fn require_model_file(path: &Path, file_name: &str) -> WrapperResult<()> {
    if path.is_file() {
        return Ok(());
    }
    Err(WrapperError::new(
        MODEL_LOAD_FAILED,
        format!(
            "expected model file `{file_name}` at `{}`",
            path.to_string_lossy()
        ),
    ))
}

fn load_mistral_model(artifacts: &ModelArtifacts) -> WrapperResult<Mistral> {
    let file = fs::File::open(&artifacts.params).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!(
                "failed to open params file `{}`: {err}",
                artifacts.params.to_string_lossy()
            ),
        )
    })?;
    let model_args: ModelArgs = serde_json::from_reader(file).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!(
                "failed to parse params file `{}`: {err}",
                artifacts.params.to_string_lossy()
            ),
        )
    })?;
    let mut model = Mistral::new(&model_args).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!("failed to initialize mistral model graph: {err}"),
        )
    })?;
    model.load_safetensors(&artifacts.weights).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!(
                "failed to load safetensors weights `{}`: {err}",
                artifacts.weights.to_string_lossy()
            ),
        )
    })?;
    mlx_rs::nn::quantize(model, None, None).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!("failed to quantize mistral model: {err}"),
        )
    })
}

fn generate_text(
    model: &mut Mistral,
    tokenizer: &Tokenizer,
    prompt_tokens: &Array,
    max_tokens: usize,
    temp: f32,
    tokens_per_eval: usize,
) -> WrapperResult<String> {
    let mut generated = String::new();
    let generate = Generate::new(model, prompt_tokens, temp);
    let mut tokens = Vec::with_capacity(max_tokens);

    for (token, count) in generate.zip(0..max_tokens) {
        let token = token?;
        tokens.push(token);

        if count == 0 {
            eval(&tokens).map_err(|err| {
                WrapperError::new(
                    INFERENCE_FAILED,
                    format!("failed to evaluate generated token batch: {err}"),
                )
            })?;
        }

        if tokens.len() % tokens_per_eval == 0 {
            eval(&tokens).map_err(|err| {
                WrapperError::new(
                    INFERENCE_FAILED,
                    format!("failed to evaluate generated token batch: {err}"),
                )
            })?;
            let slice: Vec<u32> = tokens.drain(..).map(|item| item.item::<u32>()).collect();
            let chunk = tokenizer.decode(&slice, true).map_err(|err| {
                WrapperError::new(
                    INFERENCE_FAILED,
                    format!("failed to decode generated tokens: {err}"),
                )
            })?;
            generated.push_str(&chunk);
        }
    }

    if !tokens.is_empty() {
        eval(&tokens).map_err(|err| {
            WrapperError::new(
                INFERENCE_FAILED,
                format!("failed to evaluate generated token batch: {err}"),
            )
        })?;
        let slice: Vec<u32> = tokens.drain(..).map(|item| item.item::<u32>()).collect();
        let chunk = tokenizer.decode(&slice, true).map_err(|err| {
            WrapperError::new(
                INFERENCE_FAILED,
                format!("failed to decode generated tokens: {err}"),
            )
        })?;
        generated.push_str(&chunk);
    }

    Ok(generated)
}

fn sample(logits: &Array, temp: f32) -> WrapperResult<Array> {
    if temp == 0.0 {
        return argmax_axis(logits, -1, None).map_err(|err| {
            WrapperError::new(
                INFERENCE_FAILED,
                format!("failed to select greedy next token: {err}"),
            )
        });
    }

    let logits = logits.multiply(array!(1.0 / temp)).map_err(|err| {
        WrapperError::new(
            INFERENCE_FAILED,
            format!("failed to scale logits for temperature sampling: {err}"),
        )
    })?;
    categorical(logits, None, None, None).map_err(|err| {
        WrapperError::new(
            INFERENCE_FAILED,
            format!("failed to sample next token: {err}"),
        )
    })
}

struct Generate<'a> {
    model: &'a mut Mistral,
    temp: f32,
    state: GenerateState<'a>,
}

enum GenerateState<'a> {
    Prefill {
        prompt_token: &'a Array,
    },
    Decoding {
        y: Array,
        cache: Vec<Option<(Array, Array)>>,
    },
}

impl<'a> Generate<'a> {
    pub fn new(model: &'a mut Mistral, prompt_token: &'a Array, temp: f32) -> Self {
        Self {
            model,
            temp,
            state: GenerateState::Prefill { prompt_token },
        }
    }
}

impl Iterator for Generate<'_> {
    type Item = WrapperResult<Array>;

    fn next(&mut self) -> Option<Self::Item> {
        match &self.state {
            GenerateState::Prefill { prompt_token } => {
                let initial_cache = Vec::with_capacity(0);
                let input = MistralInput {
                    inputs: prompt_token,
                    cache: &initial_cache,
                };
                let MistralOutput { logits, cache } = match self.model.forward(input) {
                    Ok(output) => output,
                    Err(err) => {
                        return Some(Err(WrapperError::new(
                            INFERENCE_FAILED,
                            format!("mistral prefill failed: {err}"),
                        )));
                    }
                };
                let y = match sample(&logits.index((.., -1, ..)), self.temp) {
                    Ok(output) => output,
                    Err(err) => return Some(Err(err)),
                };

                self.state = GenerateState::Decoding {
                    y: y.clone(),
                    cache,
                };
                Some(Ok(y))
            }
            GenerateState::Decoding { y, cache } => {
                let next_token = y.index((.., NewAxis));
                let input = MistralInput {
                    inputs: &next_token,
                    cache: cache.as_slice(),
                };
                let MistralOutput {
                    logits,
                    cache: new_cache,
                } = match self.model.forward(input) {
                    Ok(output) => output,
                    Err(err) => {
                        return Some(Err(WrapperError::new(
                            INFERENCE_FAILED,
                            format!("mistral decode step failed: {err}"),
                        )));
                    }
                };
                let logits = match logits.squeeze_axes(&[1]) {
                    Ok(value) => value,
                    Err(err) => {
                        return Some(Err(WrapperError::new(
                            INFERENCE_FAILED,
                            format!("failed to squeeze model logits: {err}"),
                        )));
                    }
                };
                let y = match sample(&logits, self.temp) {
                    Ok(output) => output,
                    Err(err) => return Some(Err(err)),
                };

                self.state = GenerateState::Decoding {
                    y: y.clone(),
                    cache: new_cache,
                };
                Some(Ok(y))
            }
        }
    }
}

#[derive(Deserialize)]
struct ModelConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
}

fn detect_architecture(config_path: &Path) -> WrapperResult<String> {
    let raw = fs::read_to_string(config_path).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!(
                "failed to read model config `{}`: {err}",
                config_path.to_string_lossy()
            ),
        )
    })?;
    let config: ModelConfig = serde_json::from_str(&raw).map_err(|err| {
        WrapperError::new(
            MODEL_LOAD_FAILED,
            format!(
                "failed to parse model config `{}`: {err}",
                config_path.to_string_lossy()
            ),
        )
    })?;

    if let Some(model_type) = config.model_type {
        let normalized = model_type.trim().to_ascii_lowercase();
        if !normalized.is_empty() {
            return Ok(normalized);
        }
    }

    if let Some(architectures) = config.architectures {
        if let Some(first) = architectures.first() {
            let normalized = first.trim().to_ascii_lowercase();
            if !normalized.is_empty() {
                return Ok(normalized);
            }
        }
    }

    Err(WrapperError::new(
        MODEL_LOAD_FAILED,
        format!(
            "model config `{}` does not declare `model_type` or `architectures`",
            config_path.to_string_lossy()
        ),
    ))
}

fn is_mistral_architecture(architecture: &str) -> bool {
    architecture.to_ascii_lowercase().contains("mistral")
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use local_llm_core::INVALID_INPUT;
    use tempfile::tempdir;

    use super::*;

    #[derive(Clone)]
    struct FixedResolver {
        resolved_model: ResolvedModel,
    }

    impl ModelResolver for FixedResolver {
        fn resolve(&self, _model: &str) -> WrapperResult<ResolvedModel> {
            Ok(self.resolved_model.clone())
        }
    }

    struct PanicResolver;

    impl ModelResolver for PanicResolver {
        fn resolve(&self, _model: &str) -> WrapperResult<ResolvedModel> {
            panic!("resolver should not be called");
        }
    }

    #[derive(Clone)]
    struct CapturingEngine {
        output: String,
        observed_prompts: Arc<Mutex<Vec<String>>>,
        observed_models: Arc<Mutex<Vec<String>>>,
    }

    impl CapturingEngine {
        fn new(output: &str) -> Self {
            Self {
                output: output.to_owned(),
                observed_prompts: Arc::new(Mutex::new(Vec::new())),
                observed_models: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl InferenceEngine for CapturingEngine {
        fn generate(&self, model: &ResolvedModel, prompt: &str) -> WrapperResult<String> {
            self.observed_prompts
                .lock()
                .expect("prompt lock poisoned")
                .push(prompt.to_owned());
            self.observed_models
                .lock()
                .expect("model lock poisoned")
                .push(model.model_id.clone());
            Ok(self.output.clone())
        }
    }

    fn minimal_model_dir(model_type: &str) -> tempfile::TempDir {
        let dir = tempdir().expect("failed to create temp dir");
        fs::write(
            dir.path().join(FILE_CONFIG),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .expect("failed to write config");
        dir
    }

    #[test]
    fn rust_api_success_with_local_model_directory() {
        let model_dir = minimal_model_dir("mistral");
        let runtime =
            LocalLlmRuntime::new(MlxModelResolver::new(), CapturingEngine::new("ok-local"));
        let request = RunRequest::new(
            "You are a formatter.",
            "Extract a title.",
            "Document body",
            model_dir.path().to_str().expect("non utf8 path"),
        );

        let response = runtime
            .run_request(request)
            .expect("runtime should succeed for local model");

        assert_eq!(response.text, "ok-local");
    }

    #[test]
    fn rust_api_success_with_hf_repo_model() {
        let resolved_model = ResolvedModel {
            source: ModelSource::HuggingFaceRepo,
            model_id: "fake/mistral".to_owned(),
            architecture: "mistral".to_owned(),
            artifacts: ModelArtifacts {
                model_dir: PathBuf::from("/tmp/fake-model"),
                config: PathBuf::from("/tmp/fake-model/config.json"),
                tokenizer: PathBuf::from("/tmp/fake-model/tokenizer.json"),
                params: PathBuf::from("/tmp/fake-model/params.json"),
                weights: PathBuf::from("/tmp/fake-model/weights.safetensors"),
            },
        };
        let engine = CapturingEngine::new("ok-hf");
        let runtime = LocalLlmRuntime::new(
            FixedResolver {
                resolved_model: resolved_model.clone(),
            },
            engine.clone(),
        );

        let response = runtime
            .run_request(RunRequest::new("sys", "prompt", "data", "fake/mistral"))
            .expect("runtime should succeed");

        assert_eq!(response.text, "ok-hf");
        let seen = engine
            .observed_models
            .lock()
            .expect("model lock poisoned")
            .first()
            .cloned();
        assert_eq!(seen.as_deref(), Some("fake/mistral"));
    }

    #[test]
    fn invalid_model_path_returns_resolution_error() {
        let runtime = LocalLlmRuntime::new(MlxModelResolver::new(), CapturingEngine::new("unused"));
        let request = RunRequest::new("sys", "prompt", "data", "/__missing__/model_dir");
        let err = runtime
            .run_request(request)
            .expect_err("missing model should fail");
        assert_eq!(err.code(), MODEL_RESOLUTION_FAILED);
    }

    #[test]
    fn unsupported_architecture_returns_stable_error() {
        let model_dir = minimal_model_dir("llama");
        let runtime = LocalLlmRuntime::new(MlxModelResolver::new(), CapturingEngine::new("unused"));
        let err = runtime
            .run_request(RunRequest::new(
                "sys",
                "prompt",
                "data",
                model_dir.path().to_str().expect("non utf8 path"),
            ))
            .expect_err("unsupported arch should fail");
        assert_eq!(err.code(), UNSUPPORTED_MODEL_ARCH);
    }

    #[test]
    fn empty_required_fields_return_invalid_input() {
        let runtime = LocalLlmRuntime::new(PanicResolver, CapturingEngine::new("unused"));
        let err = runtime
            .run_request(RunRequest::new("", "prompt", "data", "model"))
            .expect_err("empty field should fail");
        assert_eq!(err.code(), INVALID_INPUT);
    }
}
