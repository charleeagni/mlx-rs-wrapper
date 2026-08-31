use std::error::Error;
use std::fmt::{Display, Formatter};

pub const MODEL_RESOLUTION_FAILED: &str = "MODEL_RESOLUTION_FAILED";
pub const MODEL_LOAD_FAILED: &str = "MODEL_LOAD_FAILED";
pub const UNSUPPORTED_MODEL_ARCH: &str = "UNSUPPORTED_MODEL_ARCH";
pub const INFERENCE_FAILED: &str = "INFERENCE_FAILED";
pub const INVALID_INPUT: &str = "INVALID_INPUT";

pub type WrapperResult<T> = Result<T, WrapperError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunRequest {
    pub system_prompt: String,
    pub prompt: String,
    pub data: String,
    pub model: String,
}

impl RunRequest {
    pub fn new(system_prompt: &str, prompt: &str, data: &str, model: &str) -> Self {
        Self {
            system_prompt: system_prompt.to_owned(),
            prompt: prompt.to_owned(),
            data: data.to_owned(),
            model: model.to_owned(),
        }
    }

    pub fn validate(&self) -> WrapperResult<()> {
        validate_required_field("system_prompt", &self.system_prompt)?;
        validate_required_field("prompt", &self.prompt)?;
        validate_required_field("data", &self.data)?;
        validate_required_field("model", &self.model)?;
        Ok(())
    }

    pub fn assemble_prompt(&self) -> String {
        assemble_prompt(&self.system_prompt, &self.prompt, &self.data)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunResponse {
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrapperError {
    code: &'static str,
    message: String,
}

impl WrapperError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn code(&self) -> &'static str {
        self.code
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Display for WrapperError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl Error for WrapperError {}

pub fn invalid_input(message: impl Into<String>) -> WrapperError {
    WrapperError::new(INVALID_INPUT, message)
}

pub fn assemble_prompt(system_prompt: &str, prompt: &str, data: &str) -> String {
    format!("System:\n{system_prompt}\n\nTask:\n{prompt}\n\nData:\n{data}\n")
}

fn validate_required_field(field_name: &str, value: &str) -> WrapperResult<()> {
    if value.trim().is_empty() {
        return Err(invalid_input(format!(
            "required field `{field_name}` cannot be empty"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_missing_fields() {
        let request = RunRequest::new("", "prompt", "data", "model");
        let err = request.validate().expect_err("validation should fail");
        assert_eq!(err.code(), INVALID_INPUT);
        assert!(err.message().contains("system_prompt"));
    }

    #[test]
    fn assembles_prompt_text() {
        let prompt = assemble_prompt("sys", "task", "payload");
        assert!(prompt.contains("System:\nsys"));
        assert!(prompt.contains("Task:\ntask"));
        assert!(prompt.contains("Data:\npayload"));
    }
}
