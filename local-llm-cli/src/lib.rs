use clap::{Args, Parser, Subcommand};
use local_llm_core::{WrapperError, WrapperResult};

pub type RuntimeRunFn = fn(&str, &str, &str, &str) -> WrapperResult<String>;

pub const RUNTIME_RUNNER: RuntimeRunFn = local_llm_runtime_mlx::run;

#[derive(Debug, Parser)]
#[command(
    name = "local-llm",
    about = "Run local MLX-backed text inference",
    version
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    Run(RunArgs),
}

#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    #[arg(long = "system-prompt")]
    pub system_prompt: String,
    #[arg(long)]
    pub prompt: String,
    #[arg(long)]
    pub data: String,
    #[arg(long)]
    pub model: String,
}

pub fn execute(cli: Cli) -> WrapperResult<String> {
    execute_with_runner(cli, RUNTIME_RUNNER)
}

pub fn execute_with_runner(cli: Cli, runner: RuntimeRunFn) -> WrapperResult<String> {
    match cli.command {
        Commands::Run(args) => runner(&args.system_prompt, &args.prompt, &args.data, &args.model),
    }
}

pub fn format_error(error: &WrapperError) -> String {
    format!("{}: {}", error.code(), error.message())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn stub_runner(
        system_prompt: &str,
        prompt: &str,
        data: &str,
        model: &str,
    ) -> WrapperResult<String> {
        Ok(format!("{system_prompt}|{prompt}|{data}|{model}"))
    }

    #[test]
    fn cli_success_path_mirrors_runtime_output_behavior() {
        let cli = Cli::parse_from([
            "local-llm",
            "run",
            "--system-prompt",
            "sys",
            "--prompt",
            "task",
            "--data",
            "payload",
            "--model",
            "mlx-community/Mistral-7B-v0.1-4bit",
        ]);

        let via_cli = execute_with_runner(cli, stub_runner).expect("cli execution should succeed");
        let via_api = stub_runner(
            "sys",
            "task",
            "payload",
            "mlx-community/Mistral-7B-v0.1-4bit",
        )
        .expect("api execution should succeed");

        assert_eq!(via_cli, via_api);
    }

    #[test]
    fn cli_non_regression_uses_runtime_core() {
        let runtime_fn_ptr = local_llm_runtime_mlx::run as *const () as usize;
        let cli_fn_ptr = RUNTIME_RUNNER as *const () as usize;
        assert_eq!(cli_fn_ptr, runtime_fn_ptr);
    }
}
