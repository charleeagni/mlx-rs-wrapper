use clap::Parser;
use local_llm_cli::{Cli, format_error};

fn main() {
    let cli = Cli::parse();
    match local_llm_cli::execute(cli) {
        Ok(output) => {
            println!("{output}");
        }
        Err(err) => {
            eprintln!("{}", format_error(&err));
            std::process::exit(1);
        }
    }
}
