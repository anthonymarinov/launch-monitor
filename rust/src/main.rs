mod analyze;
mod capture;
mod detect;
mod evaluate;
mod geometry;
mod replay;
mod sim;
mod single;
mod spin;
mod tracker;
mod units;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use serde::Serialize;
use std::{
    io::{self, Write},
    path::PathBuf,
};

#[derive(Parser)]
#[command(about = "Replay synchronized camera images to measure a golf shot")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render a deterministic camera rig and write separate ground truth.
    Simulate(sim::Simulation),
    /// Track a ball in one video (2D pixels; requires ffmpeg).
    Track2d { video: PathBuf },
    /// Measure a single shot using capture.json and camera images.
    Analyze { dir: PathBuf },
    /// Write a standalone HTML replay to stdout.
    Replay { dir: PathBuf },
    /// Replay and compare the measurement to truth.json. Exits nonzero outside tolerances.
    Evaluate { dir: PathBuf },
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, value)?;
    writeln!(out)?;
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Simulate(args) => sim::generate(&args),
        Command::Track2d { video } => print_json(&single::run(&video)?),
        Command::Analyze { dir } => print_json(&analyze::run(&dir)?),
        Command::Replay { dir } => replay::write(&dir, io::stdout().lock()),
        Command::Evaluate { dir } => {
            let metrics = evaluate::score(&dir, &analyze::run(&dir)?)?;
            print_json(&metrics)?;
            if !metrics.passed {
                bail!("virtual shot outside reference tolerances");
            }
            Ok(())
        }
    }
}
