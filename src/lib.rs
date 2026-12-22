//! flagtune: pick the local model that fits this machine, download it, measure
//! the fastest llama.cpp flags for it, and serve it — as a desktop app or a CLI.

pub mod agent;
pub mod app;
pub mod catalog;
pub mod chats;
pub mod clean;
pub mod cli;
pub mod context;
#[cfg(feature = "desktop")]
pub mod desktop;
pub mod engine;
pub mod engines;
pub mod gguf;
pub mod hardware;
pub mod install;
pub mod library;
pub mod llama;
pub mod local;
pub mod paths;
pub mod phone;
pub mod phone_app;
pub mod placement;
pub mod planner;
pub mod presets;
pub mod procs;
mod progress;
pub mod report;
pub mod search;
pub mod serve;
pub mod settings;
pub mod signals;
pub mod spec;
#[cfg(test)]
pub mod testserver;
pub mod web;
mod web_search;
