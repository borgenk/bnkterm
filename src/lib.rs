#![allow(rustdoc::private_intra_doc_links)]

pub mod app;
pub mod cli;
pub mod color;
pub mod config;
pub mod dev;
pub mod error;
pub mod flatpak;
pub mod gather;
pub mod grid;
pub mod input;
mod keymode;
mod link_preview;
pub mod mouse;
mod notice;
mod panel;
mod platform;
pub mod program_resume;
pub mod program_status;
pub mod pty;
mod render;
pub mod saved_windows;
pub mod server;
pub mod shell_integration;
mod tab_bar;
pub mod term_render;
#[cfg(test)]
mod testutil;
pub mod tty;
pub mod vt;
pub mod width;
