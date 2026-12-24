//! Scoville domain: pure value objects, ports, and business rules.
//!
//! This crate has no HTTP client, no runtime, and no database. It defines the
//! model a harness speaks and the ports infrastructure implements.

pub mod auth;
pub mod chat;
pub mod context;
pub mod cost;
pub mod error;
pub mod port;

pub use error::{Error, Result};
#[cfg(feature = "streaming")]
pub use port::EventStream;
pub use port::{AuthProvider, InferenceProvider};
