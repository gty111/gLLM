//! The `X-data-parallel-rank` header: the DP replica that serves a request.

use std::sync::Arc;

use axum::extract::FromRequestParts;
use axum::http::HeaderMap;
use axum::http::request::Parts;

use super::{ApiError, AppState};

const HEADER: &str = "X-data-parallel-rank";

/// The replica the client chose; without one the front end picks it.
pub struct Replica(pub Option<u32>);

impl FromRequestParts<Arc<AppState>> for Replica {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &Arc<AppState>) -> Result<Self, ApiError> {
        chosen(&parts.headers, state.engine().dp_size).map(Self)
    }
}

fn chosen(headers: &HeaderMap, dp_size: usize) -> Result<Option<u32>, ApiError> {
    let Some(value) = headers.get(HEADER) else { return Ok(None) };
    let rank = value.to_str().ok().and_then(|v| v.trim().parse::<u32>().ok());
    match rank {
        Some(rank) if (rank as usize) < dp_size => Ok(Some(rank)),
        _ => Err(ApiError::invalid(
            format!("`{HEADER}` must be an integer from 0 to {}, not {value:?}.", dp_size - 1),
            Some(HEADER),
            "invalid_request",
        )),
    }
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderValue, StatusCode};

    use super::*;

    fn of(value: &'static str, dp_size: usize) -> Result<Option<u32>, ApiError> {
        chosen(&HeaderMap::from_iter([("x-data-parallel-rank".parse().unwrap(), HeaderValue::from_static(value))]), dp_size)
    }

    #[test]
    fn the_header_names_a_replica() {
        assert_eq!(chosen(&HeaderMap::new(), 2).unwrap(), None);
        assert_eq!(of("0", 1).unwrap(), Some(0));
        assert_eq!(of(" 1 ", 2).unwrap(), Some(1));
    }

    #[test]
    fn a_replica_that_does_not_exist_is_refused() {
        for value in ["2", "-1", "", "one", "4294967296"] {
            let err = of(value, 2).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST, "{value}");
            assert_eq!(err.param.as_deref(), Some(HEADER));
        }
    }
}
