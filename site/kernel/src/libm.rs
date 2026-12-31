//! `math` with the libm of the system, the one the BEAM uses too. Its last bit
//! depends on the machine. Only for `native/viva_inheritance`.

#[cfg(target_arch = "wasm32")]
compile_error!("the browser needs the feature portable-math");

pub fn exp(x: f64) -> f64 {
    x.exp()
}

pub fn log(x: f64) -> f64 {
    x.ln()
}

pub fn sqrt_dt() -> f64 {
    crate::DT.sqrt()
}
