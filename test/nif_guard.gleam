//// Test helper: skip NIF-backed tests when the native library is absent.
////
//// `viva_burn.so` and `viva_llm.so` are CUDA builds that only exist on the
//// GPU workstation. Without them the Erlang module fails its `on_load`, so
//// every call raises `undef`. That is an environment gap, not a bug, so the
//// affected tests are skipped with a visible warning instead of failing or
//// being deleted. On a machine with the `.so` in `priv/` they run in full.
//// `libviva_jolt.so` (`make jolt`) is CPU-only but optional, so it follows the
//// same rule.

import viva_telemetry/log

@external(erlang, "nif_guard_ffi", "module_loaded")
fn module_loaded(module: String) -> Bool

/// Is the burn NIF (`Elixir.Viva.Burn.Native`) loaded?
pub fn burn_available() -> Bool {
  module_loaded("Elixir.Viva.Burn.Native")
}

/// Is the LLM NIF (`Elixir.Viva.Llm.Native`) loaded?
pub fn llm_available() -> Bool {
  module_loaded("Elixir.Viva.Llm.Native")
}

/// Is the Jolt physics NIF (`Elixir.Viva.Jolt.Native`) loaded?
pub fn jolt_available() -> Bool {
  module_loaded("Elixir.Viva.Jolt.Native")
}

/// Run `body` only when the burn NIF is loaded; otherwise log a skip.
pub fn require_burn(body: fn() -> Nil) -> Nil {
  require("viva_burn.so", burn_available(), body)
}

/// Run `body` only when the LLM NIF is loaded; otherwise log a skip.
pub fn require_llm(body: fn() -> Nil) -> Nil {
  require("viva_llm.so", llm_available(), body)
}

/// Run `body` only when the Jolt NIF is loaded; otherwise log a skip.
pub fn require_jolt(body: fn() -> Nil) -> Nil {
  require("libviva_jolt.so", jolt_available(), body)
}

fn require(lib: String, available: Bool, body: fn() -> Nil) -> Nil {
  case available {
    True -> body()
    False ->
      log.warning("SKIP: NIF " <> lib <> " not loaded on this machine", [])
  }
}
