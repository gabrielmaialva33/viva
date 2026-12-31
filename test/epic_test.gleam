import gleam/otp/actor
import viva/infra/epic

pub fn decimal_format_preserves_sign_padding_and_rounding_test() {
  assert epic.float_to_str(-0.125, 2) == "-0.13"
  assert epic.float_to_str(0.0, 3) == "0.000"
  assert epic.float_to_str(1.999, 2) == "2.00"
}

pub fn supervisor_start_error_has_context_test() {
  assert epic.format_error(epic.SupervisorStartFailed(actor.InitTimeout))
    == "Error starting supervisor: InitTimeout"
}

pub fn zero_ticks_still_completes_an_epic_test() {
  let assert Ok(Nil) = epic.run(1, 0, "test")
}
