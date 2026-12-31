import viva/lifecycle/bardo
import viva/utils/decimal

pub fn round2_does_not_pad_with_zeros_test() {
  assert decimal.round2_to_string(0.0) == "0.0"
  assert decimal.round2_to_string(0.5) == "0.5"
  assert decimal.round2_to_string(3.0) == "3.0"
  assert decimal.round2_to_string(0.05) == "0.05"
}

pub fn round2_rounds_to_two_places_test() {
  assert decimal.round2_to_string(0.456) == "0.46"
  assert decimal.round2_to_string(0.454) == "0.45"
  assert decimal.round2_to_string(1.999) == "2.0"
}

pub fn round2_rounds_halves_away_from_zero_test() {
  assert decimal.round2_to_string(0.125) == "0.13"
  assert decimal.round2_to_string(-0.125) == "-0.13"
}

pub fn round2_keeps_the_sign_unless_it_rounds_to_zero_test() {
  assert decimal.round2_to_string(-0.5) == "-0.5"
  assert decimal.round2_to_string(-0.05) == "-0.05"
  assert decimal.round2_to_string(-0.001) == "0.0"
  assert decimal.round2_to_string(-0.0) == "0.0"
}

pub fn report_text_is_unchanged_test() {
  assert bardo.describe_outcome(bardo.BodhisattvaPath(-0.125, "return", 1.0))
    == "Bodhisattva Path - return (karma=-0.13, awareness=1.0)"
}
