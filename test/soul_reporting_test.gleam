import gleam/string
import viva/lifecycle/bardo
import viva/memory/memory
import viva/soul/resonance

/// All three reports concatenate decimal values into Gleam strings.
pub fn decimal_reports_are_strings_test() {
  let outcome = bardo.BodhisattvaPath(0.456, "return", 1.0)
  assert string.contains(bardo.describe_outcome(outcome), "karma=0.46")
  assert string.contains(memory.stats(memory.new(1)), "light=0.0")
  assert string.contains(resonance.stats(resonance.new_pool()), "threshold=0.5")
}
