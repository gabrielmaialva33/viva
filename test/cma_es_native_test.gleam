import gleeunit/should
import nif_guard
import viva/neural/cma_es

pub fn cma_es_resource_is_registered_test() {
  use <- nif_guard.require_burn()
  let state = cma_es.init([0.0, 0.0], cma_es.default_config())
  should.equal(cma_es.get_mean(state), [0.0, 0.0])
}
