//// Infra GPU tests
////
//// Regression tests for the GPU detection layer.

import gleam/dict
import gleeunit/should
import viva/infra/gpu
import viva_emotion/pad

pub fn gpu_detect_does_not_crash_test() {
  // Regression: the FFI pointed at module Elixir.VivaGpu, which does not
  // exist in this repo (the stub is viva_gpu_ffi), so gpu.detect() raised
  // "A function was called but it did not exist".
  let backend = gpu.detect()
  case backend {
    gpu.CPU | gpu.ExlaCpu | gpu.GPU -> Nil
  }
}

pub fn gpu_info_reports_not_available_with_stub_test() {
  let info = gpu.gpu_info()
  info.available |> should.be_false
}

pub fn gpu_cpu_batch_apply_delta_clamps_test() {
  let pads =
    [
      #(1, pad.new(0.9, 0.9, 0.9)),
      #(2, pad.new(-0.9, -0.9, -0.9)),
    ]
    |> dict.from_list
  let batch = gpu.pads_to_batch(pads)
  let result = gpu.batch_apply_delta(batch, pad.new(0.5, 0.0, 0.0), gpu.CPU)
  case result.data {
    [p1, _, _, p2, _, _] -> {
      p1 |> should.equal(1.0)
      // clamped at upper bound
      p2 |> should.equal(-0.4)
    }
    _ -> should.fail()
  }
}

pub fn gpu_cpu_batch_lerp_matches_lerp_test() {
  let pads = [#(1, pad.new(0.0, 0.0, 0.0))] |> dict.from_list
  let batch = gpu.pads_to_batch(pads)
  let result = gpu.batch_lerp(batch, pad.new(1.0, 1.0, 1.0), 0.25, gpu.CPU)
  case result.data {
    [v, ..] -> {
      v |> should.equal(0.25)
    }
    _ -> should.fail()
  }
}
