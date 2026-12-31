//// `sense` talks to optional local services. Tests use a stub HTTP server, so
//// they never reach whatever listens on the default ports of this machine.

import gleam/string
import gleeunit/should
import viva/embodied/sense

@external(erlang, "sense_stub_ffi", "with_server")
fn with_server(
  variable: String,
  status: Int,
  body: String,
  run: fn() -> a,
) -> #(a, String)

@external(erlang, "sense_stub_ffi", "with_silent_server")
fn with_silent_server(run: fn(String) -> a) -> a

@external(erlang, "sense_stub_ffi", "with_closed_port")
fn with_closed_port(variable: String, run: fn() -> a) -> a

@external(erlang, "viva_senses_ffi", "post_json")
fn post_json(
  url: String,
  body: String,
  timeout_ms: Int,
) -> Result(BitArray, sense.SenseError)

const clip = "VIVA_CLIP_URL"

const ocr = "VIVA_OCR_URL"

const llm = "VIVA_LLM_URL"

/// Any readable file works: the bytes are sent as they are.
const some_file = "gleam.toml"

// =============================================================================
// SERVICE UNAVAILABLE
// =============================================================================

pub fn sense_reports_unreachable_services_test() {
  let assert Error(sense.ConnectionFailed(_)) =
    with_closed_port(clip, fn() { sense.see(some_file) })
  let assert Error(sense.ConnectionFailed(_)) =
    with_closed_port(clip, fn() { sense.see_bytes(<<1, 2, 3>>) })
  let assert Error(sense.ConnectionFailed(_)) =
    with_closed_port(ocr, fn() { sense.read(some_file) })
  let assert Error(sense.ConnectionFailed(_)) =
    with_closed_port(ocr, fn() { sense.read_bytes(<<1, 2, 3>>) })
  let assert Error(sense.ConnectionFailed(_)) =
    with_closed_port(llm, fn() { sense.think("I see code") })
}

pub fn sense_hear_reports_missing_transcription_service_test() {
  let assert Error(sense.ConnectionFailed(_)) = sense.hear("voice.wav")
}

pub fn sense_missing_file_is_invalid_input_test() {
  let assert Error(sense.InvalidInput(_)) = sense.see("no/such/image.png")
  let assert Error(sense.InvalidInput(_)) = sense.read("no/such/image.png")
}

pub fn sense_slow_service_times_out_test() {
  use url <- with_silent_server
  post_json(url, "{}", 100) |> should.equal(Error(sense.Timeout))
}

pub fn sense_http_error_is_processing_failure_test() {
  let #(result, _) =
    with_server(llm, 503, "{}", fn() { sense.think("anything") })
  let assert Error(sense.ProcessingFailed(reason)) = result
  string.contains(reason, "503") |> should.be_true
}

pub fn sense_unexpected_body_is_processing_failure_test() {
  let #(not_json, _) =
    with_server(clip, 200, "<html>", fn() { sense.see_bytes(<<1>>) })
  let assert Error(sense.ProcessingFailed(_)) = not_json

  let #(no_text, _) =
    with_server(ocr, 200, "{\"ok\":true}", fn() { sense.read_bytes(<<1>>) })
  let assert Error(sense.ProcessingFailed(_)) = no_text

  let #(no_choice, _) =
    with_server(llm, 200, "{\"choices\":[]}", fn() { sense.think("x") })
  let assert Error(sense.ProcessingFailed(_)) = no_choice
}

// =============================================================================
// SERVICE AVAILABLE
// =============================================================================

pub fn sense_see_ranks_labels_by_score_test() {
  let body = "{\"labels\":[\"window\",\"code editor\"],\"scores\":[0.25,1]}"
  let #(result, request) =
    with_server(clip, 200, body, fn() { sense.see_bytes(<<"image":utf8>>) })

  let assert Ok(vision) = result
  vision.labels |> should.equal(["code editor", "window"])
  vision.confidence |> should.equal([1.0, 0.25])
  vision.dominant |> should.equal("code editor")
  vision.scene |> should.equal(sense.Workspace)

  string.starts_with(request, "POST /v1/classify ") |> should.be_true
  // base64("image")
  string.contains(request, "\"aW1hZ2U=\"") |> should.be_true
}

pub fn sense_read_extracts_text_test() {
  let body = "{\"text\":\"pub fn main\\nПривет\",\"blocks\":[]}"
  let #(result, request) =
    with_server(ocr, 200, body, fn() { sense.read(some_file) })

  let assert Ok(reading) = result
  reading.text |> should.equal("pub fn main\nПривет")
  reading.language |> should.equal("ru")
  reading.has_code |> should.be_true
  reading.line_count |> should.equal(2)
  string.starts_with(request, "POST /v1/ocr ") |> should.be_true
}

pub fn sense_think_parses_structured_thought_test() {
  let body =
    "{\"choices\":[{\"message\":{\"content\":\"{\\\"thought\\\":\\\"They are stuck\\\",\\\"emotion\\\":{\\\"valence\\\":-0.4,\\\"arousal\\\":1},\\\"action\\\":\\\"offer_help\\\"}\"}}]}"
  let #(result, request) =
    with_server(llm, 200, body, fn() { sense.think("a \"red\" error") })

  let assert Ok(thought) = result
  thought
  |> should.equal(sense.Thought(
    content: "They are stuck",
    emotion: sense.Emotion(valence: -0.4, arousal: 1.0, dominance: 0.5),
    action: sense.OfferHelp,
  ))
  string.starts_with(request, "POST /v1/chat/completions ") |> should.be_true
  string.contains(request, "a \\\"red\\\" error") |> should.be_true
}

pub fn sense_think_keeps_plain_text_answers_test() {
  let body = "{\"choices\":[{\"message\":{\"content\":\"All is calm.\"}}]}"
  let #(result, _) = with_server(llm, 200, body, fn() { sense.think("x") })
  let assert Ok(thought) = result
  thought.content |> should.equal("All is calm.")
  thought.action |> should.equal(sense.Observe)
}
