//// Sense - VIVA's sensory input types and FFI
////
//// Low-level interface to NIMs (NV-CLIP, PaddleOCR, DeepSeek)
//// Pure Gleam types and JSON, with a small Erlang FFI for HTTP.
////
//// Architecture:
////   Gleam (types, logic) → FFI (HTTP) → NIM (GPU)
////
//// The NIMs are optional local services and nothing is sent anywhere else. A
//// service that is not running gives `ConnectionFailed`. Addresses:
////   - VIVA_CLIP_URL (default http://localhost:8050): see
////   - VIVA_OCR_URL (default http://localhost:8020): read
////   - VIVA_LLM_URL (default http://localhost:8000): think
//// VIVA has no transcription service, so hear always gives `ConnectionFailed`.

import gleam/bit_array
import gleam/dynamic/decode.{type Decoder}
import gleam/float
import gleam/int
import gleam/json.{type Json}
import gleam/list
import gleam/result
import gleam/string
import simplifile
import viva_math/common

// =============================================================================
// SENSE TYPES
// =============================================================================

/// What VIVA can see
pub type Vision {
  Vision(
    labels: List(String),
    confidence: List(Float),
    dominant: String,
    dominant_confidence: Float,
    scene: SceneType,
  )
}

/// Scene classification
pub type SceneType {
  Workspace
  Communication
  Browsing
  Entertainment
  ReadingScene
  Viewing
  Unknown
}

/// What VIVA can read (OCR)
pub type Reading {
  Reading(
    text: String,
    blocks: List(TextBlock),
    language: String,
    has_code: Bool,
    word_count: Int,
    line_count: Int,
  )
}

/// OCR text block with position
pub type TextBlock {
  TextBlock(
    text: String,
    x: Int,
    y: Int,
    width: Int,
    height: Int,
    confidence: Float,
  )
}

/// What VIVA can hear
pub type Hearing {
  Hearing(text: String, language: String, confidence: Float)
}

/// VIVA's thought about a perception
pub type Thought {
  Thought(content: String, emotion: Emotion, action: SuggestedAction)
}

/// PAD emotional state
pub type Emotion {
  Emotion(
    valence: Float,
    // -1 (negative) to 1 (positive)
    arousal: Float,
    // 0 (calm) to 1 (excited)
    dominance: Float,
    // 0 (submissive) to 1 (dominant)
  )
}

/// What action VIVA might take
pub type SuggestedAction {
  Observe
  OfferHelp
  Alert
  Celebrate
  Empathize
  Rest
}

/// Sense errors
pub type SenseError {
  ConnectionFailed(service: String)
  ProcessingFailed(reason: String)
  Timeout
  InvalidInput(reason: String)
}

// =============================================================================
// SENSE CONSTRUCTORS
// =============================================================================

/// Create neutral emotion
pub fn neutral_emotion() -> Emotion {
  Emotion(valence: 0.0, arousal: 0.3, dominance: 0.5)
}

/// Create positive emotion
pub fn positive_emotion(intensity: Float) -> Emotion {
  Emotion(
    valence: intensity,
    arousal: 0.5 +. intensity *. 0.3,
    dominance: 0.5 +. intensity *. 0.2,
  )
}

/// Create negative emotion
pub fn negative_emotion(intensity: Float) -> Emotion {
  Emotion(
    valence: 0.0 -. intensity,
    arousal: 0.5 +. intensity *. 0.4,
    dominance: 0.5 -. intensity *. 0.2,
  )
}

/// Empty vision (nothing seen)
pub fn empty_vision() -> Vision {
  Vision(
    labels: [],
    confidence: [],
    dominant: "nothing",
    dominant_confidence: 0.0,
    scene: Unknown,
  )
}

/// Empty reading (nothing read)
pub fn empty_reading() -> Reading {
  Reading(
    text: "",
    blocks: [],
    language: "unknown",
    has_code: False,
    word_count: 0,
    line_count: 0,
  )
}

// =============================================================================
// SCENE CLASSIFICATION
// =============================================================================

/// Classify scene from labels
pub fn classify_scene(labels: List(String)) -> SceneType {
  case has_label(labels, "code"), has_label(labels, "terminal") {
    True, _ -> Workspace
    _, True -> Workspace
    _, _ ->
      case has_label(labels, "chat"), has_label(labels, "message") {
        True, _ -> Communication
        _, True -> Communication
        _, _ ->
          case has_label(labels, "browser"), has_label(labels, "web") {
            True, _ -> Browsing
            _, True -> Browsing
            _, _ ->
              case has_label(labels, "game"), has_label(labels, "video") {
                True, _ -> Entertainment
                _, True -> Entertainment
                _, _ ->
                  case
                    has_label(labels, "document"),
                    has_label(labels, "text")
                  {
                    True, _ -> ReadingScene
                    _, True -> ReadingScene
                    _, _ -> Unknown
                  }
              }
          }
      }
  }
}

fn has_label(labels: List(String), keyword: String) -> Bool {
  list.any(labels, fn(label) { string_contains(label, keyword) })
}

// =============================================================================
// EMOTION OPERATIONS
// =============================================================================

/// Blend two emotions
pub fn blend_emotions(a: Emotion, b: Emotion, weight: Float) -> Emotion {
  let w = common.clamp(weight, 0.0, 1.0)
  let inv_w = 1.0 -. w

  Emotion(
    valence: a.valence *. inv_w +. b.valence *. w,
    arousal: a.arousal *. inv_w +. b.arousal *. w,
    dominance: a.dominance *. inv_w +. b.dominance *. w,
  )
}

/// Calculate emotional intensity
pub fn emotion_intensity(e: Emotion) -> Float {
  let v_sq = e.valence *. e.valence
  let a_sq = { e.arousal -. 0.5 } *. { e.arousal -. 0.5 }
  let d_sq = { e.dominance -. 0.5 } *. { e.dominance -. 0.5 }
  float_sqrt(v_sq +. a_sq +. d_sq)
}

/// Emotion delta (difference)
pub fn emotion_delta(current: Emotion, baseline: Emotion) -> Emotion {
  Emotion(
    valence: current.valence -. baseline.valence,
    arousal: current.arousal -. baseline.arousal,
    dominance: current.dominance -. baseline.dominance,
  )
}

// =============================================================================
// SENSES - NIM calls
// =============================================================================

/// See an image (NV-CLIP)
pub fn see(image_path: String) -> Result(Vision, SenseError) {
  use image_bytes <- result.try(read_image(image_path))
  see_bytes(image_bytes)
}

/// See raw bytes
pub fn see_bytes(image_bytes: BitArray) -> Result(Vision, SenseError) {
  nim_see_bytes(image_bytes) |> result.map(parse_vision_result)
}

/// Read text from image (PaddleOCR)
pub fn read(image_path: String) -> Result(Reading, SenseError) {
  use image_bytes <- result.try(read_image(image_path))
  read_bytes(image_bytes)
}

/// Read from bytes
pub fn read_bytes(image_bytes: BitArray) -> Result(Reading, SenseError) {
  nim_read_bytes(image_bytes) |> result.map(parse_reading_result)
}

/// Hear audio (Whisper)
pub fn hear(audio_path: String) -> Result(Hearing, SenseError) {
  nim_hear(audio_path) |> result.map(parse_hearing_result)
}

/// Think about something (DeepSeek)
pub fn think(perception: String) -> Result(Thought, SenseError) {
  nim_think(perception) |> result.map(parse_thought_result)
}

// =============================================================================
// RESULT PARSERS
// =============================================================================

fn parse_vision_result(raw: SenseResult) -> Vision {
  let labels = raw.labels
  let confidence = raw.confidence
  let #(dominant, dom_conf) = case labels, confidence {
    [l, ..], [c, ..] -> #(l, c)
    _, _ -> #("unknown", 0.0)
  }

  Vision(
    labels: labels,
    confidence: confidence,
    dominant: dominant,
    dominant_confidence: dom_conf,
    scene: classify_scene(labels),
  )
}

fn parse_reading_result(raw: SenseResult) -> Reading {
  Reading(
    text: raw.text,
    blocks: [],
    // TODO: parse blocks
    language: raw.language,
    has_code: detect_code(raw.text),
    word_count: count_words(raw.text),
    line_count: count_lines(raw.text),
  )
}

fn parse_hearing_result(raw: SenseResult) -> Hearing {
  Hearing(
    text: raw.text,
    language: raw.language,
    confidence: list.first(raw.confidence) |> result.unwrap(0.9),
  )
}

fn parse_thought_result(raw: SenseResult) -> Thought {
  Thought(
    content: raw.text,
    emotion: Emotion(
      valence: raw.valence,
      arousal: raw.arousal,
      dominance: raw.dominance,
    ),
    action: parse_action(raw.action),
  )
}

fn parse_action(action: String) -> SuggestedAction {
  case action {
    "offer_help" -> OfferHelp
    "alert" -> Alert
    "celebrate" -> Celebrate
    "empathize" -> Empathize
    "rest" -> Rest
    _ -> Observe
  }
}

// =============================================================================
// TEXT ANALYSIS HELPERS
// =============================================================================

fn detect_code(text: String) -> Bool {
  let patterns = [
    "def ", "fn ", "pub fn", "function ", "class ", "import ", "module ",
    "defmodule", "=>", "|>", "let ", "const ", "var ", "if ", "case ",
  ]
  list.any(patterns, fn(p) { string_contains(text, p) })
}

fn count_words(text: String) -> Int {
  text
  |> string_split(" ")
  |> list.filter(fn(w) { string_length(w) > 0 })
  |> list.length()
}

fn count_lines(text: String) -> Int {
  text
  |> string_split("\n")
  |> list.length()
}

// =============================================================================
// RAW SENSE RESULT
// =============================================================================

/// Raw result from a NIM. Each sense fills its own fields.
pub type SenseResult {
  SenseResult(
    labels: List(String),
    confidence: List(Float),
    text: String,
    language: String,
    valence: Float,
    arousal: Float,
    dominance: Float,
    action: String,
  )
}

fn blank_result() -> SenseResult {
  SenseResult(
    labels: [],
    confidence: [],
    text: "",
    language: "unknown",
    valence: 0.0,
    arousal: 0.5,
    dominance: 0.5,
    action: "observe",
  )
}

// =============================================================================
// NIM CLIENTS
// =============================================================================

const request_timeout_ms = 30_000

fn nim_see_bytes(bytes: BitArray) -> Result(SenseResult, SenseError) {
  let url = env_or("VIVA_CLIP_URL", "http://localhost:8050") <> "/v1/classify"
  let body =
    json.object([
      #("image", json.string(bit_array.base64_encode(bytes, True))),
      #("format", json.string("png")),
      #("top_k", json.int(10)),
    ])
  let decoder = {
    use labels <- decode.field("labels", decode.list(decode.string))
    use scores <- decode.field("scores", decode.list(number()))
    decode.success(list.zip(labels, scores))
  }
  use scored <- result.map(call_nim(url, body, decoder))
  // Best first: the first label is the dominant one.
  let #(labels, confidence) =
    list.sort(scored, fn(a, b) { float.compare(b.1, a.1) }) |> list.unzip
  SenseResult(..blank_result(), labels: labels, confidence: confidence)
}

fn nim_read_bytes(bytes: BitArray) -> Result(SenseResult, SenseError) {
  let url = env_or("VIVA_OCR_URL", "http://localhost:8020") <> "/v1/ocr"
  let body =
    json.object([
      #("image", json.string(bit_array.base64_encode(bytes, True))),
      #("lang", json.string("en")),
    ])
  use text <- result.map(call_nim(url, body, decode.at(["text"], decode.string)))
  SenseResult(..blank_result(), text: text, language: detect_language(text))
}

/// The removed Elixir bridge sent audio to Cloudflare through a personal script
/// that is not in this repository. There is no local service to call instead.
fn nim_hear(_path: String) -> Result(SenseResult, SenseError) {
  Error(ConnectionFailed("speech-to-text (no service configured)"))
}

fn nim_think(perception: String) -> Result(SenseResult, SenseError) {
  let url =
    env_or("VIVA_LLM_URL", "http://localhost:8000") <> "/v1/chat/completions"
  let body =
    json.object([
      #("model", json.string("deepseek-r1-distill-llama-8b")),
      #(
        "messages",
        json.preprocessed_array([
          json.object([
            #("role", json.string("user")),
            #("content", json.string(think_prompt(perception))),
          ]),
        ]),
      ),
      #("temperature", json.float(0.7)),
      #("max_tokens", json.int(200)),
    ])
  let decoder = {
    use answers <- decode.field(
      "choices",
      decode.list(decode.at(["message", "content"], decode.string)),
    )
    decode.success(answers)
  }
  use answers <- result.try(call_nim(url, body, decoder))
  case answers {
    [answer, ..] -> Ok(parse_answer(answer))
    [] -> Error(ProcessingFailed(url <> ": empty answer"))
  }
}

fn think_prompt(perception: String) -> String {
  "You are VIVA's inner voice. Analyze this perception and respond with:
1. A brief thought (1-2 sentences)
2. Emotional response (valence -1 to 1, arousal 0 to 1, dominance 0 to 1)
3. Suggested action (one of: observe, offer_help, alert, celebrate, empathize, rest)

Perception: " <> perception <> "

Respond in JSON format:
{\"thought\": \"...\", \"emotion\": {\"valence\": 0.0, \"arousal\": 0.0, \"dominance\": 0.0}, \"action\": \"observe\"}"
}

/// A model may ignore the requested format. Plain text is still a thought, with
/// a neutral emotion.
fn parse_answer(answer: String) -> SenseResult {
  let blank = blank_result()
  let emotion = {
    use valence <- decode.optional_field("valence", blank.valence, number())
    use arousal <- decode.optional_field("arousal", blank.arousal, number())
    use dominance <- decode.optional_field(
      "dominance",
      blank.dominance,
      number(),
    )
    decode.success(#(valence, arousal, dominance))
  }
  let decoder = {
    use thought <- decode.field("thought", decode.string)
    use #(valence, arousal, dominance) <- decode.field("emotion", emotion)
    use action <- decode.field("action", decode.string)
    decode.success(
      SenseResult(
        ..blank,
        text: thought,
        valence: valence,
        arousal: arousal,
        dominance: dominance,
        action: action,
      ),
    )
  }
  json.parse(answer, decoder)
  |> result.lazy_unwrap(fn() {
    SenseResult(..blank, text: string.slice(answer, 0, 200))
  })
}

/// Guess the language from the script. Latin text counts as English, the
/// language the OCR is asked for.
fn detect_language(text: String) -> String {
  let codes =
    string.to_utf_codepoints(text) |> list.map(string.utf_codepoint_to_int)
  let has = fn(first, last) {
    list.any(codes, fn(code) { code >= first && code <= last })
  }
  // Kana first: Japanese also uses the Chinese characters.
  case has(0x3040, 0x30ff), has(0x4e00, 0x9fff), has(0x0400, 0x04ff) {
    True, _, _ -> "ja"
    _, True, _ -> "zh"
    _, _, True -> "ru"
    _, _, _ -> "en"
  }
}

fn call_nim(
  url: String,
  body: Json,
  decoder: Decoder(a),
) -> Result(a, SenseError) {
  use response <- result.try(post_json(
    url,
    json.to_string(body),
    request_timeout_ms,
  ))
  json.parse_bits(response, decoder)
  |> result.replace_error(ProcessingFailed(url <> ": unexpected response"))
}

/// JSON writes 1.0 as 1.
fn number() -> Decoder(Float) {
  decode.one_of(decode.float, or: [decode.map(decode.int, int.to_float)])
}

fn read_image(path: String) -> Result(BitArray, SenseError) {
  simplifile.read_bits(path)
  |> result.map_error(fn(error) {
    InvalidInput(
      "Cannot read " <> path <> ": " <> simplifile.describe_error(error),
    )
  })
}

@external(erlang, "viva_senses_ffi", "post_json")
fn post_json(
  url: String,
  body: String,
  timeout_ms: Int,
) -> Result(BitArray, SenseError)

@external(erlang, "viva_senses_ffi", "env_or")
fn env_or(name: String, default: String) -> String

// =============================================================================
// MATH HELPERS (FFI)
// =============================================================================

@external(erlang, "math", "sqrt")
fn float_sqrt(x: Float) -> Float

fn string_contains(haystack: String, needle: String) -> Bool {
  string.contains(haystack, needle)
}

fn string_split(text: String, delimiter: String) -> List(String) {
  string.split(text, delimiter)
}

fn string_length(text: String) -> Int {
  string.length(text)
}
