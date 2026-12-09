#include "src/server/request_options.hpp"

#include <cmath>

namespace qwen38::server {

namespace {

std::optional<bool> read_bool(const Json& obj, const char* key) {
  if (!obj.is_object() || !obj.contains(key) || obj[key].is_null()) return std::nullopt;
  if (!obj[key].is_boolean()) throw ApiError(400, "invalid_type", std::string(key) + " must be a boolean", key);
  return obj[key].get<bool>();
}

std::optional<std::string> read_string(const Json& obj, const char* key) {
  if (!obj.is_object() || !obj.contains(key) || obj[key].is_null()) return std::nullopt;
  if (!obj[key].is_string()) throw ApiError(400, "invalid_type", std::string(key) + " must be a string", key);
  return obj[key].get<std::string>();
}

std::optional<double> read_number(const Json& body, const char* key) {
  if (!body.contains(key) || body[key].is_null()) return std::nullopt;
  if (!body[key].is_number()) throw ApiError(400, "invalid_type", std::string(key) + " must be a number", key);
  return body[key].get<double>();
}

// An integer in [0, 2^64). The JSON value is read as an integer, not through a double,
// so large seeds keep every bit and out-of-range ones are rejected, not cast.
std::optional<uint64_t> read_seed(const Json& body) {
  if (!body.contains("seed") || body["seed"].is_null()) return std::nullopt;
  const Json& v = body["seed"];
  if (v.is_number_unsigned()) return v.get<uint64_t>();
  if (v.is_number_integer()) {
    if (v.get<int64_t>() < 0) throw ApiError(400, "invalid_value", "seed must be an integer in [0, 2^64)", "seed");
    return static_cast<uint64_t>(v.get<int64_t>());
  }
  if (v.is_number_float()) {
    const double d = v.get<double>();
    // 2^53: above it a double no longer holds every integer, so the client's value is already lost.
    if (std::isfinite(d) && d >= 0 && d <= 9007199254740992.0 && d == std::floor(d)) return static_cast<uint64_t>(d);
    throw ApiError(400, "invalid_value", "seed must be an integer in [0, 2^64)", "seed");
  }
  throw ApiError(400, "invalid_type", "seed must be a number", "seed");
}

}  // namespace

ReasoningFields reasoning_fields_from_body(const Json& body) {
  ReasoningFields f;
  f.effort = read_string(body, "reasoning_effort");
  f.enable_thinking = read_bool(body, "enable_thinking");
  f.preserve_thinking = read_bool(body, "preserve_thinking");
  if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
    const Json& kw = body["chat_template_kwargs"];
    if (!kw.is_object()) throw ApiError(400, "invalid_type", "chat_template_kwargs must be an object", "chat_template_kwargs");
    if (auto v = read_string(kw, "reasoning_effort")) f.effort = std::move(v);
    if (auto v = read_bool(kw, "enable_thinking")) f.enable_thinking = v;
    if (auto v = read_bool(kw, "preserve_thinking")) f.preserve_thinking = v;
  }
  return f;
}

void apply_reasoning(const ReasoningFields& f, chat::Conversation& conv, chat::Reasoning server_default) {
  using chat::Reasoning;
  Reasoning mode = server_default;
  if (f.effort) {
    const std::string& e = *f.effort;
    if (e == "xhigh")
      mode = Reasoning::XHigh;
    else if (e == "medium")
      mode = Reasoning::Medium;
    else if (e == "low")
      mode = Reasoning::Low;
    else if (e == "none")
      mode = Reasoning::Off;
    else
      throw ApiError(400, "invalid_value", "reasoning effort must be one of xhigh, medium, low, none; got '" + e + "'",
                     "reasoning_effort");
  } else if (f.enable_thinking.value_or(false) && mode == Reasoning::Off) {
    mode = Reasoning::XHigh;
  }
  if (f.enable_thinking == false) mode = Reasoning::Off;
  conv.reasoning = mode;
  conv.preserve_thinking = f.preserve_thinking.value_or(true);
}

SamplingParams default_sampling(chat::Reasoning reasoning) {
  SamplingParams p;
  if (reasoning == chat::Reasoning::Off) {
    p.temperature = 0.7f;
    p.top_p = 0.8f;
    p.presence_penalty = 1.5f;
  }
  return p;
}

void apply_sampling_overrides(const Json& body, SamplingParams& s) {
  if (auto v = read_number(body, "temperature")) s.temperature = static_cast<float>(*v);
  if (auto v = read_number(body, "top_p")) s.top_p = static_cast<float>(*v);
  if (auto v = read_number(body, "top_k")) {
    if (*v != std::floor(*v)) throw ApiError(400, "invalid_value", "top_k must be an integer", "top_k");
    s.top_k = static_cast<int>(*v);
  }
  if (auto v = read_number(body, "min_p")) s.min_p = static_cast<float>(*v);
  if (auto v = read_number(body, "presence_penalty")) s.presence_penalty = static_cast<float>(*v);
  if (auto v = read_number(body, "repetition_penalty")) s.repetition_penalty = static_cast<float>(*v);
  s.seed = read_seed(body);
  if (const auto problem = s.validate()) throw ApiError(400, "invalid_value", *problem);
}

StopSequences parse_stop(const Json& body) {
  if (!body.contains("stop") || body["stop"].is_null()) return {};
  const Json& stop = body["stop"];
  std::vector<std::string> out;
  if (stop.is_string()) {
    if (!stop.get<std::string>().empty()) out.push_back(stop.get<std::string>());
  } else if (stop.is_array()) {
    if (stop.size() > StopSequences::kMax) throw ApiError(400, "invalid_value", "stop has more than 4 sequences", "stop");
    for (const Json& s : stop) {
      if (!s.is_string()) throw ApiError(400, "invalid_type", "stop must be a string or an array of strings", "stop");
      if (s.get<std::string>().empty()) throw ApiError(400, "invalid_value", "stop sequences must not be empty", "stop");
      out.push_back(s.get<std::string>());
    }
  } else {
    throw ApiError(400, "invalid_type", "stop must be a string or an array of strings", "stop");
  }
  return StopSequences(std::move(out));
}

std::optional<std::string> parse_response_format(const Json& format, const char* param_path, bool flat) {
  if (!format.is_object()) throw ApiError(400, "invalid_type", std::string(param_path) + " must be an object", param_path);
  const std::string fmt = format.value("type", "text");
  if (fmt == "text") return std::nullopt;
  if (fmt == "json_object") {
    return "Respond ONLY with a valid JSON object and no other text or markdown code fences.";
  }
  if (fmt == "json_schema") {
    const Json* spec = nullptr;
    if (flat) {
      if (format.contains("schema") && format["schema"].is_object())
        spec = &format;
      else if (format.contains("json_schema") && format["json_schema"].is_object())
        spec = &format["json_schema"];
    } else {
      if (format.contains("json_schema") && format["json_schema"].is_object()) spec = &format["json_schema"];
    }
    if (!spec || !spec->contains("schema") || !(*spec)["schema"].is_object()) {
      throw ApiError(400, "invalid_value", "json_schema response format requires a 'schema' object", param_path);
    }
    std::string directive =
        "Respond ONLY with a valid JSON value that strictly conforms to the following JSON Schema "
        "(no markdown code fences, no commentary, no extra text):";
    if (spec->contains("name") && (*spec)["name"].is_string() && !(*spec)["name"].get<std::string>().empty()) {
      directive += "\nSchema name: " + (*spec)["name"].get<std::string>();
    }
    if (spec->contains("description") && (*spec)["description"].is_string() && !(*spec)["description"].get<std::string>().empty()) {
      directive += "\nDescription: " + (*spec)["description"].get<std::string>();
    }
    directive += "\n" + dump_json((*spec)["schema"]);
    return directive;
  }
  throw ApiError(400, "unsupported_value", "only response_format 'text', 'json_object', and 'json_schema' are supported", param_path);
}

void reject_unsupported(const Json& body) {
  if (body.contains("n") && body["n"].is_number() && body["n"].get<double>() != 1) {
    throw ApiError(400, "unsupported_value", "only n=1 is supported", "n");
  }
  if (body.contains("logprobs") && !body["logprobs"].is_null() && body["logprobs"] != false) {
    throw ApiError(400, "unsupported_value", "logprobs are not supported", "logprobs");
  }
  if (body.contains("top_logprobs") && !body["top_logprobs"].is_null()) {
    throw ApiError(400, "unsupported_value", "top_logprobs are not supported", "top_logprobs");
  }
  if (body.contains("frequency_penalty") && body["frequency_penalty"].is_number() && body["frequency_penalty"].get<double>() != 0) {
    throw ApiError(400, "unsupported_value", "frequency_penalty is not supported; use presence_penalty or repetition_penalty",
                   "frequency_penalty");
  }
}

}  // namespace qwen38::server
