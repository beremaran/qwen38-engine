// GPU check, end to end: speculative sampling with the MTP drafts must not change what
// the engine samples. One child samples the first 3 tokens after a fixed prompt many
// times with MTP on, another with MTP off (an Engine keeps its VRAM until exit, so each
// mode is its own process). A two-sample chi-square test compares the marginal of each
// position and the joint triple. Positions 2 and 3 are the ones a draft can decide.
//
//   check_mtp_sampling [TRIALS]     (default 3000 per mode; needs repacked/<quant>, ./model)
//
// Fails when any test rejects at p < 0.001, or when MTP accepted no draft (then the
// test has compared nothing). Prints the acceptance rate and every p-value.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "include/qwen38_common.hpp"
#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int kTokens = 3;
constexpr const char* kPrompt = "My favourite animal is the";

int run_child(bool mtp, int trials) {
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.max_context = 4096;
  options.mtp = mtp;
  const auto engine = Engine::load(kRepackedDir, options);
  const std::vector<int> prompt = tok->encode(kPrompt);
  SamplingParams sampling;  // the model card's thinking-mode defaults: T 1.0, top-k 20, top-p 0.95
  for (int t = 0; t < trials; ++t) {
    sampling.seed = 0x9E3779B97F4A7C15ull * uint64_t(t + 1) + (mtp ? 1 : 2);
    engine->prepare(prompt, {});
    engine->generate(kTokens, sampling, [&](int id) {
      std::printf("%d ", id);
      return Flow::Continue;
    });
    std::printf("\n");
  }
  const DecodeStats d = engine->decode_stats();
  std::printf("stats %lld %lld\n", d.drafts_proposed, d.drafts_accepted);
  return 0;
}

struct Samples {
  std::vector<std::vector<int>> rows;
  long long proposed = 0, accepted = 0;
};

Samples child(const std::string& self, const char* mode, int trials) {
  const std::string cmd = self + " child " + mode + " " + std::to_string(trials) + " 2>/dev/null";
  FILE* pipe = popen(cmd.c_str(), "r");
  Samples s;
  char buf[512];
  while (pipe && fgets(buf, sizeof(buf), pipe)) {
    std::istringstream in(buf);
    if (std::string(buf).rfind("stats ", 0) == 0) {
      std::string word;
      in >> word >> s.proposed >> s.accepted;
      continue;
    }
    std::vector<int> row;
    for (int id; in >> id;) row.push_back(id);
    s.rows.push_back(row);
  }
  if (pipe) pclose(pipe);
  return s;
}

// Upper tail of the chi-square distribution: Q(k/2, x/2), the regularized upper incomplete gamma.
double chi2_upper(double x, int dof) {
  const double a = dof / 2.0, z = x / 2.0;
  if (z <= 0) return 1.0;
  const double log_front = a * std::log(z) - z - std::lgamma(a);
  if (z < a + 1) {  // series for P, then Q = 1 - P
    double term = 1.0 / a, sum = term;
    for (int n = 1; n < 1000 && std::fabs(term) > 1e-15 * std::fabs(sum); ++n) sum += term *= z / (a + n);
    return std::max(0.0, 1.0 - sum * std::exp(log_front));
  }
  double b = z + 1 - a, c = 1e300, d = 1 / b, h = d;  // continued fraction for Q (Lentz)
  for (int i = 1; i < 1000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b;
    d = std::fabs(d) < 1e-300 ? 1e-300 : d;
    c = b + an / c;
    c = std::fabs(c) < 1e-300 ? 1e-300 : c;
    d = 1 / d;
    const double delta = d * c;
    h *= delta;
    if (std::fabs(delta - 1) < 1e-15) break;
  }
  return std::exp(log_front) * h;
}

// Two-sample chi-square on category counts. Categories with fewer than 10 samples in
// both arms together are pooled into one, so every expected count stays above ~5.
double two_sample_p(const std::map<std::string, int>& a, const std::map<std::string, int>& b, int* dof_out) {
  std::map<std::string, std::pair<double, double>> cells;
  for (const auto& [k, n] : a) cells[k].first += n;
  for (const auto& [k, n] : b) cells[k].second += n;
  std::vector<std::pair<double, double>> pooled;
  std::pair<double, double> rest{0, 0};
  for (const auto& [k, c] : cells) {
    if (c.first + c.second < 10) {
      rest.first += c.first;
      rest.second += c.second;
    } else {
      pooled.push_back(c);
    }
  }
  if (rest.first + rest.second > 0) pooled.push_back(rest);
  double na = 0, nb = 0;
  for (const auto& c : pooled) na += c.first, nb += c.second;
  double x2 = 0;
  for (const auto& [ca, cb] : pooled) {
    const double total = ca + cb;
    const double ea = total * na / (na + nb), eb = total * nb / (na + nb);
    x2 += (ca - ea) * (ca - ea) / ea + (cb - eb) * (cb - eb) / eb;
  }
  *dof_out = int(pooled.size()) - 1;
  return *dof_out < 1 ? 1.0 : chi2_upper(x2, *dof_out);
}

std::map<std::string, int> counts(const Samples& s, int from, int to) {
  std::map<std::string, int> out;
  for (const auto& row : s.rows) {
    std::string key;
    for (int i = from; i < to && i < int(row.size()); ++i) key += std::to_string(row[i]) + " ";
    ++out[key];
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::string(argv[1]) == "child") return run_child(std::string(argv[2]) == "mtp", std::atoi(argv[3]));
  if (!std::ifstream(std::string(kRepackedDir) + "/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const int trials = argc > 1 ? std::atoi(argv[1]) : 3000;
  if (trials < 100) return std::fprintf(stderr, "usage: check_mtp_sampling [TRIALS >= 100]\n"), 2;
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  CHECK(n > 0);
  self[n > 0 ? n : 0] = 0;

  const Samples on = child(self, "mtp", trials);
  const Samples off = child(self, "plain", trials);
  CHECK_MSG(int(on.rows.size()) == trials && int(off.rows.size()) == trials,
            "children returned " << on.rows.size() << " and " << off.rows.size() << " samples, want " << trials);
  CHECK_MSG(on.accepted > 0, "MTP accepted no draft: the comparison is empty");
  CHECK_MSG(off.proposed == 0, "the MTP-off run proposed drafts");
  std::printf("%d samples per mode; MTP drafts accepted %lld of %lld (%.1f%%)\n", trials, on.accepted, on.proposed,
              on.proposed ? 100.0 * on.accepted / on.proposed : 0.0);

  struct Test {
    const char* name;
    int from, to;
  };
  for (const Test& t : {Test{"token 1", 0, 1}, Test{"token 2", 1, 2}, Test{"token 3", 2, 3}, Test{"tokens 1-3", 0, 3}}) {
    int dof = 0;
    const double p = two_sample_p(counts(on, t.from, t.to), counts(off, t.from, t.to), &dof);
    std::printf("  %-10s chi-square dof %3d  p = %.4f\n", t.name, dof, p);
    CHECK_MSG(p >= 0.001, t.name << ": MTP-on and MTP-off samples differ (p = " << p << ")");
  }
  return qwen38_test::finish();
}
