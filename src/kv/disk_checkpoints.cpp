#include "src/kv/disk_checkpoints.hpp"

#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <system_error>

namespace qwen38 {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kCheckpointMagic = 0x434b5651;  // "QVKC"
constexpr uint32_t kChunkMagic = 0x4b4b5651;       // "QVKK"
constexpr uint32_t kVersion = 1;
// save() blocks while more than this waits for the writer.
constexpr uint64_t kMaxQueuedBytes = 2ull << 30;

struct FileHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t layers;
  uint32_t first;  // first position (chunks); 0 for checkpoints
  uint32_t count;  // positions (chunks) or tokens (checkpoints)
  uint32_t reserved;
  uint64_t position_bytes;
  uint64_t recurrent_bytes;
  uint64_t key;
  uint64_t checksum;  // over the payload segments, see Checksum
};
static_assert(sizeof(FileHeader) == 56, "the on-disk header size is part of the format");

uint64_t mix(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ull;
  h ^= h >> 33;
  return h;
}

// hashes[i] covers tokens[0..i). Keys of checkpoints and chunks.
std::vector<uint64_t> prefix_hashes(const std::vector<int>& tokens, int n) {
  std::vector<uint64_t> h(n + 1);
  h[0] = 0x6a09e667f3bcc908ull;
  for (int i = 0; i < n; ++i) h[i + 1] = mix(h[i] ^ (static_cast<uint32_t>(tokens[i]) + 0x9e3779b97f4a7c15ull));
  return h;
}

// Word-wise hash of a file's payload, fed one segment at a time in file order.
class Checksum {
 public:
  void add(const char* p, size_t n) {
    uint64_t h = 0x243f6a8885a308d3ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      h = (h ^ w) * 0x9e3779b97f4a7c15ull;
      h ^= h >> 29;
    }
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    state_ = mix(state_ ^ mix(h ^ tail));
  }
  uint64_t value() const { return state_; }

 private:
  uint64_t state_ = 0;
};

uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

struct FileCloser {
  void operator()(FILE* f) const { fclose(f); }
};
using File = std::unique_ptr<FILE, FileCloser>;

bool read_header(FILE* f, FileHeader& h) {
  return fread(&h, sizeof h, 1, f) == 1;
}

std::vector<uint64_t> chunk_keys(const std::vector<uint64_t>& hashes, int c) {
  std::vector<uint64_t> keys;
  for (int end = DiskCheckpoints::kChunk; end <= c; end += DiskCheckpoints::kChunk) keys.push_back(hashes[end]);
  if (c % DiskCheckpoints::kChunk != 0) keys.push_back(hashes[c]);
  return keys;
}

uint64_t header_and(uint64_t payload) {
  return sizeof(FileHeader) + payload;
}

void remove_quietly(const std::string& path) {
  std::error_code ec;
  fs::remove(path, ec);
}

}  // namespace

std::vector<int> checkpoint_plan(const std::vector<int>& prompt, int from, int last, int boundary, int interval) {
  std::vector<int> out;
  if (last <= from) return out;
  if (boundary >= 0) {
    // A checkpoint at C ends with prompt[C - 1], so a boundary at index i gives C = i + 1.
    const auto first = std::find(prompt.begin(), prompt.begin() + last, boundary);
    if (first != prompt.begin() + last) out.push_back(static_cast<int>(first - prompt.begin()) + 1);
    const auto rlast = std::find(prompt.rbegin() + (prompt.size() - last), prompt.rend(), boundary);
    if (rlast != prompt.rend()) out.push_back(static_cast<int>(prompt.rend() - rlast));
  }
  if (interval > 0) {
    for (int c = (from / interval + 1) * interval; c <= last; c += interval) out.push_back(c);
  }
  out.erase(std::remove_if(out.begin(), out.end(), [&](int c) { return c <= from || c > last; }), out.end());
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

DiskCheckpoints::DiskCheckpoints(std::string dir, uint64_t max_bytes, CheckpointLayout layout, uint64_t ram_budget)
    : dir_(std::move(dir)), max_bytes_(max_bytes), layout_(layout), ram_budget_(ram_budget) {
  if (layout_.layers <= 0 || layout_.position_bytes == 0) throw std::invalid_argument("disk checkpoints: empty layout");
  std::error_code ec;
  fs::create_directories(dir_ + "/chunks", ec);
  if (ec) throw std::runtime_error("cannot create " + dir_ + "/chunks: " + ec.message());
  fs::create_directories(dir_ + "/checkpoints", ec);
  if (ec) throw std::runtime_error("cannot create " + dir_ + "/checkpoints: " + ec.message());
  scan();
  writer_ = std::thread([this] { writer_loop(); });
}

DiskCheckpoints::~DiskCheckpoints() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  changed_.notify_all();
  writer_.join();
}

std::string DiskCheckpoints::checkpoint_path(uint64_t key) const {
  char name[32];
  std::snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(key));
  return dir_ + "/checkpoints/" + name + ".ckpt";
}

std::string DiskCheckpoints::chunk_path(uint64_t key) const {
  char name[32];
  std::snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(key));
  return dir_ + "/chunks/" + name + ".kv";
}

// Indexes the files left by an earlier run. Only headers and tokens are read here; the
// checksum is checked on load. Anything that does not fit together is deleted.
void DiskCheckpoints::scan() {
  for (const auto& entry : fs::directory_iterator(dir_ + "/chunks")) {
    const std::string path = entry.path().string();
    File f(fopen(path.c_str(), "rb"));
    FileHeader h{};
    const bool ok = f && read_header(f.get(), h) && h.magic == kChunkMagic && h.version == kVersion &&
                    h.layers == static_cast<uint32_t>(layout_.layers) && h.position_bytes == layout_.position_bytes && h.count > 0 &&
                    h.count <= static_cast<uint32_t>(kChunk) && entry.path().extension() == ".kv" && path == chunk_path(h.key) &&
                    entry.file_size() == header_and((uint64_t)h.layers * h.count * h.position_bytes);
    if (!ok) {
      remove_quietly(path);
      continue;
    }
    struct stat st{};
    stat(path.c_str(), &st);
    const uint64_t written = (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec;
    chunks_[h.key] = Chunk{entry.file_size(), 0, false, written};
    clock_ = std::max(clock_, written);
  }
  for (const auto& entry : fs::directory_iterator(dir_ + "/checkpoints")) {
    const std::string path = entry.path().string();
    File f(fopen(path.c_str(), "rb"));
    FileHeader h{};
    bool ok = f && read_header(f.get(), h) && h.magic == kCheckpointMagic && h.version == kVersion &&
              h.layers == static_cast<uint32_t>(layout_.layers) && h.position_bytes == layout_.position_bytes &&
              h.recurrent_bytes == layout_.recurrent_bytes && h.count > 0 && entry.path().extension() == ".ckpt" &&
              path == checkpoint_path(h.key) && entry.file_size() == header_and((uint64_t)h.count * sizeof(int) + h.recurrent_bytes);
    Checkpoint cp;
    if (ok) {
      cp.tokens.resize(h.count);
      ok = fread(cp.tokens.data(), sizeof(int), h.count, f.get()) == h.count;
    }
    std::vector<uint64_t> keys;
    if (ok) {
      const auto hashes = prefix_hashes(cp.tokens, static_cast<int>(h.count));
      keys = chunk_keys(hashes, static_cast<int>(h.count));
      ok = hashes.back() == h.key && std::all_of(keys.begin(), keys.end(), [&](uint64_t k) { return chunks_.count(k) != 0; });
    }
    if (!ok) {
      remove_quietly(path);
      continue;
    }
    struct stat st{};
    stat(path.c_str(), &st);
    cp.last_use = (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec;
    cp.bytes = entry.file_size();
    clock_ = std::max(clock_, cp.last_use);
    for (uint64_t k : keys) ++chunks_[k].refs;
    checkpoints_[h.key] = std::move(cp);
  }
  for (auto it = chunks_.begin(); it != chunks_.end();) {
    if (it->second.refs == 0) {
      remove_quietly(chunk_path(it->first));
      it = chunks_.erase(it);
    } else {
      ++it;
    }
  }
  bytes_ = 0;
  for (const auto& [k, c] : chunks_) bytes_ += c.bytes;
  for (const auto& [k, c] : checkpoints_) bytes_ += c.bytes;
  evict();
}

const DiskCheckpoints::Checkpoint* DiskCheckpoints::find(const std::vector<int>& prompt, int c, uint64_t key) const {
  const auto it = checkpoints_.find(key);
  if (it == checkpoints_.end() || static_cast<int>(it->second.tokens.size()) != c) return nullptr;
  if (!std::equal(it->second.tokens.begin(), it->second.tokens.end(), prompt.begin())) return nullptr;
  return &it->second;
}

int DiskCheckpoints::longest_prefix(const std::vector<int>& prompt, int limit) const {
  limit = std::min(limit, static_cast<int>(prompt.size()));
  if (limit < 1) return 0;
  const auto hashes = prefix_hashes(prompt, limit);
  std::lock_guard<std::mutex> lock(mutex_);
  int best = 0;
  for (const auto& [key, cp] : checkpoints_) {
    const int c = static_cast<int>(cp.tokens.size());
    if (c > best && c <= limit && hashes[c] == key && find(prompt, c, key)) best = c;
  }
  return best;
}

bool DiskCheckpoints::resident(const std::vector<int>& prompt, int c) const {
  if (ram_budget_ == 0 || c < 1 || c > static_cast<int>(prompt.size())) return false;
  const auto hashes = prefix_hashes(prompt, c);
  std::lock_guard<std::mutex> lock(mutex_);
  const auto cp_it = checkpoints_.find(hashes[c]);
  if (cp_it == checkpoints_.end() || cp_it->second.ram.empty()) return false;
  if (!std::equal(cp_it->second.tokens.begin(), cp_it->second.tokens.end(), prompt.begin())) return false;
  for (const uint64_t key : chunk_keys(hashes, c)) {
    const auto ch = chunks_.find(key);
    if (ch == chunks_.end() || ch->second.ram.empty()) return false;
  }
  return true;
}

bool DiskCheckpoints::load(const std::vector<int>& prompt, int c, char* const layer_store[], std::vector<char>& recurrent) {
  if (c < 1 || c > static_cast<int>(prompt.size())) return false;
  flush();  // a checkpoint still in the queue has no file yet
  const auto hashes = prefix_hashes(prompt, c);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!find(prompt, c, hashes[c])) return false;

  bool ok = true;
  const auto keys = chunk_keys(hashes, c);
  for (size_t i = 0; ok && i < keys.size(); ++i) {
    const uint64_t key = keys[i];
    Chunk& ch = chunks_[key];
    if (ch.ram.empty()) {
      File f(fopen(chunk_path(key).c_str(), "rb"));
      FileHeader h{};
      ok = f && read_header(f.get(), h) && h.magic == kChunkMagic && h.key == key && h.layers == static_cast<uint32_t>(layout_.layers) &&
           h.position_bytes == layout_.position_bytes && h.first + h.count <= static_cast<uint32_t>(c) && h.count > 0;
      Checksum sum;
      for (int l = 0; ok && l < layout_.layers; ++l) {
        char* dst = layer_store[l] + (size_t)h.first * layout_.position_bytes;
        const size_t n = (size_t)h.count * layout_.position_bytes;
        ok = fread(dst, 1, n, f.get()) == n;
        if (ok) sum.add(dst, n);
      }
      if (!(ok && sum.value() == h.checksum)) {
        std::fprintf(stderr, "[kv-disk] damaged chunk %s, dropping it\n", chunk_path(key).c_str());
        drop_chunk(key);
        ok = false;
        break;
      }
      if (ram_budget_ > 0 && (size_t)layout_.layers * h.count * layout_.position_bytes <= ram_budget_) {
        // Keep a copy in the RAM tier so the next hit does no disk I/O.
        ch.ram.resize((size_t)layout_.layers * h.count * layout_.position_bytes);
        size_t off = 0;
        for (int l = 0; l < layout_.layers; ++l) {
          const size_t n = (size_t)h.count * layout_.position_bytes;
          std::memcpy(ch.ram.data() + off, layer_store[l] + (size_t)h.first * layout_.position_bytes, n);
          off += n;
        }
        ram_bytes_ += ch.ram.size();
      }
    } else {
      // Resident. The buffer holds every layer of this chunk, in file order.
      // Chunk key i covers [i * kChunk, i * kChunk + kChunk) or the tail, as in save().
      const int first = static_cast<int>(i) * kChunk;
      const size_t n = (size_t)std::min(kChunk, c - first) * layout_.position_bytes;
      size_t off = 0;
      for (int l = 0; l < layout_.layers; ++l) {
        std::memcpy(layer_store[l] + (size_t)first * layout_.position_bytes, ch.ram.data() + off, n);
        off += n;
      }
    }
    ch.last_use = clock_ = std::max(clock_ + 1, now_ns());
  }
  if (ok) {
    Checkpoint& cp = checkpoints_[hashes[c]];
    if (cp.ram.empty()) {
      File f(fopen(checkpoint_path(hashes[c]).c_str(), "rb"));
      FileHeader h{};
      std::vector<int> tokens(c);
      recurrent.resize(layout_.recurrent_bytes);
      ok = f && read_header(f.get(), h) && h.count == static_cast<uint32_t>(c) && h.recurrent_bytes == layout_.recurrent_bytes &&
           fread(tokens.data(), sizeof(int), c, f.get()) == static_cast<size_t>(c) &&
           fread(recurrent.data(), 1, recurrent.size(), f.get()) == recurrent.size();
      if (ok) {
        Checksum sum;
        sum.add(reinterpret_cast<const char*>(tokens.data()), tokens.size() * sizeof(int));
        sum.add(recurrent.data(), recurrent.size());
        ok = sum.value() == h.checksum && std::equal(tokens.begin(), tokens.end(), prompt.begin());
      }
      if (ok && ram_budget_ > 0 && layout_.recurrent_bytes <= ram_budget_) {
        cp.ram = recurrent;  // keep a copy in the RAM tier for the next hit
        ram_bytes_ += cp.ram.size();
      }
      if (!ok) std::fprintf(stderr, "[kv-disk] damaged checkpoint %s, dropping it\n", checkpoint_path(hashes[c]).c_str());
    } else {
      recurrent.assign(cp.ram.begin(), cp.ram.end());
    }
  }
  if (!ok) {
    if (checkpoints_.count(hashes[c])) drop_checkpoint(hashes[c]);
    return false;
  }
  Checkpoint& cp = checkpoints_[hashes[c]];
  cp.last_use = clock_ = std::max(clock_ + 1, now_ns());
  utimensat(AT_FDCWD, checkpoint_path(hashes[c]).c_str(), nullptr, 0);  // LRU order survives a restart
  shrink_ram();                                                         // promotions above may have pushed the tier past its budget
  return true;
}

void DiskCheckpoints::save(const std::vector<int>& tokens, int c, const char* const layer_store[], std::vector<char> recurrent) {
  if (c < 1 || c > static_cast<int>(tokens.size()) || recurrent.size() != layout_.recurrent_bytes)
    throw std::invalid_argument("disk checkpoint save: bad length or recurrent size");
  const auto hashes = prefix_hashes(tokens, c);
  const uint64_t key = hashes[c];

  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] { return queued_bytes_ <= kMaxQueuedBytes || stopping_; });
  if (const auto it = checkpoints_.find(key); it != checkpoints_.end()) {
    it->second.last_use = clock_ = std::max(clock_ + 1, now_ns());
    return;
  }
  const auto keys = chunk_keys(hashes, c);
  uint64_t new_bytes = header_and((uint64_t)c * sizeof(int) + recurrent.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    if (chunks_.count(keys[i])) continue;
    const int first = static_cast<int>(i) * kChunk;
    new_bytes += header_and((uint64_t)layout_.layers * (std::min(c, first + kChunk) - first) * layout_.position_bytes);
  }
  if (new_bytes > max_bytes_) {
    std::fprintf(stderr, "[kv-disk] checkpoint of %d tokens needs %.1f GiB, more than the %.1f GiB limit; not saved\n", c,
                 new_bytes / 1073741824.0, max_bytes_ / 1073741824.0);
    return;
  }

  for (size_t i = 0; i < keys.size(); ++i) {
    Chunk& chunk = chunks_[keys[i]];
    ++chunk.refs;
    chunk.last_use = clock_ = std::max(clock_ + 1, now_ns());
    if (chunk.bytes != 0) continue;
    Job job;
    job.chunk = true;
    job.key = keys[i];
    job.first = static_cast<uint32_t>(i) * kChunk;
    job.count = static_cast<uint32_t>(std::min(c, static_cast<int>(job.first) + kChunk)) - job.first;
    const size_t n = (size_t)job.count * layout_.position_bytes;
    // One contiguous buffer holds every layer of the chunk, in file order. It is the
    // writer's read source and, while resident, the RAM tier's copy of the chunk.
    chunk.ram.resize((size_t)layout_.layers * n);
    for (int l = 0; l < layout_.layers; ++l) {
      const char* src = layer_store[l] + (size_t)job.first * layout_.position_bytes;
      std::memcpy(chunk.ram.data() + (size_t)l * n, src, n);
      job.parts.push_back({chunk.ram.data() + (size_t)l * n, n});
    }
    chunk.bytes = header_and((uint64_t)layout_.layers * n);
    chunk.pending = true;
    bytes_ += chunk.bytes;
    queued_bytes_ += chunk.bytes;
    ram_bytes_ += chunk.ram.size();
    queue_.push_back(std::move(job));
  }

  Checkpoint cp;
  cp.tokens.assign(tokens.begin(), tokens.begin() + c);
  cp.ram = std::move(recurrent);
  cp.bytes = header_and((uint64_t)c * sizeof(int) + cp.ram.size());
  cp.last_use = clock_ = std::max(clock_ + 1, now_ns());
  cp.pending = true;
  bytes_ += cp.bytes;
  queued_bytes_ += cp.bytes;
  ram_bytes_ += cp.ram.size();
  Job job;
  job.key = key;
  job.count = static_cast<uint32_t>(c);
  job.parts.push_back({reinterpret_cast<const char*>(cp.tokens.data()), cp.tokens.size() * sizeof(int)});
  job.parts.push_back({cp.ram.data(), cp.ram.size()});
  checkpoints_[key] = std::move(cp);  // the vectors move their buffers, the part pointers stay valid
  queue_.push_back(std::move(job));
  shrink_ram();  // the new buffers may push the tier past its budget; pending writes are never freed
  lock.unlock();
  changed_.notify_all();
}

void DiskCheckpoints::writer_loop() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    changed_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
    if (queue_.empty()) return;  // stopping, and every write is done
    Job job = std::move(queue_.front());
    queue_.pop_front();
    writing_ = true;
    lock.unlock();
    write_job(job);
    lock.lock();
    writing_ = false;
    uint64_t job_bytes = sizeof(FileHeader);
    for (const auto& p : job.parts) job_bytes += p.second;
    queued_bytes_ -= job_bytes;
    if (job.chunk) {
      if (auto it = chunks_.find(job.key); it != chunks_.end()) it->second.pending = false;
    } else if (auto it = checkpoints_.find(job.key); it != checkpoints_.end()) {
      it->second.pending = false;
    }
    evict();
    shrink_ram();  // the write is done: the tier may now free its over-budget buffers
    changed_.notify_all();
  }
}

// Writes to a temporary name and renames, so a crash never leaves a half file under a real name.
void DiskCheckpoints::write_job(Job& job) {
  FileHeader h{};
  h.magic = job.chunk ? kChunkMagic : kCheckpointMagic;
  h.version = kVersion;
  h.layers = static_cast<uint32_t>(layout_.layers);
  h.first = job.first;
  h.count = job.count;
  h.position_bytes = layout_.position_bytes;
  h.recurrent_bytes = job.chunk ? 0 : layout_.recurrent_bytes;
  h.key = job.key;
  Checksum sum;
  for (const auto& p : job.parts) sum.add(p.first, p.second);
  h.checksum = sum.value();

  const std::string path = job.chunk ? chunk_path(job.key) : checkpoint_path(job.key);
  const std::string tmp = path + ".tmp";
  bool ok = false;
  {
    File f(fopen(tmp.c_str(), "wb"));
    ok = f && fwrite(&h, sizeof h, 1, f.get()) == 1;
    for (const auto& p : job.parts) ok = ok && fwrite(p.first, 1, p.second, f.get()) == p.second;
    ok = f && fflush(f.get()) == 0 && ok;
  }
  if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
  if (!ok) {
    // The disk is full or gone. The entry stays in the index and fails its load as a miss.
    std::fprintf(stderr, "[kv-disk] cannot write %s: %s\n", path.c_str(), std::strerror(errno));
    remove_quietly(tmp);
  }
}

void DiskCheckpoints::drop_chunk(uint64_t key) {
  const auto it = chunks_.find(key);
  if (it == chunks_.end()) return;
  remove_quietly(chunk_path(key));
  bytes_ -= it->second.bytes;
  if (!it->second.ram.empty()) ram_bytes_ -= it->second.ram.size();
  chunks_.erase(it);
}

void DiskCheckpoints::drop_checkpoint(uint64_t key) {
  const auto it = checkpoints_.find(key);
  if (it == checkpoints_.end()) return;
  const int c = static_cast<int>(it->second.tokens.size());
  for (const uint64_t k : chunk_keys(prefix_hashes(it->second.tokens, c), c)) {
    const auto chunk = chunks_.find(k);
    if (chunk != chunks_.end() && --chunk->second.refs <= 0) drop_chunk(k);
  }
  remove_quietly(checkpoint_path(key));
  bytes_ -= it->second.bytes;
  if (!it->second.ram.empty()) ram_bytes_ -= it->second.ram.size();
  checkpoints_.erase(it);
}

// Never drops a checkpoint whose files are still queued: the writer would recreate them.
void DiskCheckpoints::evict() {
  while (bytes_ > max_bytes_) {
    auto victim = checkpoints_.end();
    for (auto it = checkpoints_.begin(); it != checkpoints_.end(); ++it) {
      if (it->second.pending) continue;
      if (victim == checkpoints_.end() || it->second.last_use < victim->second.last_use) victim = it;
    }
    if (victim == checkpoints_.end()) return;
    const int c = static_cast<int>(victim->second.tokens.size());
    // A queued chunk of the victim would be written after its last reference is gone.
    const auto keys = chunk_keys(prefix_hashes(victim->second.tokens, c), c);
    if (std::any_of(keys.begin(), keys.end(), [&](uint64_t k) {
          const auto ch = chunks_.find(k);
          return ch != chunks_.end() && ch->second.pending && ch->second.refs == 1;
        }))
      return;
    drop_checkpoint(victim->first);
  }
}

void DiskCheckpoints::shrink_ram() {
  while (ram_bytes_ > ram_budget_) {
    auto cp = checkpoints_.end();
    for (auto it = checkpoints_.begin(); it != checkpoints_.end(); ++it)
      if (!it->second.ram.empty() && !it->second.pending && (cp == checkpoints_.end() || it->second.last_use < cp->second.last_use))
        cp = it;
    auto ch = chunks_.end();
    for (auto it = chunks_.begin(); it != chunks_.end(); ++it)
      if (!it->second.ram.empty() && !it->second.pending && (ch == chunks_.end() || it->second.last_use < ch->second.last_use)) ch = it;
    if (cp == checkpoints_.end() && ch == chunks_.end()) return;  // only pending writes remain
    if (cp != checkpoints_.end() && (ch == chunks_.end() || cp->second.last_use <= ch->second.last_use)) {
      ram_bytes_ -= cp->second.ram.size();
      std::vector<char>().swap(cp->second.ram);
    } else {
      ram_bytes_ -= ch->second.ram.size();
      std::vector<char>().swap(ch->second.ram);
    }
  }
}

void DiskCheckpoints::flush() {
  std::unique_lock<std::mutex> lock(mutex_);
  changed_.wait(lock, [&] { return queue_.empty() && !writing_; });
}

uint64_t DiskCheckpoints::bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return bytes_;
}

uint64_t DiskCheckpoints::ram_bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return ram_bytes_;
}

size_t DiskCheckpoints::checkpoints() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return checkpoints_.size();
}

size_t DiskCheckpoints::chunks() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return chunks_.size();
}

}  // namespace qwen38
