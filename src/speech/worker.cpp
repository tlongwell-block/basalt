// src/speech/worker.cpp - see worker.hpp.
//
// The voice detector runs on the caller's thread: a window takes it microseconds, and it must notice a voice while the
// card makes sound. The other two models share one thread, which gives each a short piece of work in turn, so a recording
// is heard between two frames of a phrase and a HUSH waits for one piece at most. A frame takes a fraction of the 80 ms it
// plays for: once a listener has kLead of sound in hand, the next frame waits until it is due, and the card is the text
// model's until then.
#include "basalt/speech/worker.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base64.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/protocol.hpp"
#include "basalt/speech/ear.hpp"
#include "basalt/speech/mouth.hpp"
#include "basalt/speech/vad.hpp"
#include "basalt/throw.hpp"
#include "weights.hpp"

namespace basalt::speech {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::chrono::milliseconds kLead{400}, kFrameTime{1000 * Mouth::kFrame / Mouth::kRate};
constexpr uint64_t kWorkBytes = 512ull << 20;   // caches, work arrays and kernels, beside the weights; rounded up

core::ModelFile open_pack(const std::string& path) {
    core::ModelFile pack;
    std::string err;
    if (!pack.open(path, err)) throw_runtime("--speech: %s", err.c_str());
    return pack;
}

/// Splits off the text before the next space.
std::string_view next_word(std::string_view& rest) {
    const size_t end = rest.find(' ');
    const std::string_view word = rest.substr(0, end);
    rest.remove_prefix(end == rest.npos ? rest.size() : end + 1);
    return word;
}

std::string bytes_of(std::string_view base64) {
    std::string bytes;
    if (!from_base64(base64, bytes)) throw_invalid("not base64");
    return bytes;
}

std::vector<int16_t> pcm_of(std::string_view base64) {
    const std::string bytes = bytes_of(base64);
    if (bytes.size() % sizeof(int16_t) != 0) throw_invalid("half a sample");
    std::vector<int16_t> pcm(bytes.size() / sizeof(int16_t));
    if (!pcm.empty()) std::memcpy(pcm.data(), bytes.data(), bytes.size());
    return pcm;
}

void reply(const char* kind, const std::string& id, const std::string& value = {}) {
    protocol::emit_text(std::string(kind) + " " + id + (value.empty() ? "" : " ") + value + "\n");
}

/// Does a piece of an operation's work; false when it fails, whose error is then the operation's last line.
template <class F>
bool attempt(std::string id, F&& work) {
    try {
        work();
        return true;
    } catch (const std::exception& e) {
        reply("SPEECH_ERROR", id, program::json_quote(e.what()));
        return false;
    }
}

}  // namespace

struct Worker::State {
    /// A HEAR, a SAY or a HUSH. `begun`: its model is at work on it.
    struct Task { std::string kind, id, payload; bool partial = false, begun = false; };

    const int device;
    // the caller's thread
    Vad vad;
    std::string microphone;     // the LISTEN whose past the detector holds
    // the worker's
    Ear ear;
    Mouth mouth;
    std::deque<Task> hears, says;
    int frame = 0;
    std::string last_said;
    Clock::time_point played;   // when a listener has heard all the sound so far
    // both
    std::mutex mu;
    std::condition_variable wake;
    std::deque<Task> inbox;
    bool ending = false;
    std::thread thread;

    State(const core::ModelFile& pack, int device_);
    void warm_up();
    void listen(const std::string& id, std::string_view payload);
    void run();
    void hush(const std::string& id);
    void hear();
    void say();
};

Worker::State::State(const core::ModelFile& pack, int device_) : device(device_), vad(pack), ear(pack), mouth(pack) {
    warm_up();
    thread = std::thread([this] { run(); });
}

/// CUDA loads a kernel, and a graph's memory, when it first runs.
void Worker::State::warm_up() {
    ear.begin(std::vector<int16_t>(Ear::kRate));
    while (ear.next()) {}
    Mouth::Pcm pcm;
    mouth.begin("Hello.");
    (void) mouth.next(pcm);
    mouth.reset();
}

void Worker::State::listen(const std::string& id, std::string_view payload) {
    if (id != microphone) vad.reset();
    microphone = id;
    const std::vector<int16_t> pcm = pcm_of(payload);
    if (pcm.empty() || pcm.size() % Vad::kWindow != 0) throw_invalid("%zu samples, not a multiple of %d", pcm.size(), Vad::kWindow);
    for (size_t at = 0; at < pcm.size(); at += Vad::kWindow)
        reply("VOICE", id, std::to_string(vad.listen({pcm.data() + at, (size_t) Vad::kWindow})));
}

void Worker::State::run() {
    const core::OnDevice on(device);
    for (;;) {
        std::deque<Task> tasks;
        {
            std::unique_lock<std::mutex> lock(mu);
            const auto called = [&] { return ending || !inbox.empty() || !hears.empty(); };
            if (says.empty()) wake.wait(lock, called);
            else wake.wait_until(lock, played - kLead, called);
            if (ending) return;
            tasks.swap(inbox);
        }
        for (Task& task : tasks) {
            if (task.kind == "HUSH") hush(task.id);
            else (task.kind == "HEAR" ? hears : says).push_back(std::move(task));
        }
        if (!hears.empty() && !attempt(hears.front().id, [&] { hear(); })) hears.pop_front();
        if (!says.empty() && Clock::now() >= played - kLead && !attempt(says.front().id, [&] { say(); })) says.pop_front();
    }
}

void Worker::State::hush(const std::string& id) {
    if (id == last_said) {
        mouth.reset();
        played = {};
    }
    const auto named = [&](const Task& task) { return task.id == id; };
    if (const auto task = std::find_if(hears.begin(), hears.end(), named); task != hears.end()) {
        if (task->begun) ear.reset();
        hears.erase(task);
        reply("HEARD", id, "\"\"");
    } else if (std::erase_if(says, named)) reply("SAID", id);
}

void Worker::State::hear() {
    Task& task = hears.front();
    if (!std::exchange(task.begun, true)) ear.begin(pcm_of(task.payload), {}, task.partial);
    if (ear.next()) return;
    reply("HEARD", task.id, program::json_quote(ear.text()));
    hears.pop_front();
}

void Worker::State::say() {
    Task& task = says.front();
    if (!std::exchange(task.begun, true)) {
        last_said = task.id;
        frame = 0;
        mouth.begin(bytes_of(task.payload));
    }
    Mouth::Pcm pcm;
    if (mouth.next(pcm)) {
        played = std::max(played, Clock::now()) + kFrameTime;
        std::string audio = std::to_string(frame++) + " ";
        to_base64(pcm.data(), sizeof pcm, audio);
        return reply("AUDIO", task.id, audio);
    }
    reply("SAID", task.id);
    says.pop_front();
}

Worker::Worker(const std::string& path, int device) {
    const core::OnDevice on(device);
    s_ = std::make_unique<State>(open_pack(path), device);
}

uint64_t Worker::card_bytes(const std::string& path) {
    const core::ModelFile pack = open_pack(path);
    return Weights::card_bytes(pack.range("ear/gguf")) + Weights::card_bytes(pack.range("mouth/gguf"), kMouthOnHost) + kWorkBytes;
}

Worker::~Worker() {
    {
        std::lock_guard<std::mutex> lock(s_->mu);
        s_->ending = true;
    }
    s_->wake.notify_one();
    s_->thread.join();
    const core::OnDevice on(s_->device);
    s_.reset();
}

bool Worker::take(const std::string& line) {
    std::string_view rest = line;
    const std::string_view kind = next_word(rest);
    if (kind != "LISTEN" && kind != "HEAR" && kind != "SAY" && kind != "HUSH") return false;
    const std::string id(next_word(rest));
    if (kind == "LISTEN") {
        attempt(id, [&] { s_->listen(id, rest); });
        return true;
    }
    if (kind == "HUSH" && id == s_->microphone) {
        s_->vad.reset();
        return true;
    }
    State::Task task{std::string(kind), id, std::string(next_word(rest))};
    task.partial = rest == "partial=1";

    {
        std::lock_guard<std::mutex> lock(s_->mu);
        s_->inbox.push_back(std::move(task));
    }
    s_->wake.notify_one();
    return true;
}

}  // namespace basalt::speech
