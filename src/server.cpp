#include "server.h"

#include "httplib.h"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace qasr {

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

double steady_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void set_error(httplib::Response& res, int status, const std::string& message, bool bearer_challenge = false) {
    if (bearer_challenge) res.set_header("WWW-Authenticate", "Bearer");
    json body = {
        {"error", {
            {"message", message},
            {"type", status < 500 ? "invalid_request_error" : "server_error"}
        }}
    };
    res.status = status;
    res.set_content(body.dump(), "application/json; charset=utf-8");
}

bool valid_format(const std::string& fmt) {
    return fmt == "json" || fmt == "text" || fmt == "srt" || fmt == "vtt" || fmt == "verbose_json";
}

const char* media_type_for(const std::string& fmt) {
    if (fmt == "text") return "text/plain; charset=utf-8";
    if (fmt == "srt") return "application/x-subrip; charset=utf-8";
    if (fmt == "vtt") return "text/vtt; charset=utf-8";
    return "application/json; charset=utf-8";
}

json describe_job(const JobEntry& job) {
    json out = {
        {"id", job.id},
        {"status", job.status},
        {"progress", std::round(job.progress * 1000.0) / 1000.0}
    };
    if (job.status == "done") {
        if (job.result_is_json) {
            out["result"] = json::parse(job.result_raw);
        } else {
            out["result"] = job.result_raw;
        }
    }
    if (job.error_status != 0) {
        out["error"] = {{"message", job.error_message}};
    }
    return out;
}

std::string safe_ext(const std::string& filename) {
    auto pos = filename.find_last_of('.');
    if (pos == std::string::npos) return "";
    std::string ext = filename.substr(pos);
    if (ext.size() > 10) return "";
    for (unsigned char c : ext) {
        if (!(std::isalnum(c) || c == '.')) return "";
    }
    return ext;
}

bool is_audio_error(const std::string& msg) {
    return msg.find("ffmpeg") != std::string::npos ||
           msg.find("audio") != std::string::npos ||
           msg.find("decode") != std::string::npos ||
           msg.find("empty") != std::string::npos;
}

} // namespace

HttpServer::HttpServer(ServerConfig cfg)
    : cfg_(std::move(cfg)), runtime_(cfg_.engine) {
    if (cfg_.api_keys.empty()) {
        throw std::runtime_error("no API key configured: set QASR_API_KEYS or QASR_API_KEYS_FILE");
    }
    last_active_ms_.store(steady_ms());
}

HttpServer::~HttpServer() {
    stop();
    if (worker_.joinable()) worker_.join();
    if (idle_monitor_.joinable()) idle_monitor_.join();
    if (httplib_server_) {
        delete static_cast<httplib::Server*>(httplib_server_);
        httplib_server_ = nullptr;
    }
}

bool HttpServer::constant_time_eq(const std::string& a, const std::string& b) {
    size_t n = std::max(a.size(), b.size());
    unsigned char diff = (a.size() != b.size()) ? 1 : 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0;
        unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0;
}

bool HttpServer::authorized(const std::string& auth_header) const {
    auto sp = auth_header.find(' ');
    if (sp == std::string::npos) return false;
    std::string scheme = lower_ascii(auth_header.substr(0, sp));
    if (scheme != "bearer") return false;
    std::string key = trim_ascii(auth_header.substr(sp + 1));
    if (key.empty()) return false;
    bool ok = false;
    for (const auto& k : cfg_.api_keys) {
        if (constant_time_eq(key, k)) ok = true;
    }
    return ok;
}

std::string HttpServer::make_job_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    uint64_t a = rng(), b = rng();
    char buf[33];
    snprintf(buf, sizeof(buf), "%016llx%016llx", (unsigned long long)a, (unsigned long long)b);
    return std::string(buf);
}

std::string HttpServer::write_temp_upload(const std::string& content, const std::string& filename) {
    std::string ext = safe_ext(filename);
    std::string tmpl = "/tmp/qasr-upload-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd < 0) throw std::runtime_error("failed to create temporary upload file");
    std::string base_path(buf.data());
    std::string final_path = base_path;
    if (!ext.empty()) {
        final_path = base_path + ext;
        if (rename(base_path.c_str(), final_path.c_str()) != 0) {
            final_path = base_path;
        }
    }
    size_t off = 0;
    while (off < content.size()) {
        ssize_t w = write(fd, content.data() + off, content.size() - off);
        if (w <= 0) {
            close(fd);
            std::error_code ec;
            fs::remove(final_path, ec);
            throw std::runtime_error("failed to write upload to temporary file");
        }
        off += size_t(w);
    }
    close(fd);
    return final_path;
}

void HttpServer::prune_expired_locked(double now) {
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        const auto& j = it->second;
        bool done = false;
        double fin = 0.0;
        {
            std::lock_guard<std::mutex> lk(j->mu);
            done = j->finished;
            fin = j->finished_at;
        }
        if (done && (now - fin) >= cfg_.job_ttl_s) {
            it = jobs_.erase(it);
        } else {
            ++it;
        }
    }
}

void HttpServer::worker_loop() {
    if (cfg_.preload && !stopping_.load()) {
        try {
            fprintf(stdout, "[qasr] preloading models at startup...\n");
            fflush(stdout);
            runtime_.ensure_loaded();
            last_active_ms_.store(steady_ms());
        } catch (const std::exception& ex) {
            fprintf(stderr, "[qasr] warning: startup preload failed (will retry on demand): %s\n", ex.what());
            fflush(stderr);
        }
    }
    while (true) {
        std::shared_ptr<JobEntry> job;
        {
            std::unique_lock<std::mutex> lk(jobs_mu_);
            jobs_cv_.wait(lk, [this] {
                return stopping_.load() || (!queue_.empty() && unload_waiters_.load() == 0);
            });
            if (stopping_.load() && queue_.empty()) return;
            if (queue_.empty()) continue;
            job = queue_.front();
            queue_.pop_front();
            {
                std::lock_guard<std::mutex> jlk(job->mu);
                job->status = "running";
                job->progress = 0.01;
            }
            job->cv.notify_all();
            busy_.store(true);
            last_active_ms_.store(steady_ms());
        }

        try {
            auto tr = runtime_.transcribe_file(
                job->audio_path, job->opts, cfg_.max_audio_s,
                [&job](double p) {
                    {
                        std::lock_guard<std::mutex> jlk(job->mu);
                        job->progress = p;
                    }
                    job->cv.notify_all();
                });
            std::string rendered = render_transcript(tr, job->format);
            bool is_json = (job->format == "json" || job->format == "verbose_json");
            fprintf(stdout,
                    "[qasr] job=%s dur=%.1fs total=%.2fs (%.1fx RT) | enc=%.2fs pre=%.2fs dec=%.2fs align=%.2fs | segs=%zu words=%zu finish=%s lang=%s\n",
                    job->id.c_str(), tr.duration, tr.total_s,
                    tr.total_s > 0 ? tr.duration / tr.total_s : 0.0,
                    tr.encode_s, tr.prefill_s, tr.decode_s, tr.align_s,
                    tr.segments.size(), tr.words.size(),
                    tr.finish_reason().c_str(),
                    tr.language.empty() ? "null" : tr.language.c_str());
            fflush(stdout);

            std::lock_guard<std::mutex> jlk(job->mu);
            job->result_raw = std::move(rendered);
            job->result_is_json = is_json;
            job->progress = 1.0;
            job->status = "done";
            job->finished = true;
            job->finished_at = steady_s();
        } catch (const std::exception& ex) {
            std::string msg = ex.what();
            int code = 500;
            std::string public_msg = "transcription failed";
            if (msg.find("models unavailable") != std::string::npos ||
                msg.find("insufficient free VRAM") != std::string::npos) {
                code = 503;
                public_msg = "the speech model is not available, the GPU may be in use; try again later";
            } else if (is_audio_error(msg)) {
                code = 400;
                public_msg = msg;
            }
            fprintf(stderr, "[qasr] job=%s FAILED (%d): %s\n", job->id.c_str(), code, msg.c_str());
            fflush(stderr);
            std::lock_guard<std::mutex> jlk(job->mu);
            job->error_status = code;
            job->error_message = public_msg;
            job->status = "failed";
            job->finished = true;
            job->finished_at = steady_s();
        }
        job->cv.notify_all();

        std::error_code ec;
        fs::remove(job->audio_path, ec);

        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            busy_.store(false);
            last_active_ms_.store(steady_ms());
            prune_expired_locked(steady_s());
        }
        idle_cv_.notify_all();
    }
}

void HttpServer::idle_loop() {
    while (!stopping_.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (stopping_.load()) break;
        if (cfg_.idle_unload_s <= 0.0) continue;
        if (!runtime_.is_asr_loaded() && !runtime_.is_aligner_loaded()) continue;

        bool can_unload = false;
        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            double idle_s = double(steady_ms() - last_active_ms_.load()) / 1000.0;
            if (!busy_.load() && queue_.empty() && idle_s >= cfg_.idle_unload_s) {
                can_unload = true;
            }
        }
        if (can_unload) {
            fprintf(stdout, "[qasr] idle for %.0fs, unloading models and resetting CUDA device\n", cfg_.idle_unload_s);
            fflush(stdout);
            runtime_.unload();
        }
    }
}

bool HttpServer::listen_and_serve() {
    auto* svr = new httplib::Server();
    httplib_server_ = svr;
    svr->set_payload_max_length(cfg_.max_upload_bytes);
    svr->set_read_timeout(600, 0);
    svr->set_write_timeout(600, 0);
    svr->set_keep_alive_timeout(15);

    auto submit_job = [this](const httplib::Request& req, httplib::Response& res) -> std::shared_ptr<JobEntry> {
        if (!authorized(req.get_header_value("Authorization"))) {
            set_error(res, 401, "missing or invalid API key", true);
            return nullptr;
        }
        if (!req.has_file("file")) {
            set_error(res, 400, "the form needs a file field with the audio");
            return nullptr;
        }
        const auto file = req.get_file_value("file");
        auto field_first = [&req](const char* name) -> std::string {
            if (req.has_file(name)) return req.get_file_value(name).content;
            if (req.has_param(name)) return req.get_param_value(name);
            return "";
        };

        std::string fmt = field_first("response_format");
        if (fmt.empty()) fmt = "json";
        if (!valid_format(fmt)) {
            set_error(res, 400, "response_format must be one of json, text, srt, vtt, verbose_json");
            return nullptr;
        }

        std::string lang_raw = field_first("language");
        std::string lang;
        if (!lang_raw.empty()) {
            try {
                lang = language_name(lang_raw);
            } catch (const std::exception& ex) {
                set_error(res, 400, ex.what());
                return nullptr;
            }
        }

        bool words = (fmt == "srt" || fmt == "vtt");
        for (const char* k : {"timestamp_granularities[]", "timestamp_granularities"}) {
            for (const auto& f : req.get_file_values(k)) {
                if (lower_ascii(f.content) == "word") words = true;
            }
        }
        std::string ts_flag = lower_ascii(field_first("timestamps"));
        if (ts_flag == "1" || ts_flag == "true" || ts_flag == "word") words = true;

        std::string context = field_first("context");
        if (context.empty()) context = field_first("prompt");

        std::string temp_path;
        try {
            temp_path = write_temp_upload(file.content, file.filename);
        } catch (const std::exception& ex) {
            set_error(res, 500, ex.what());
            return nullptr;
        }

        auto job = std::make_shared<JobEntry>();
        job->id = make_job_id();
        job->audio_path = temp_path;
        job->opts = PipelineOptions{lang, context, words};
        job->format = fmt;
        job->created_at = steady_s();

        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            prune_expired_locked(job->created_at);
            if (queue_.size() >= cfg_.max_queue) {
                std::error_code ec;
                fs::remove(temp_path, ec);
                res.set_header("Retry-After", "30");
                set_error(res, 503, "the queue is full, try again later");
                return nullptr;
            }
            jobs_[job->id] = job;
            queue_.push_back(job);
            last_active_ms_.store(steady_ms());
        }
        jobs_cv_.notify_one();
        return job;
    };

    svr->Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        size_t qlen = 0;
        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            qlen = queue_.size();
        }
        json body = {
            {"status", "ok"},
            {"version", cfg_.version},
            {"recognition", runtime_.is_asr_loaded() ? "loaded" : "unloaded"},
            {"aligner", runtime_.is_aligner_loaded() ? "loaded" : "unloaded"},
            {"queued", qlen}
        };
        res.status = 200;
        res.set_content(body.dump(), "application/json; charset=utf-8");
    });

    svr->Post("/v1/jobs", [submit_job](const httplib::Request& req, httplib::Response& res) {
        auto job = submit_job(req, res);
        if (!job) return;
        json body;
        {
            std::lock_guard<std::mutex> lk(job->mu);
            body = describe_job(*job);
        }
        res.status = 202;
        res.set_content(body.dump(), "application/json; charset=utf-8");
    });

    svr->Get(R"(/v1/jobs/([A-Za-z0-9_-]+))", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorized(req.get_header_value("Authorization"))) {
            set_error(res, 401, "missing or invalid API key", true);
            return;
        }
        std::string id = req.matches[1];
        std::shared_ptr<JobEntry> job;
        {
            std::lock_guard<std::mutex> lk(jobs_mu_);
            prune_expired_locked(steady_s());
            auto it = jobs_.find(id);
            if (it != jobs_.end()) job = it->second;
        }
        if (!job) {
            set_error(res, 404, "no such job; finished jobs are kept for a limited time");
            return;
        }
        double wait_s = 0.0;
        if (req.has_param("wait")) {
            wait_s = std::clamp(std::atof(req.get_param_value("wait").c_str()), 0.0, 30.0);
        }
        bool has_after = req.has_param("after");
        double after_p = has_after ? std::atof(req.get_param_value("after").c_str()) : 0.0;

        json body;
        {
            std::unique_lock<std::mutex> lk(job->mu);
            if (wait_s > 0.0 && !job->finished && !stopping_.load()) {
                double base_p = has_after ? after_p : job->progress;
                int base_bucket = int(std::floor(std::trunc(base_p * 100.0) / 10.0));
                auto dur = std::chrono::milliseconds(static_cast<int64_t>(wait_s * 1000.0));
                job->cv.wait_for(lk, dur, [&] {
                    return job->finished || stopping_.load() ||
                           int(std::floor(std::trunc(job->progress * 100.0) / 10.0)) > base_bucket;
                });
            }
            body = describe_job(*job);
        }
        res.status = 200;
        res.set_content(body.dump(), "application/json; charset=utf-8");
    });

    svr->Post("/v1/audio/transcriptions", [submit_job](const httplib::Request& req, httplib::Response& res) {
        auto job = submit_job(req, res);
        if (!job) return;
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&job] { return job->finished; });
        if (job->error_status != 0) {
            set_error(res, job->error_status, job->error_message);
            return;
        }
        res.status = 200;
        res.set_content(job->result_raw, media_type_for(job->format));
    });

    svr->Post("/v1/unload", [this](const httplib::Request& req, httplib::Response& res) {
        if (!authorized(req.get_header_value("Authorization"))) {
            set_error(res, 401, "missing or invalid API key", true);
            return;
        }
        bool wait = true;
        if (req.has_param("wait")) {
            std::string w = lower_ascii(req.get_param_value("wait"));
            if (w == "0" || w == "false" || w == "no") wait = false;
        }
        double timeout_s = 60.0;
        if (req.has_param("timeout")) {
            timeout_s = std::clamp(std::atof(req.get_param_value("timeout").c_str()), 0.0, 300.0);
        }

        struct WaiterGuard {
            std::atomic<int>& cnt;
            std::condition_variable& cv;
            WaiterGuard(std::atomic<int>& c, std::condition_variable& v) : cnt(c), cv(v) { cnt.fetch_add(1); }
            ~WaiterGuard() {
                cnt.fetch_sub(1);
                cv.notify_all();
            }
        } guard(unload_waiters_, jobs_cv_);

        {
            std::unique_lock<std::mutex> lk(jobs_mu_);
            if (busy_.load()) {
                if (!wait) {
                    set_error(res, 409, "engine is busy with an active job");
                    return;
                }
                auto dur = std::chrono::milliseconds(static_cast<int64_t>(timeout_s * 1000.0));
                bool idle = idle_cv_.wait_for(lk, dur, [this] {
                    return !busy_.load() || stopping_.load();
                });
                if (!idle || busy_.load()) {
                    set_error(res, 409, "timed out waiting for active job to finish");
                    return;
                }
            }
        }

        bool was_loaded = runtime_.is_asr_loaded() || runtime_.is_aligner_loaded();
        if (was_loaded) {
            fprintf(stdout, "[qasr] unload requested via API, releasing GPU memory\n");
            fflush(stdout);
            runtime_.unload();
        }
        json body = {{"status", "unloaded"}, {"was_loaded", was_loaded}};
        res.status = 200;
        res.set_content(body.dump(), "application/json; charset=utf-8");
    });

    svr->set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.body.empty()) {
            set_error(res, res.status == 0 ? 500 : res.status,
                      res.status == 404 ? "not found" : "request failed");
        }
    });

    worker_ = std::thread(&HttpServer::worker_loop, this);
    idle_monitor_ = std::thread(&HttpServer::idle_loop, this);

    fprintf(stdout, "[qasr] qwen3-asr-engine %s listening on %s:%d (batch=%d, max_seq=%d, idle_unload=%.0fs, preload=%s)\n",
            cfg_.version.c_str(), cfg_.host.c_str(), cfg_.port,
            cfg_.engine.max_batch, cfg_.engine.max_seq_len, cfg_.idle_unload_s,
            cfg_.preload ? "true" : "false");
    fflush(stdout);

    bool ok = svr->listen(cfg_.host, cfg_.port);
    stop();
    return ok;
}

void HttpServer::stop() {
    bool expected = false;
    if (!stopping_.compare_exchange_strong(expected, true)) return;
    if (httplib_server_) {
        static_cast<httplib::Server*>(httplib_server_)->stop();
    }
    jobs_cv_.notify_all();
    idle_cv_.notify_all();
}

} // namespace qasr
