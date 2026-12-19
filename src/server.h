#pragma once

#include "pipeline.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qasr {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string version = "0.1.1";
    std::vector<std::string> api_keys;
    size_t max_queue = 10;
    double job_ttl_s = 3600.0;
    double max_audio_s = 21600.0;
    size_t max_upload_bytes = size_t(2) << 30;
    double idle_unload_s = 0.0; // 0 = stay resident until POST /v1/unload
    bool preload = false;
    EngineRuntime::Config engine;
};

struct JobEntry {
    std::string id;
    std::string audio_path;
    PipelineOptions opts;
    std::string format;

    std::string status = "queued"; // queued | running | done | failed
    double progress = 0.0;
    std::string result_raw;
    bool result_is_json = false;
    int error_status = 0;
    std::string error_message;

    double created_at = 0.0;
    double finished_at = 0.0;

    std::mutex mu;
    std::condition_variable cv;
    bool finished = false;
};

class HttpServer {
public:
    explicit HttpServer(ServerConfig cfg);
    ~HttpServer();

    // Blocks until stop() is called (e.g. from SIGINT/SIGTERM handler).
    bool listen_and_serve();
    void stop();

private:
    void worker_loop();
    void idle_loop();
    void prune_expired_locked(double now);
    bool authorized(const std::string& auth_header) const;
    static bool constant_time_eq(const std::string& a, const std::string& b);
    static std::string make_job_id();
    static std::string write_temp_upload(const std::string& content, const std::string& filename);

    ServerConfig cfg_;
    EngineRuntime runtime_;

    std::mutex jobs_mu_;
    std::condition_variable jobs_cv_;
    std::condition_variable idle_cv_;
    std::unordered_map<std::string, std::shared_ptr<JobEntry>> jobs_;
    std::deque<std::shared_ptr<JobEntry>> queue_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> busy_{false};
    std::atomic<int> unload_waiters_{0};
    std::atomic<int64_t> last_active_ms_{0};

    std::thread worker_;
    std::thread idle_monitor_;
    void* httplib_server_ = nullptr; // owned httplib::Server*
};

} // namespace qasr
